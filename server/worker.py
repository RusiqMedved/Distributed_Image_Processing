import os
import time
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response, Header, HTTPException
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from server.image_math import (
    FILTER_REGISTRY,
    canny_stage1_nms,
    canny_stage2_hysteresis,
    apply_z_score_normalization,
    apply_minmax_normalization,
)
from server.processing import (
    run_seq_pipeline,
    run_par_stack,
    compute_chunk_stats,
)
from server.features import extract_chunk_features

_proc_pool: ProcessPoolExecutor | None = None
_chunk_cache: dict[str, tuple[np.ndarray, float]] = {}
_cache_bytes: int = 0
_cache_lock = asyncio.Lock()

CACHE_TTL_SECONDS = 60.0
CACHE_CLEANUP_INTERVAL_SECONDS = 30.0
MAX_CACHE_ENTRIES = max(1, int(os.getenv("MAX_CACHE_ENTRIES", "256")))
MAX_CACHE_BYTES = max(1, int(os.getenv("MAX_CACHE_BYTES", str(256 * 1024 * 1024))))  # 256 MB
ALLOWED_DTYPES = {"uint8", "float32", "float64"}
MAX_CHUNK_DIM = max(1, int(os.getenv("MAX_CHUNK_DIM", "4096")))
MAX_CHUNK_BYTES = max(1, int(os.getenv("MAX_CHUNK_BYTES", str(64 * 1024 * 1024))))
MAX_PIPELINE_FILTERS = max(1, int(os.getenv("MAX_PIPELINE_FILTERS", "10")))
MAX_PIPELINE_OUTPUT_BYTES = max(
    1, int(os.getenv("MAX_PIPELINE_OUTPUT_BYTES", str(256 * 1024 * 1024)))
)

class CannyHysteresisPayload(BaseModel):
    global_max: float

class GlobalStatsPayload(BaseModel):
    global_mean: float
    global_std: float
    global_min: float
    global_max: float


def _cache_put_locked(chunk_id: str, matrix: np.ndarray) -> None:
    """Stores or updates a cached chunk under _cache_lock while enforcing max entry and byte-size budgets."""
    global _cache_bytes
    existing = _chunk_cache.get(chunk_id)
    old_bytes = existing[0].nbytes if existing is not None else 0
    new_bytes = matrix.nbytes

    if existing is None and len(_chunk_cache) >= MAX_CACHE_ENTRIES:
        raise HTTPException(status_code=503, detail="Worker cache full (entry limit). Retry later.")

    projected_bytes = _cache_bytes - old_bytes + new_bytes
    if projected_bytes > MAX_CACHE_BYTES:
        raise HTTPException(status_code=503, detail="Worker cache full (memory limit). Retry later.")

    _chunk_cache[chunk_id] = (matrix, time.monotonic())
    _cache_bytes = projected_bytes


def _cache_remove_locked(chunk_id: str) -> tuple[np.ndarray, float] | None:
    """Pops a chunk from the worker cache under _cache_lock and decrements tracked cache byte usage."""
    global _cache_bytes
    entry = _chunk_cache.pop(chunk_id, None)
    if entry is not None:
        _cache_bytes = max(0, _cache_bytes - entry[0].nbytes)
    return entry


def _cache_clear_locked() -> None:
    """Empties the intermediate chunk cache and resets byte accounting during shutdown."""
    global _cache_bytes
    _chunk_cache.clear()
    _cache_bytes = 0


async def cleanup_expired_cache() -> None:
    """Scans and removes abandoned MapReduce cache entries older than CACHE_TTL_SECONDS."""
    now = time.monotonic()
    async with _cache_lock:
        expired_ids = [
            cid for cid, (_, ts) in _chunk_cache.items()
            if (now - ts) > CACHE_TTL_SECONDS
        ]
        for cid in expired_ids:
            _cache_remove_locked(cid)


async def _periodic_cache_cleanup() -> None:
    """Background asyncio loop that periodically triggers TTL-based cache expiration."""
    try:
        while True:
            await asyncio.sleep(CACHE_CLEANUP_INTERVAL_SECONDS)
            await cleanup_expired_cache()
    except asyncio.CancelledError:
        pass

def _validate_margins(rows: int, top_margin: int, bottom_margin: int) -> None:
    """Verifies that top and bottom overlap margins are non-negative and smaller than the chunk height."""
    if top_margin < 0 or bottom_margin < 0 or (top_margin + bottom_margin) >= rows:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid margins (top={top_margin}, bottom={bottom_margin}) for {rows} rows.",
        )


async def parse_matrix_body(
    request: Request,
    rows: int,
    cols: int,
    dtype_str: str,
) -> np.ndarray:
    """Validates headers, streams the binary HTTP body with strict byte-size guards, and reconstructs the NumPy matrix."""

    if dtype_str not in ALLOWED_DTYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported dtype '{dtype_str}'. Allowed: {sorted(ALLOWED_DTYPES)}.",
        )

    if rows <= 0 or cols <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"Matrix dimensions must be positive, got ({rows}, {cols}).",
        )

    if rows > MAX_CHUNK_DIM or cols > MAX_CHUNK_DIM:
        raise HTTPException(
            status_code=413,
            detail=f"Chunk dimensions ({rows}x{cols}) exceed maximum {MAX_CHUNK_DIM}x{MAX_CHUNK_DIM}.",
        )

    try:
        dtype = np.dtype(dtype_str)
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid dtype '{dtype_str}': {e}")

    expected_bytes = rows * cols * dtype.itemsize
    if expected_bytes > MAX_CHUNK_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Requested matrix size ({expected_bytes} bytes) exceeds maximum {MAX_CHUNK_BYTES} bytes.",
        )

    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            content_length = int(content_length_hdr)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")
        if content_length < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")
        if content_length > MAX_CHUNK_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Payload too large. Maximum chunk size is {MAX_CHUNK_BYTES} bytes.",
            )

    buf = bytearray()
    async for piece in request.stream():
        if len(buf) + len(piece) > MAX_CHUNK_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Payload too large. Maximum chunk size is {MAX_CHUNK_BYTES} bytes.",
            )
        buf.extend(piece)

    if len(buf) != expected_bytes:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Payload size mismatch: expected {expected_bytes} bytes for "
                f"shape ({rows}, {cols}) and dtype {dtype}, got {len(buf)} bytes."
            ),
        )

    try:
        return np.frombuffer(buf, dtype=dtype).reshape((rows, cols))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Matrix reconstruction failed: {e}")

def execute_filter(img_matrix: np.ndarray, filter_name: str, raw_float: bool = False) -> np.ndarray:
    """Process-pool worker target that runs a single registered filter on a chunk."""
    entry = FILTER_REGISTRY.get(filter_name)
    if not entry:
        raise ValueError(f"Invalid filter: {filter_name}")
    return entry["func"](img_matrix, raw_float=raw_float)

def execute_phase1(
    img_matrix: np.ndarray,
    filter_name: str,
    top_margin: int,
    bottom_margin: int,
) -> tuple[np.ndarray, dict]:
    """Process-pool target for MapReduce Phase 1: computes intermediate float32 output (or Canny NMS) and local core stats."""
    if filter_name == "canny":
        intermediate = canny_stage1_nms(img_matrix)
    else:
        entry = FILTER_REGISTRY.get(filter_name)
        if not entry:
            raise ValueError(f"Invalid filter: {filter_name}")
        intermediate = entry["func"](img_matrix, raw_float=True)

    stats = compute_chunk_stats(intermediate, top_margin, bottom_margin)
    return intermediate, stats

def execute_canny_hysteresis(
    nms_matrix: np.ndarray,
    global_max: float,
    top_margin: int,
    bottom_margin: int,
) -> tuple[np.ndarray, dict]:
    """Process-pool target for 3-phase Canny+normalize: runs hysteresis using global_max and computes post-edge stats."""
    edges = canny_stage2_hysteresis(nms_matrix, global_max=global_max, raw_float=True)
    stats = compute_chunk_stats(edges, top_margin, bottom_margin)
    return edges, stats

def execute_phase2(
    intermediate: np.ndarray,
    filter_name: str,
    normalize: str,
    global_stats: dict,
    raw_float: bool,
    skip_canny: bool = False,
) -> np.ndarray:
    """Process-pool target for MapReduce finalization: applies Canny hysteresis (if needed) and global Z-score/Min-Max scaling."""
    result = intermediate

    if filter_name == "canny" and not skip_canny:
        result = canny_stage2_hysteresis(
            result,
            global_max=global_stats["global_max"],
            raw_float=raw_float,
        )

    if normalize == "z_score":
        result = apply_z_score_normalization(
            result,
            global_stats["global_mean"],
            global_stats["global_std"],
        )
    elif normalize == "min_max":
        result = apply_minmax_normalization(
            result,
            global_stats["global_min"],
            global_stats["global_max"],
        )
    elif not raw_float and result.dtype != np.uint8:
        result = np.clip(result, 0, 255).astype(np.uint8)

    return result

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifecycle manager that starts/stops the ProcessPoolExecutor and periodic cache cleanup task."""
    global _proc_pool
    max_workers = max(1, int(os.getenv("WORKER_PROCESSES", "2")))
    _proc_pool = ProcessPoolExecutor(max_workers=max_workers)
    cleanup_task = asyncio.create_task(_periodic_cache_cleanup())
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        async with _cache_lock:
            _cache_clear_locked()
        if _proc_pool:
            _proc_pool.shutdown(wait=True)

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health_check():
    """Reports worker liveness and available CPU core count for Docker and Gateway heartbeats."""
    return {
        "status": "healthy",
        "cpu_count": os.cpu_count() or 1,
    }

@app.post("/compute-chunk")
async def compute_chunk(
    request: Request,
    x_row_count: int = Header(..., alias="X-Row-Count"),
    x_col_count: int = Header(..., alias="X-Col-Count"),
    x_dtype: str = Header(..., alias="X-Dtype"),
    x_filter: str = Header(..., alias="X-Filter"),
    x_raw_float: bool = Header(False, alias="X-Raw-Float")
):
    """Stateless fast-path endpoint that applies a single filter to a binary chunk and returns raw matrix bytes."""
    if x_filter not in FILTER_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown filter: {x_filter}")

    img_matrix = await parse_matrix_body(request, x_row_count, x_col_count, x_dtype)

    loop = asyncio.get_running_loop()
    start_time = time.perf_counter()

    try:
        processed_matrix = await loop.run_in_executor(
            _proc_pool,
            execute_filter,
            img_matrix,
            x_filter,
            x_raw_float
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Worker computation failed: {e}")

    calc_time_ms = (time.perf_counter() - start_time) * 1000

    return Response(
        content=processed_matrix.tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Computation-Time-ms": f"{calc_time_ms:.2f}",
            "X-Row-Count": str(processed_matrix.shape[0]),
            "X-Col-Count": str(processed_matrix.shape[1]),
            "X-Dtype": str(processed_matrix.dtype),
        },
    )

@app.post("/compute-pipeline-chunk")
async def   compute_pipeline_chunk(
    request: Request,
    x_row_count: int = Header(..., alias="X-Row-Count"),
    x_col_count: int = Header(..., alias="X-Col-Count"),
    x_dtype: str = Header(..., alias="X-Dtype"),
    x_filters: str = Header(..., alias="X-Filters"),
    x_mode: str = Header(..., alias="X-Mode"),
    x_raw_float: bool = Header(False, alias="X-Raw-Float"),
):
    """Stateless endpoint executing sequential filter chains or multi-channel stacks on a binary chunk."""
    filter_names = [f.strip() for f in x_filters.split(",") if f.strip()]

    if len(filter_names) > MAX_PIPELINE_FILTERS:
        raise HTTPException(
            status_code=400,
            detail=f"Too many filters ({len(filter_names)}). Maximum allowed is {MAX_PIPELINE_FILTERS}.",
        )

    if not filter_names:
        raise HTTPException(status_code=400, detail="X-Filters header cannot be empty.")

    invalid_filters = [f for f in filter_names if f not in FILTER_REGISTRY]
    if invalid_filters:
        raise HTTPException(status_code=400, detail=f"Unknown filters: {invalid_filters}")

    if "canny" in filter_names:
        raise HTTPException(
            status_code=400,
            detail=(
                "Filter 'canny' requires two-phase MapReduce thresholding and cannot run on "
                "/compute-pipeline-chunk. Use /map-chunk and /finalize-chunk instead."
            ),
        )

    if x_mode not in ("sequential", "stack"):
        raise HTTPException(status_code=400, detail=f"Invalid mode: {x_mode}")

    if x_mode == "stack":
        out_itemsize = np.dtype(np.float32).itemsize if x_raw_float else 1
        estimated_out_bytes = x_row_count * x_col_count * len(filter_names) * out_itemsize
        if estimated_out_bytes > MAX_PIPELINE_OUTPUT_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Requested stacked output ({estimated_out_bytes} bytes) exceeds "
                    f"maximum {MAX_PIPELINE_OUTPUT_BYTES} bytes."
                ),
            )

    img_matrix = await parse_matrix_body(request, x_row_count, x_col_count, x_dtype)

    loop = asyncio.get_running_loop()
    start_time = time.perf_counter()

    try:
        if x_mode == "sequential":
            processed_matrix = await loop.run_in_executor(
                _proc_pool,
                run_seq_pipeline,
                img_matrix,
                filter_names,
                x_raw_float,
            )
        else:
            processed_matrix = await loop.run_in_executor(
                _proc_pool,
                run_par_stack,
                img_matrix,
                filter_names,
                x_raw_float
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Worker pipeline computation failed: {e}")

    calc_time_ms = (time.perf_counter() - start_time) * 1000

    response_headers = {
        "X-Computation-Time-ms": f"{calc_time_ms:.2f}",
        "X-Row-Count": str(processed_matrix.shape[0]),
        "X-Col-Count": str(processed_matrix.shape[1]),
        "X-Dtype": str(processed_matrix.dtype),
    }

    if processed_matrix.ndim == 3:
        response_headers["X-Channel-Count"] = str(processed_matrix.shape[2])

    return Response(
        content=processed_matrix.tobytes(),
        media_type="application/octet-stream",
        headers=response_headers,
    )

@app.post("/map-chunk")
async def map_chunk(
    request: Request,
    x_row_count: int = Header(..., alias="X-Row-Count"),
    x_col_count: int = Header(..., alias="X-Col-Count"),
    x_dtype: str = Header(..., alias="X-Dtype"),
    x_filter: str = Header(..., alias="X-Filter"),
    x_chunk_id: str = Header(..., alias="X-Chunk-ID"),
    x_top_margin: int = Header(..., alias="X-Top-Margin"),
    x_bottom_margin: int = Header(..., alias="X-Bottom-Margin"),
):
    """MapReduce Phase 1 endpoint: computes and caches intermediate float32 chunks in RAM and returns 5-scalar core stats."""
    if x_filter not in FILTER_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown filter: {x_filter}")

    await cleanup_expired_cache()
    img_matrix = await parse_matrix_body(request, x_row_count, x_col_count, x_dtype)
    _validate_margins(img_matrix.shape[0], x_top_margin, x_bottom_margin)

    # Phase 1 always caches float32 intermediates; fast-fail before spending CPU if over budget
    estimated_bytes = img_matrix.shape[0] * img_matrix.shape[1] * np.dtype(np.float32).itemsize
    async with _cache_lock:
        existing = _chunk_cache.get(x_chunk_id)
        old_bytes = existing[0].nbytes if existing is not None else 0
        if existing is None and len(_chunk_cache) >= MAX_CACHE_ENTRIES:
            raise HTTPException(status_code=503, detail="Worker cache full (entry limit). Retry later.")
        if (_cache_bytes - old_bytes + estimated_bytes) > MAX_CACHE_BYTES:
            raise HTTPException(status_code=503, detail="Worker cache full (memory limit). Retry later.")

    loop = asyncio.get_running_loop()
    start_time = time.perf_counter()

    try:
        intermediate_matrix, stats = await loop.run_in_executor(
            _proc_pool,
            execute_phase1,
            img_matrix,
            x_filter,
            x_top_margin,
            x_bottom_margin,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Phase 1 computation failed: {e}")

    async with _cache_lock:
        _cache_put_locked(x_chunk_id, intermediate_matrix)

    calc_time_ms = (time.perf_counter() - start_time) * 1000

    return JSONResponse(
        content=stats,
        headers={"X-Computation-Time-ms": f"{calc_time_ms:.2f}"},
    )

@app.post("/canny-hysteresis-chunk")
async def canny_hysteresis_chunk(
    payload: CannyHysteresisPayload,
    x_chunk_id: str = Header(..., alias="X-Chunk-ID"),
    x_top_margin: int = Header(..., alias="X-Top-Margin"),
    x_bottom_margin: int = Header(..., alias="X-Bottom-Margin"),
):
    """MapReduce Phase 2 endpoint (Canny + normalize): runs hysteresis on a cached NMS chunk, updates cache, and returns edge stats."""
    async with _cache_lock:
        cached_entry = _chunk_cache.get(x_chunk_id)
        if cached_entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Cached chunk '{x_chunk_id}' not found or expired.",
            )
        nms_matrix, _ = cached_entry
        _validate_margins(nms_matrix.shape[0], x_top_margin, x_bottom_margin)
        # Keep chunk cached and refresh TTL until compute succeeds
        _chunk_cache[x_chunk_id] = (nms_matrix, time.monotonic())

    loop = asyncio.get_running_loop()
    start_time = time.perf_counter()

    try:
        edges_matrix, stats = await loop.run_in_executor(
            _proc_pool,
            execute_canny_hysteresis,
            nms_matrix,
            payload.global_max,
            x_top_margin,
            x_bottom_margin,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Canny hysteresis failed: {e}")

    async with _cache_lock:
        if x_chunk_id not in _chunk_cache:
            raise HTTPException(
                status_code=404,
                detail=f"Cached chunk '{x_chunk_id}' was evicted during computation.",
            )
        _cache_put_locked(x_chunk_id, edges_matrix)

    calc_time_ms = (time.perf_counter() - start_time) * 1000
    return JSONResponse(
        content=stats,
        headers={"X-Computation-Time-ms": f"{calc_time_ms:.2f}"},
    )

@app.post("/finalize-chunk")
async def finalize_chunk(
    payload: GlobalStatsPayload,
    x_chunk_id: str = Header(..., alias="X-Chunk-ID"),
    x_filter: str = Header(..., alias="X-Filter"),
    x_normalize: str = Header("none", alias="X-Normalize"),
    x_raw_float: bool = Header(False, alias="X-Raw-Float"),
    x_skip_canny: bool = Header(False, alias="X-Skip-Canny"),
):
    """MapReduce finalization endpoint: applies global statistics to a cached chunk, evicts it from RAM, and returns final bytes."""
    if x_filter not in FILTER_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown filter: {x_filter}")

    if x_normalize not in ("none", "z_score", "min_max"):
        raise HTTPException(status_code=400, detail=f"Invalid normalize mode: {x_normalize}")

    async with _cache_lock:
        cached_entry = _chunk_cache.get(x_chunk_id)
        if cached_entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Cached chunk '{x_chunk_id}' not found or expired.",
            )
        intermediate_matrix, _ = cached_entry
        _chunk_cache[x_chunk_id] = (intermediate_matrix, time.monotonic())

    loop = asyncio.get_running_loop()
    start_time = time.perf_counter()

    try:
        processed_matrix = await loop.run_in_executor(
            _proc_pool,
            execute_phase2,
            intermediate_matrix,
            x_filter,
            x_normalize,
            payload.model_dump(),
            x_raw_float,
            x_skip_canny,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Phase 2 computation failed: {e}")

    async with _cache_lock:
        _cache_remove_locked(x_chunk_id)

    calc_time_ms = (time.perf_counter() - start_time) * 1000

    return Response(
        content=processed_matrix.tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Computation-Time-ms": f"{calc_time_ms:.2f}",
            "X-Row-Count": str(processed_matrix.shape[0]),
            "X-Col-Count": str(processed_matrix.shape[1]),
            "X-Dtype": str(processed_matrix.dtype),
        },
    )

@app.post("/evict-chunk")
async def evict_chunk(
    x_chunk_id: str = Header(..., alias="X-Chunk-ID"),
):
    """Deletes a specific cached chunk ID on demand to clean up orphaned entries after aborted requests."""
    async with _cache_lock:
        removed = _cache_remove_locked(x_chunk_id) is not None
    return ({"evicted": removed}

@app.post("/extract-features-chunk"))
async def extract_features_chunk(
    request: Request,
    x_row_count: int = Header(..., alias="X-Row-Count"),
    x_col_count: int = Header(..., alias="X-Col-Count"),
    x_dtype: str = Header(..., alias="X-Dtype"),
    x_top_margin: int = Header(..., alias="X-Top-Margin"),
    x_bottom_margin: int = Header(..., alias="X-Bottom-Margin"),
    x_feature_type: str = Header("combined", alias="X-Feature-Type"),
):
    """Computes and returns a 1D binary float32 HOG/stats/combined feature vector for a cell-aligned chunk."""
    if x_feature_type not in ("hog", "stats", "combined"):
        raise HTTPException(status_code=400, detail=f"There is no feature type {x_feature_type}")

    img_matrix = await parse_matrix_body(request, x_row_count, x_col_count, x_dtype)
    _validate_margins(img_matrix.shape[0], x_top_margin, x_bottom_margin)

    loop = asyncio.get_running_loop()
    start_time = time.perf_counter()

    try:
        feature_vector = await loop.run_in_executor(
            _proc_pool,
            extract_chunk_features,
            img_matrix,
            x_top_margin,
            x_bottom_margin,
            x_feature_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature extraction failed: {e}")

    calc_time_ms = (time.perf_counter() - start_time) * 1000

    return Response(
        content=feature_vector.tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Computation-Time-ms": f"{calc_time_ms:.2f}",
            "X-Feature-Dim": str(feature_vector.shape[0]),
            "X-Dtype": str(feature_vector.dtype),
        },
    )