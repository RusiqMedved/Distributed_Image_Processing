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
_cache_lock = asyncio.Lock()
CACHE_TTL_SECONDS = 60.0
CACHE_CLEANUP_INTERVAL_SECONDS = 30.0


class GlobalStatsPayload(BaseModel):
    global_mean: float
    global_std: float
    global_min: float
    global_max: float


async def cleanup_expired_cache() -> None:
    """Removes abandoned intermediate chunks older than CACHE_TTL_SECONDS."""
    now = time.monotonic()
    async with _cache_lock:
        expired_ids = [
            cid for cid, (_, ts) in _chunk_cache.items()
            if (now - ts) > CACHE_TTL_SECONDS
        ]
        for cid in expired_ids:
            del _chunk_cache[cid]


async def _periodic_cache_cleanup() -> None:
    """Periodically purges expired MapReduce cache entries in the background."""
    try:
        while True:
            await asyncio.sleep(CACHE_CLEANUP_INTERVAL_SECONDS)
            await cleanup_expired_cache()
    except asyncio.CancelledError:
        pass


async def parse_matrix_body(
    request: Request,
    rows: int,
    cols: int,
    dtype_str: str,
) -> np.ndarray:
    if rows <= 0 or cols <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"Matrix dimensions must be positive, got ({rows}, {cols}).",
        )

    try:
        dtype = np.dtype(dtype_str)
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid dtype '{dtype_str}': {e}")

    raw_b = await request.body()
    expected_bytes = rows * cols * dtype.itemsize
    if len(raw_b) != expected_bytes:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Payload size mismatch: expected {expected_bytes} bytes for "
                f"shape ({rows}, {cols}) and dtype {dtype}, got {len(raw_b)} bytes."
            ),
        )

    try:
        return np.frombuffer(raw_b, dtype=dtype).reshape((rows, cols))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Matrix reconstruction failed: {e}")


def execute_phase1(
    img_matrix: np.ndarray,
    filter_name: str,
    top_margin: int,
    bottom_margin: int,
) -> tuple[np.ndarray, dict]:
    """Runs Stage 1 math and extracts margin-stripped local stats in a worker process."""
    if filter_name == "canny":
        intermediate = canny_stage1_nms(img_matrix)
    else:
        entry = FILTER_REGISTRY.get(filter_name)
        if not entry:
            raise ValueError(f"Invalid filter: {filter_name}")
        intermediate = entry["func"](img_matrix, raw_float=True)

    stats = compute_chunk_stats(intermediate, top_margin, bottom_margin)
    return intermediate, stats


def execute_phase2(
    intermediate: np.ndarray,
    filter_name: str,
    normalize: str,
    global_stats: dict,
    raw_float: bool,
) -> np.ndarray:
    """Applies global Canny hysteresis and/or global ML normalization to a cached chunk."""
    result = intermediate

    if filter_name == "canny":
        canny_as_float = True if normalize != "none" else raw_float
        result = canny_stage2_hysteresis(
            result,
            global_max=global_stats["global_max"],
            raw_float=canny_as_float,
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
    elif filter_name != "canny" and not raw_float:
        result = np.clip(result, 0, 255).astype(np.uint8)

    return result


def execute_filter(img_matrix: np.ndarray, filter_name: str) -> np.ndarray:
    entry = FILTER_REGISTRY.get(filter_name)
    if not entry:
        raise ValueError(f"Invalid filter: {filter_name}")
    return entry["func"](img_matrix)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _proc_pool
    _proc_pool = ProcessPoolExecutor()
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
            _chunk_cache.clear()
        if _proc_pool:
            _proc_pool.shutdown(wait=True)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health_check():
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
):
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
async def compute_pipeline_chunk(
    request: Request,
    x_row_count: int = Header(..., alias="X-Row-Count"),
    x_col_count: int = Header(..., alias="X-Col-Count"),
    x_dtype: str = Header(..., alias="X-Dtype"),
    x_filters: str = Header(..., alias="X-Filters"),
    x_mode: str = Header(..., alias="X-Mode"),
    x_raw_float: bool = Header(False, alias="X-Raw-Float"),
):
    filter_names = [f.strip() for f in x_filters.split(",") if f.strip()]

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
    if x_filter not in FILTER_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown filter: {x_filter}")

    await cleanup_expired_cache()
    img_matrix = await parse_matrix_body(request, x_row_count, x_col_count, x_dtype)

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
        _chunk_cache[x_chunk_id] = (intermediate_matrix, time.monotonic())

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
):
    if x_filter not in FILTER_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown filter: {x_filter}")

    if x_normalize not in ("none", "z_score", "min_max"):
        raise HTTPException(status_code=400, detail=f"Invalid normalize mode: {x_normalize}")

    async with _cache_lock:
        cached_entry = _chunk_cache.pop(x_chunk_id, None)

    if cached_entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Cached chunk '{x_chunk_id}' not found or expired.",
        )

    intermediate_matrix, _ = cached_entry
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
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Phase 2 computation failed: {e}")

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


@app.post("/extract-features-chunk")
async def extract_features_chunk(
    request: Request,
    x_row_count: int = Header(..., alias="X-Row-Count"),
    x_col_count: int = Header(..., alias="X-Col-Count"),
    x_dtype: str = Header(..., alias="X-Dtype"),
    x_top_margin: int = Header(..., alias="X-Top-Margin"),
    x_bottom_margin: int = Header(..., alias="X-Bottom-Margin"),
    x_feature_type: str = Header("combined", alias="X-Feature-Type"),
):
    if x_feature_type not in ("hog", "stats", "combined"):
        raise HTTPException(status_code=400, detail=f"There is no feature type {x_feature_type}")

    img_matrix = await parse_matrix_body(request, x_row_count, x_col_count, x_dtype)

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