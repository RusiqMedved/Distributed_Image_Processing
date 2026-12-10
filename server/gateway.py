import io
import os
import time
import uuid
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, Callable

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response

from server.image_math import FILTER_REGISTRY
from server.processing import (
    calculate_pipeline_margin,
    chunk_matrix_horizontally,
    merge_chunks_vertically,
    reduce_global_stats,
    chunk_matrix_cell_aligned,
    merge_feature_vectors,
)
from server.load_balancer import LoadBalancer, WorkerNode, VALID_STRATEGIES

# ---------------------------------------------------------------------------
# Configuration & Shared Cluster State
# ---------------------------------------------------------------------------

DEFAULT_WORKER_URLS = [
    "http://worker1:8000",
    "http://worker2:8000",
    "http://worker3:8000",
    "http://worker4:8000",
]

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB upload cap
MAX_IMAGE_DIM = 4096
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_DIM * MAX_IMAGE_DIM
HEARTBEAT_INTERVAL_SECONDS = 15.0
WORKER_TIMEOUT_SECONDS = float(os.getenv("WORKER_TIMEOUT_SECONDS", "10.0"))
MAX_PIPELINE_FILTERS = max(1, int(os.getenv("MAX_PIPELINE_FILTERS", "10")))
MAX_PIPELINE_TENSOR_BYTES = max(
    1, int(os.getenv("MAX_PIPELINE_TENSOR_BYTES", str(256 * 1024 * 1024)))
)

logger = logging.getLogger(__name__)
_http_client: httpx.AsyncClient | None = None
_load_balancer: LoadBalancer | None = None


def _load_worker_urls() -> list[str]:
    """Parses comma-separated WORKER_URLS from the environment or falls back to default Docker Compose URLs."""
    env_urls = os.getenv("WORKER_URLS", "")
    parsed = [u.strip().rstrip("/") for u in env_urls.split(",") if u.strip()]
    return parsed if parsed else DEFAULT_WORKER_URLS


WORKER_URLS = _load_worker_urls()


# ---------------------------------------------------------------------------
# Validation, Codec & Protocol Helpers
# ---------------------------------------------------------------------------

def _validate_lb_strategy(lb_strategy: str) -> None:
    """Validates that the requested load-balancer strategy is supported, raising HTTP 400 otherwise."""
    if lb_strategy not in VALID_STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid lb_strategy '{lb_strategy}'. Expected one of: {sorted(VALID_STRATEGIES)}.",
        )


def _decode_image_bytes(img_b: bytes, resize_dim: int | None) -> np.ndarray:
    """Decodes raw image bytes with Pillow, enforces max dimensions, converts to grayscale, and optionally resizes."""
    with Image.open(io.BytesIO(img_b)) as raw_img:
        if raw_img.width > MAX_IMAGE_DIM or raw_img.height > MAX_IMAGE_DIM:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Image dimensions ({raw_img.width}x{raw_img.height}) exceed "
                    f"maximum {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}."
                ),
            )
        img = raw_img.convert("L")
        if resize_dim is not None:
            img = img.resize((resize_dim, resize_dim), Image.Resampling.BILINEAR)
        return np.array(img)


async def _read_and_decode_image(
    file: UploadFile,
    resize_dim: int | None = None,
) -> np.ndarray:
    """Validates MIME type and upload size, then offloads image decoding to a worker thread."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Only images are allowed.")

    img_b = await file.read(MAX_FILE_SIZE + 1)
    if len(img_b) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE // (1024 * 1024)} MB.",
        )

    try:
        return await asyncio.to_thread(_decode_image_bytes, img_b, resize_dim)
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Image exceeds maximum allowed pixel count.")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid or corrupted image data.")


def _encode_npz_bytes(**arrays) -> bytes:
    """Serializes one or more NumPy arrays into compressed in-memory .npz bytes."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _encode_image_bytes(matrix: np.ndarray, output_format: str) -> bytes:
    """Clips a 2D/3D matrix to uint8 [0, 255] and encodes it as in-memory JPEG or PNG bytes."""
    clipped = np.clip(matrix, 0, 255).astype(np.uint8)
    result_img = Image.fromarray(clipped, mode="RGB") if clipped.ndim == 3 else Image.fromarray(clipped)
    buf = io.BytesIO()
    pil_format = "PNG" if output_format == "png" else "JPEG"
    result_img.save(buf, format=pil_format)
    return buf.getvalue()


def _extract_error_detail(response: httpx.Response) -> str:
    """Extracts FastAPI's JSON 'detail' message (or raw text) from an upstream worker error response."""
    try:
        data = response.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except ValueError:
        pass
    return response.text or f"Worker returned HTTP {response.status_code}"


def _extract_calc_time_ms(resp: httpx.Response, start_t: float) -> float:
    """Reads worker compute time from X-Computation-Time-ms, falling back to measured wall-clock RTT."""
    if "X-Computation-Time-ms" in resp.headers:
        try:
            return float(resp.headers["X-Computation-Time-ms"])
        except ValueError:
            pass
    return (time.perf_counter() - start_t) * 1000.0


def _parse_matrix(response: httpx.Response) -> np.ndarray:
    """Reconstructs a 2D or 3D NumPy array from a worker's binary response body and shape/dtype headers."""
    dtype = np.dtype(response.headers["X-Dtype"])
    rows = int(response.headers["X-Row-Count"])
    cols = int(response.headers["X-Col-Count"])
    ch = response.headers.get("X-Channel-Count")
    shape = (rows, cols, int(ch)) if ch is not None else (rows, cols)
    return np.frombuffer(response.content, dtype=dtype).reshape(shape)


async def _evict_cached_chunks(entries: list[tuple[str, WorkerNode]]) -> None:
    """Best-effort concurrent eviction of orphaned MapReduce cache entries after a partial failure."""
    if not entries or _http_client is None:
        return

    async def _evict_one(chunk_id: str, worker: WorkerNode) -> None:
        try:
            await _http_client.post(
                f"{worker.url}/evict-chunk",
                headers={"X-Chunk-ID": chunk_id},
                timeout=2.0,
            )
        except httpx.RequestError as e:
            logger.debug("Best-effort eviction failed for %s on %s: %s", chunk_id, worker.url, e)

    await asyncio.gather(
        *(_evict_one(cid, worker) for cid, worker in entries),
        return_exceptions=True,
    )


# ---------------------------------------------------------------------------
# Worker Dispatch & Failover Layer
# ---------------------------------------------------------------------------

async def _dispatch_with_failover(
    endpoint: str,
    chunk: np.ndarray,
    extra_headers: dict[str, str],
    parser: Callable[[httpx.Response, WorkerNode], Any],
    strategy: str,
    max_retries: int = 3,
) -> Any:
    """Dispatches a binary chunk via the load balancer with 5xx/network failover and 503 overload rerouting."""
    headers = {
        "X-Row-Count": str(chunk.shape[0]),
        "X-Col-Count": str(chunk.shape[1]),
        "X-Dtype": str(chunk.dtype),
        **extra_headers,
    }
    payload = chunk.tobytes()
    work_units = (chunk.shape[0] * chunk.shape[1]) / 1_000_000.0

    overloaded_workers: set[WorkerNode] = set()
    saw_overload = False

    for attempt in range(max_retries):
        try:
            worker = await _load_balancer.get_worker(strategy, exclude=overloaded_workers)
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        already_overloaded = worker in overloaded_workers
        start_t = time.perf_counter()
        calc_t_ms = 0.0
        succeeded = False
        try:
            resp = await _http_client.post(f"{worker.url}{endpoint}", content=payload, headers=headers)
            resp.raise_for_status()
            calc_t_ms = _extract_calc_time_ms(resp, start_t)
            result = parser(resp, worker)
            succeeded = True
            return result
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if 400 <= status < 500:
                raise HTTPException(
                    status_code=status,
                    detail=_extract_error_detail(e.response),
                )
            if status == 503:
                saw_overload = True
                overloaded_workers.add(worker)
                print(f"Worker {worker.url} busy (503) on {endpoint}. Routing to another worker...")
                if already_overloaded and attempt < max_retries - 1:
                    await asyncio.sleep(0.05 * (attempt + 1))
            else:
                print(f"Worker {worker.url} failed on {endpoint}: {e}. Retrying...")
                await _load_balancer.mark_unhealthy(worker)
        except httpx.RequestError as e:
            print(f"Worker {worker.url} failed on {endpoint}: {e}. Retrying...")
            await _load_balancer.mark_unhealthy(worker)
        finally:
            await _load_balancer.release_worker(worker, calc_t_ms, succeeded=succeeded, work_units=work_units)

    if saw_overload:
        raise HTTPException(
            status_code=503,
            detail=f"Cluster workers temporarily overloaded on {endpoint}. Retry later.",
        )
    raise HTTPException(status_code=502, detail=f"All attempts to {endpoint} failed.")


async def _dispatch_sticky(
    endpoint: str,
    worker: WorkerNode,
    json_body: dict,
    headers: dict[str, str],
    parser: Callable[[httpx.Response], Any],
    stage_label: str,
    work_units: float = 1.0,
    max_overload_retries: int = 2,
) -> Any:
    """Sticky-routes a stateful MapReduce stage to the worker caching the chunk, with LB tracking and 503 retries."""
    for attempt in range(max_overload_retries + 1):
        await _load_balancer.acquire_worker(worker)
        start_t = time.perf_counter()
        calc_t_ms = 0.0
        succeeded = False
        retry_overload = False
        try:
            resp = await _http_client.post(
                f"{worker.url}{endpoint}",
                json=json_body,
                headers=headers,
            )
            resp.raise_for_status()
            calc_t_ms = _extract_calc_time_ms(resp, start_t)
            result = parser(resp)
            succeeded = True
            return result
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status == 404:
                logger.warning(
                    "Worker %s lost cached state during %s (HTTP 404): %s",
                    worker.url,
                    stage_label,
                    _extract_error_detail(e.response),
                )
                raise HTTPException(
                    status_code=503,
                    detail="Intermediate processing state expired or was lost. Please retry the request.",
                )
            if 400 <= status < 500:
                raise HTTPException(
                    status_code=status,
                    detail=_extract_error_detail(e.response),
                )
            if status == 503:
                logger.warning(
                    "Worker %s temporarily overloaded (503) during %s (attempt %d/%d).",
                    worker.url,
                    stage_label,
                    attempt + 1,
                    max_overload_retries + 1,
                )
                if attempt < max_overload_retries:
                    retry_overload = True
                else:
                    raise HTTPException(
                        status_code=503,
                        detail="Cluster worker temporarily overloaded. Please retry later.",
                    )
            else:
                logger.error("Worker %s failed during %s: %s", worker.url, stage_label, e)
                await _load_balancer.mark_unhealthy(worker)
                raise HTTPException(
                    status_code=502,
                    detail="A cluster worker failed during processing. Please retry later.",
                )
        except httpx.RequestError as e:
            logger.error("Worker %s unreachable during %s: %s", worker.url, stage_label, e)
            await _load_balancer.mark_unhealthy(worker)
            raise HTTPException(
                status_code=502,
                detail="Communication with a cluster worker failed. Please retry later.",
            )
        finally:
            await _load_balancer.release_worker(
                worker,
                calc_t_ms,
                succeeded=succeeded,
                work_units=work_units,
            )

        if retry_overload:
            await asyncio.sleep(0.05 * (attempt + 1))

    raise HTTPException(
        status_code=503,
        detail="Cluster worker temporarily overloaded. Please retry later.",
    )


async def dispatch_chunk(
    chunk: np.ndarray,
    top_margin: int,
    bottom_margin: int,
    filter_type: str,
    strategy: str,
    raw_float: bool = False,
    max_retries: int = 3,
) -> tuple:
    """Dispatches a single-pass stateless filter task to a worker's /compute-chunk endpoint."""
    return await _dispatch_with_failover(
        "/compute-chunk",
        chunk,
        {"X-Filter": filter_type, "X-Raw-Float": str(raw_float).lower()},
        lambda r, _: (_parse_matrix(r), top_margin, bottom_margin),
        strategy,
        max_retries,
    )


async def dispatch_phase1(
    chunk: np.ndarray,
    top_margin: int,
    bottom_margin: int,
    filter_type: str,
    chunk_id: str,
    strategy: str,
    max_retries: int = 3,
) -> tuple[dict, str, WorkerNode, int, int]:
    """Dispatches a MapReduce Phase 1 chunk to /map-chunk and returns its local stats and owning worker."""
    return await _dispatch_with_failover(
        "/map-chunk",
        chunk,
        {
            "X-Filter": filter_type,
            "X-Chunk-ID": chunk_id,
            "X-Top-Margin": str(top_margin),
            "X-Bottom-Margin": str(bottom_margin),
        },
        lambda r, w: (r.json(), chunk_id, w, top_margin, bottom_margin),
        strategy,
        max_retries,
    )


async def dispatch_canny_hysteresis(
    chunk_id: str,
    worker: WorkerNode,
    top_margin: int,
    bottom_margin: int,
    global_max: float,
    work_units: float = 1.0,
) -> dict:
    """Sticky-dispatches global_max to /canny-hysteresis-chunk for 3-phase Canny normalization."""
    return await _dispatch_sticky(
        endpoint="/canny-hysteresis-chunk",
        worker=worker,
        json_body={"global_max": global_max},
        headers={
            "X-Chunk-ID": chunk_id,
            "X-Top-Margin": str(top_margin),
            "X-Bottom-Margin": str(bottom_margin),
        },
        parser=lambda r: r.json(),
        stage_label=f"Canny hysteresis (chunk {chunk_id})",
        work_units=work_units,
    )


async def dispatch_phase2(
    chunk_id: str,
    worker: WorkerNode,
    top_margin: int,
    bottom_margin: int,
    filter_type: str,
    normalize: str,
    global_stats: dict,
    raw_float: bool,
    skip_canny: bool = False,
    work_units: float = 1.0,
) -> tuple[np.ndarray, int, int]:
    """Sticky-dispatches global statistics to /finalize-chunk and returns the finalized chunk matrix."""
    return await _dispatch_sticky(
        endpoint="/finalize-chunk",
        worker=worker,
        json_body=global_stats,
        headers={
            "X-Chunk-ID": chunk_id,
            "X-Filter": filter_type,
            "X-Normalize": normalize,
            "X-Raw-Float": str(raw_float).lower(),
            "X-Skip-Canny": str(skip_canny).lower(),
        },
        parser=lambda r: (_parse_matrix(r), top_margin, bottom_margin),
        stage_label=f"Phase 2 finalization (chunk {chunk_id})",
        work_units=work_units,
    )


async def dispatch_pipeline_chunk(
    chunk: np.ndarray,
    top_margin: int,
    bottom_margin: int,
    filters_str: str,
    mode: str,
    raw_float: bool,
    strategy: str,
    max_retries: int = 3,
) -> tuple:
    """Dispatches a sequential or stacked multi-filter chunk to /compute-pipeline-chunk."""
    return await _dispatch_with_failover(
        "/compute-pipeline-chunk",
        chunk,
        {"X-Filters": filters_str, "X-Mode": mode, "X-Raw-Float": str(raw_float).lower()},
        lambda r, _: (_parse_matrix(r), top_margin, bottom_margin),
        strategy,
        max_retries,
    )


async def dispatch_feature_chunk(
    chunk: np.ndarray,
    top_margin: int,
    bottom_margin: int,
    feature_type: str,
    strategy: str,
    max_retries: int = 3,
) -> np.ndarray:
    """Dispatches a cell-aligned strip to /extract-features-chunk and parses the returned 1D feature vector."""
    return await _dispatch_with_failover(
        "/extract-features-chunk",
        chunk,
        {
            "X-Top-Margin": str(top_margin),
            "X-Bottom-Margin": str(bottom_margin),
            "X-Feature-Type": feature_type,
        },
        lambda r, _: np.frombuffer(r.content, dtype=np.dtype(r.headers["X-Dtype"])).reshape(
            (int(r.headers["X-Feature-Dim"]),)
        ),
        strategy,
        max_retries,
    )


# ---------------------------------------------------------------------------
# Background Health Monitoring & App Lifecycle
# ---------------------------------------------------------------------------

async def _monitor_unhealthy_workers(
    interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
) -> None:
    """Periodically pings /health on unhealthy workers and restores them once recovered."""
    while True:
        await asyncio.sleep(interval_seconds)
        if _load_balancer is None or _http_client is None:
            continue

        unhealthy_workers = await _load_balancer.get_unhealthy_workers()
        for worker in unhealthy_workers:
            try:
                resp = await _http_client.get(f"{worker.url}/health", timeout=3.0)
                if resp.status_code == 200:
                    await _load_balancer.mark_healthy(worker)
                    print(f"Worker {worker.url} recovered and marked healthy.")
            except httpx.RequestError:
                pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes the pooled AsyncClient, LoadBalancer, and health-check heartbeat on startup and cleans up on shutdown."""
    global _http_client, _load_balancer
    _http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(WORKER_TIMEOUT_SECONDS, connect=3.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )
    _load_balancer = LoadBalancer(WORKER_URLS)
    heartbeat_task = asyncio.create_task(_monitor_unhealthy_workers())
    try:
        yield
    finally:
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass
        await _http_client.aclose()


app = FastAPI(lifespan=lifespan)


# ---------------------------------------------------------------------------
# Public API Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def gateway_health():
    """Returns aggregate cluster health (healthy/degraded/unhealthy) and per-worker metrics."""
    if _load_balancer is None:
        raise HTTPException(status_code=503, detail="Gateway not initialized.")

    workers = await _load_balancer.get_cluster_status()
    healthy_count = sum(1 for w in workers if w["is_healthy"])
    if healthy_count == len(workers):
        status = "healthy"
    elif healthy_count > 0:
        status = "degraded"
    else:
        status = "unhealthy"

    return {
        "status": status,
        "healthy_workers": healthy_count,
        "total_workers": len(workers),
        "workers": workers,
    }


@app.post("/process")
async def process_image(
    file: UploadFile = File(...),
    filter_type: str = Form(...),
    chunks: int = Form(1, ge=1, le=16),
    lb_strategy: str = Form("least_connections"),
    normalize: str = Form("none"),
    output_format: str = Form("jpeg"),
):
    """Orchestrates fast-path, 2-phase, or 3-phase MapReduce filtering and global normalization."""
    _validate_lb_strategy(lb_strategy)

    if filter_type not in FILTER_REGISTRY:
        raise HTTPException(status_code=400, detail="Invalid filter type.")

    if normalize not in ("none", "z_score", "min_max"):
        raise HTTPException(
            status_code=400,
            detail="normalize must be 'none', 'z_score', or 'min_max'.",
        )

    output_format = output_format.lower()
    if output_format not in ("jpeg", "png", "npz"):
        raise HTTPException(
            status_code=400,
            detail="output_format must be 'jpeg', 'png', or 'npz'.",
        )

    if normalize != "none" and output_format != "npz":
        raise HTTPException(
            status_code=400,
            detail="Normalized outputs contain floating-point values and require output_format='npz'.",
        )

    img_matrix = await _read_and_decode_image(file)

    margin = FILTER_REGISTRY[filter_type]["radius"]
    chunks_info = chunk_matrix_horizontally(img_matrix, num_chunks=chunks, margin=margin)

    needs_two_phase = (filter_type == "canny") or (normalize != "none")
    global_stats: dict | None = None
    use_raw_float = (output_format == "npz") or (normalize != "none")

    cached_chunks: list[tuple[str, WorkerNode]] = []
    try:
        if not needs_two_phase:
            # Fast path: single-pass stateless scatter-gather
            tasks = [
                dispatch_chunk(chunk, top, bot, filter_type, lb_strategy, raw_float=use_raw_float)
                for chunk, top, bot in chunks_info
            ]
            processed_chunks_info = await asyncio.gather(*tasks)
        else:
            # MapReduce path: 2-phase (Canny or normalize) or 3-phase (Canny + normalize)
            request_id = str(uuid.uuid4())

            # Phase 1: scatter chunks, cache intermediates, and collect local core stats
            phase1_tasks = [
                dispatch_phase1(
                    chunk,
                    top,
                    bot,
                    filter_type,
                    f"{request_id}_{idx}",
                    lb_strategy,
                )
                for idx, (chunk, top, bot) in enumerate(chunks_info)
            ]
            raw_phase1 = await asyncio.gather(*phase1_tasks, return_exceptions=True)

            phase1_results = []
            first_error: BaseException | None = None
            for res in raw_phase1:
                if isinstance(res, BaseException):
                    if first_error is None:
                        first_error = res
                else:
                    phase1_results.append(res)
                    _, cid, worker, _, _ = res
                    cached_chunks.append((cid, worker))

            if first_error is not None:
                raise first_error

            # Barrier 1: reduce per-chunk stats into exact whole-image statistics
            stats_list = [res[0] for res in phase1_results]
            global_stats = reduce_global_stats(stats_list)
            skip_canny_in_finalize = False

            if filter_type == "canny" and normalize != "none":
                # Barrier 2: run distributed Canny hysteresis and recompute exact post-edge stats
                hyst_tasks = [
                    dispatch_canny_hysteresis(
                        chunk_id=chunk_id,
                        worker=worker,
                        top_margin=top,
                        bottom_margin=bot,
                        global_max=global_stats["global_max"],
                        work_units=stats["count"] / 1_000_000.0,
                    )
                    for stats, chunk_id, worker, top, bot in phase1_results
                ]
                raw_hyst = await asyncio.gather(*hyst_tasks, return_exceptions=True)
                edge_stats_list = []
                for res in raw_hyst:
                    if isinstance(res, BaseException):
                        raise res
                    edge_stats_list.append(res)

                global_stats = reduce_global_stats(edge_stats_list)
                skip_canny_in_finalize = True

            # Final phase: sticky-broadcast global stats and finalize each cached chunk
            phase2_tasks = [
                dispatch_phase2(
                    chunk_id=chunk_id,
                    worker=worker,
                    top_margin=top,
                    bottom_margin=bot,
                    filter_type=filter_type,
                    normalize=normalize,
                    global_stats=global_stats,
                    raw_float=use_raw_float,
                    skip_canny=skip_canny_in_finalize,
                    work_units=stats["count"] / 1_000_000.0,
                )
                for stats, chunk_id, worker, top, bot in phase1_results
            ]
            raw_phase2 = await asyncio.gather(*phase2_tasks, return_exceptions=True)
            processed_chunks_info = []
            for res in raw_phase2:
                if isinstance(res, BaseException):
                    raise res
                processed_chunks_info.append(res)

            cached_chunks.clear()
    except BaseException as e:
        if cached_chunks:
            to_evict = cached_chunks
            cached_chunks = []
            await asyncio.shield(_evict_cached_chunks(to_evict))
        if isinstance(e, HTTPException):
            raise
        if isinstance(e, Exception):
            logger.exception("Unhandled error in /process")
            raise HTTPException(status_code=500, detail="Internal server error during image processing.")
        raise

    result_matrix = await asyncio.to_thread(merge_chunks_vertically, processed_chunks_info)
    if output_format == "npz":
        save_kwargs = {
            "tensor": result_matrix.astype(np.float32, copy=False),
            "filter_type": np.array(filter_type),
            "normalize": np.array(normalize),
        }
        if global_stats is not None:
            if filter_type == "canny" and normalize == "none":
                save_kwargs["nms_global_max"] = np.array(
                    global_stats["global_max"], dtype=np.float64
                )
            else:
                save_kwargs["global_mean"] = np.array(global_stats["global_mean"], dtype=np.float64)
                save_kwargs["global_std"] = np.array(global_stats["global_std"], dtype=np.float64)
                save_kwargs["global_min"] = np.array(global_stats["global_min"], dtype=np.float64)
                save_kwargs["global_max"] = np.array(global_stats["global_max"], dtype=np.float64)

        content = await asyncio.to_thread(_encode_npz_bytes, **save_kwargs)
        return Response(
            content=content,
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="process_output.npz"'},
        )

    content = await asyncio.to_thread(_encode_image_bytes, result_matrix, output_format)
    media_type = "image/png" if output_format == "png" else "image/jpeg"
    return Response(content=content, media_type=media_type)


@app.post("/pipeline")
async def process_pipeline(
    file: UploadFile = File(...),
    filters: str = Form(...),
    mode: str = Form("sequential"),
    chunks: int = Form(1, ge=1, le=16),
    output_format: str = Form("npz"),
    lb_strategy: str = Form("least_connections"),
):
    """Executes distributed sequential filter chains or multi-channel (H, W, C) tensor stacks."""
    _validate_lb_strategy(lb_strategy)
    filter_list = [f.strip() for f in filters.split(",") if f.strip()]
    if not filter_list:
        raise HTTPException(status_code=400, detail="Filter list cannot be empty.")

    if len(filter_list) > MAX_PIPELINE_FILTERS:
        raise HTTPException(
            status_code=400,
            detail=f"Too many filters ({len(filter_list)}). Maximum allowed is {MAX_PIPELINE_FILTERS}.",
        )

    invalid_filters = [f for f in filter_list if f not in FILTER_REGISTRY]
    if invalid_filters:
        raise HTTPException(status_code=400, detail=f"Invalid filters: {invalid_filters}")

    if "canny" in filter_list:
        raise HTTPException(
            status_code=400,
            detail=(
                "Filter 'canny' requires global MapReduce thresholding and is not supported in "
                "stateless /pipeline requests. Use /process for Canny, or 'sobel' for pipeline stacks."
            ),
        )

    if mode not in ("sequential", "stack"):
        raise HTTPException(status_code=400, detail="Mode must be 'sequential' or 'stack'.")

    output_format = output_format.lower()
    if output_format not in ("jpeg", "png", "npz"):
        raise HTTPException(status_code=400, detail="output_format must be 'jpeg', 'png', or 'npz'.")

    if mode == "stack" and output_format in ("jpeg", "png") and len(filter_list) != 3:
        raise HTTPException(
            status_code=400,
            detail="Stack mode requires output_format='npz' unless exactly 3 filters are selected for RGB output.",
        )

    img_matrix = await _read_and_decode_image(file)

    margin = calculate_pipeline_margin(filter_list, mode)
    chunks_info = chunk_matrix_horizontally(img_matrix, num_chunks=chunks, margin=margin)

    normalized_filters_str = ",".join(filter_list)
    use_raw_float = output_format == "npz"
    if mode == "stack":
        out_itemsize = np.dtype(np.float32).itemsize if use_raw_float else 1
        estimated_tensor_bytes = (
            img_matrix.shape[0] * img_matrix.shape[1] * len(filter_list) * out_itemsize
        )
        if estimated_tensor_bytes > MAX_PIPELINE_TENSOR_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Estimated stacked tensor size ({estimated_tensor_bytes} bytes) exceeds "
                    f"maximum {MAX_PIPELINE_TENSOR_BYTES} bytes."
                ),
            )

    tasks = [
        dispatch_pipeline_chunk(
            chunk, top, bot, normalized_filters_str, mode, use_raw_float, lb_strategy
        )
        for chunk, top, bot in chunks_info
    ]

    try:
        processed_chunks_info = await asyncio.gather(*tasks)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    result_matrix = await asyncio.to_thread(merge_chunks_vertically, processed_chunks_info)

    if output_format == "npz":
        content = await asyncio.to_thread(
            _encode_npz_bytes,
            tensor=result_matrix.astype(np.float32, copy=False),
            channel_names=np.array(filter_list),
            mode=np.array(mode),
        )
        return Response(
            content=content,
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="pipeline_output.npz"'},
        )

    content = await asyncio.to_thread(_encode_image_bytes, result_matrix, output_format)
    media_type = "image/png" if output_format == "png" else "image/jpeg"
    return Response(content=content, media_type=media_type)


@app.post("/extract-features")
async def extract_features(
    file: UploadFile = File(...),
    resize_dim: int = Form(128, ge=32, le=512),
    feature_type: str = Form("combined"),
    chunks: int = Form(4, ge=1, le=16),
    lb_strategy: str = Form("least_connections"),
    response_format: str = Form("json"),
):
    """Resizes an image and orchestrates distributed cell-aligned HOG/stats feature extraction."""
    _validate_lb_strategy(lb_strategy)
    if resize_dim % 16 != 0:
        raise HTTPException(
            status_code=400,
            detail="resize_dim must be a multiple of 16 (e.g., 64, 128, 256).",
        )

    max_chunks = resize_dim // 16
    if chunks > max_chunks:
        raise HTTPException(
            status_code=400,
            detail=(
                f"chunks ({chunks}) cannot exceed resize_dim // 16 ({max_chunks}) "
                "for cell-aligned feature extraction."
            ),
        )

    if feature_type not in ("hog", "stats", "combined"):
        raise HTTPException(
            status_code=400,
            detail="feature_type must be 'hog', 'stats', or 'combined'.",
        )

    response_format = response_format.lower()
    if response_format not in ("json", "npy"):
        raise HTTPException(
            status_code=400,
            detail="response_format must be 'json' or 'npy'.",
        )

    img_matrix = await _read_and_decode_image(file, resize_dim=resize_dim)

    margin = 1 if feature_type == "hog" else 3
    chunks_info = chunk_matrix_cell_aligned(
        img_matrix,
        num_chunks=chunks,
        margin=margin,
        unit_size=16,
    )

    tasks = [
        dispatch_feature_chunk(chunk, top, bot, feature_type, lb_strategy)
        for chunk, top, bot in chunks_info
    ]

    try:
        feature_vectors = await asyncio.gather(*tasks)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    global_vector = merge_feature_vectors(feature_vectors)

    if response_format == "json":
        return {
            "feature_dim": int(global_vector.shape[0]),
            "resize_dim": resize_dim,
            "chunks_used": len(chunks_info),
            "feature_type": feature_type,
            "features": global_vector.tolist(),
        }

    buf = io.BytesIO()
    np.save(buf, global_vector)
    return Response(
        content=buf.getvalue(),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": 'attachment; filename="features.npy"',
            "X-Chunks-Used": str(len(chunks_info)),
        },
    )