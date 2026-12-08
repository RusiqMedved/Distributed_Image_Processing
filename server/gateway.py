import io
import os
import time
import uuid
import asyncio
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
from server.load_balancer import LoadBalancer, WorkerNode

DEFAULT_WORKER_URLS = [
    "http://worker1:8000",
    "http://worker2:8000",
    "http://worker3:8000",
    "http://worker4:8000",
]

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
HEARTBEAT_INTERVAL_SECONDS = 15.0

_http_client: httpx.AsyncClient | None = None
_load_balancer: LoadBalancer | None = None

def _load_worker_urls() -> list[str]:
    env_urls = os.getenv("WORKER_URLS", "")
    parsed = [u.strip().rstrip("/") for u in env_urls.split(",") if u.strip()]
    return parsed if parsed else DEFAULT_WORKER_URLS


WORKER_URLS = _load_worker_urls()

_http_client: httpx.AsyncClient | None = None
_load_balancer: LoadBalancer | None = None


def _extract_error_detail(response: httpx.Response) -> str:
    """Extracts FastAPI's JSON 'detail' message from a worker error response when present."""
    try:
        data = response.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except ValueError:
        pass
    return response.text or f"Worker returned HTTP {response.status_code}"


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
    global _http_client, _load_balancer
    _http_client = httpx.AsyncClient(timeout=30.0)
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


def _parse_matrix(response: httpx.Response) -> np.ndarray:
    dtype = np.dtype(response.headers["X-Dtype"])
    rows = int(response.headers["X-Row-Count"])
    cols = int(response.headers["X-Col-Count"])
    ch = response.headers.get("X-Channel-Count")
    shape = (rows, cols, int(ch)) if ch is not None else (rows, cols)
    return np.frombuffer(response.content, dtype=dtype).reshape(shape)

async def _read_and_decode_image(
    file: UploadFile,
    resize_dim: int | None = None,
) -> np.ndarray:
    """Validates MIME type and max upload size, then decodes a grayscale 2D NumPy matrix."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Only images are allowed.")

    img_b = await file.read(MAX_FILE_SIZE + 1)
    if len(img_b) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE // (1024 * 1024)} MB.",
        )

    try:
        img = Image.open(io.BytesIO(img_b)).convert("L")
        if resize_dim is not None:
            img = img.resize((resize_dim, resize_dim), Image.Resampling.BILINEAR)
        return np.array(img)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image data.")

async def _dispatch_with_failover(
    endpoint: str,
    chunk: np.ndarray,
    extra_headers: dict[str, str],
    parser: Callable[[httpx.Response, WorkerNode], Any],
    strategy: str,
    max_retries: int = 3,
) -> Any:
    headers = {
        "X-Row-Count": str(chunk.shape[0]),
        "X-Col-Count": str(chunk.shape[1]),
        "X-Dtype": str(chunk.dtype),
        **extra_headers,
    }
    payload = chunk.tobytes()

    for _ in range(max_retries):
        worker = await _load_balancer.get_worker(strategy)
        start_t = time.perf_counter()
        calc_t_ms = 0.0
        succeeded = False
        try:
            resp = await _http_client.post(f"{worker.url}{endpoint}", content=payload, headers=headers)
            resp.raise_for_status()
            calc_t_ms = float(resp.headers.get("X-Computation-Time-ms", 0)) or (time.perf_counter() - start_t) * 1000
            result = parser(resp, worker)
            succeeded = True
            return result
        except httpx.HTTPStatusError as e:
            if 400 <= e.response.status_code < 500:
                raise HTTPException(
                    status_code=e.response.status_code,
                    detail=_extract_error_detail(e.response),
                )
            print(f"Worker {worker.url} failed on {endpoint}: {e}. Retrying...")
            await _load_balancer.mark_unhealthy(worker)
        except httpx.RequestError as e:
            print(f"Worker {worker.url} failed on {endpoint}: {e}. Retrying...")
            await _load_balancer.mark_unhealthy(worker)
        finally:
            await _load_balancer.release_worker(worker, calc_t_ms, succeeded=succeeded)

    raise HTTPException(status_code=502, detail=f"All attempts to {endpoint} failed.")


async def dispatch_chunk(
    chunk: np.ndarray, top_margin: int, bottom_margin: int,
    filter_type: str, strategy: str, max_retries: int = 3,
) -> tuple:
    return await _dispatch_with_failover(
        "/compute-chunk", chunk, {"X-Filter": filter_type},
        lambda r, _: (_parse_matrix(r), top_margin, bottom_margin),
        strategy, max_retries,
    )


async def dispatch_phase1(
    chunk: np.ndarray, top_margin: int, bottom_margin: int,
    filter_type: str, chunk_id: str, strategy: str, max_retries: int = 3,
) -> tuple[dict, str, WorkerNode, int, int]:
    return await _dispatch_with_failover(
        "/map-chunk", chunk,
        {"X-Filter": filter_type, "X-Chunk-ID": chunk_id,
         "X-Top-Margin": str(top_margin), "X-Bottom-Margin": str(bottom_margin)},
        lambda r, w: (r.json(), chunk_id, w, top_margin, bottom_margin),
        strategy, max_retries,
    )


async def dispatch_phase2(
    chunk_id: str, worker: WorkerNode, top_margin: int, bottom_margin: int,
    filter_type: str, normalize: str, global_stats: dict, raw_float: bool,
) -> tuple[np.ndarray, int, int]:
    headers = {
        "X-Chunk-ID": chunk_id, "X-Filter": filter_type,
        "X-Normalize": normalize, "X-Raw-Float": str(raw_float).lower(),
    }
    try:
        resp = await _http_client.post(f"{worker.url}/finalize-chunk", json=global_stats, headers=headers)
        resp.raise_for_status()
        return (_parse_matrix(resp), top_margin, bottom_margin)
    except httpx.HTTPStatusError as e:
        if 400 <= e.response.status_code < 500:
            raise HTTPException(
                status_code=e.response.status_code,
                detail=_extract_error_detail(e.response),
            )
        print(f"Worker {worker.url} failed during Phase 2 for chunk {chunk_id}: {e}")
        await _load_balancer.mark_unhealthy(worker)
        raise HTTPException(status_code=502, detail=f"Phase 2 finalization failed on {worker.url}: {e}")
    except httpx.RequestError as e:
        print(f"Worker {worker.url} failed during Phase 2 for chunk {chunk_id}: {e}")
        await _load_balancer.mark_unhealthy(worker)
        raise HTTPException(status_code=502, detail=f"Phase 2 finalization failed on {worker.url}: {e}")


async def dispatch_pipeline_chunk(
    chunk: np.ndarray, top_margin: int, bottom_margin: int,
    filters_str: str, mode: str, raw_float: bool, strategy: str, max_retries: int = 3,
) -> tuple:
    return await _dispatch_with_failover(
        "/compute-pipeline-chunk", chunk,
        {"X-Filters": filters_str, "X-Mode": mode, "X-Raw-Float": str(raw_float).lower()},
        lambda r, _: (_parse_matrix(r), top_margin, bottom_margin),
        strategy, max_retries,
    )


async def dispatch_feature_chunk(
    chunk: np.ndarray, top_margin: int, bottom_margin: int,
    feature_type: str, strategy: str, max_retries: int = 3,
) -> np.ndarray:
    return await _dispatch_with_failover(
        "/extract-features-chunk", chunk,
        {"X-Top-Margin": str(top_margin), "X-Bottom-Margin": str(bottom_margin), "X-Feature-Type": feature_type},
        lambda r, _: np.frombuffer(r.content, dtype=np.dtype(r.headers["X-Dtype"])).reshape((int(r.headers["X-Feature-Dim"]),)),
        strategy, max_retries,
    )


@app.post("/process")
async def process_image(
    file: UploadFile = File(...),
    filter_type: str = Form(...),
    chunks: int = Form(1, ge=1, le=16),
    lb_strategy: str = Form("least_connections"),
    normalize: str = Form("none"),
    output_format: str = Form("jpeg"),
):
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

    try:
        if not needs_two_phase:
            # Fast Path: Single-pass stateless scatter-gather
            tasks = [
                dispatch_chunk(chunk, top, bot, filter_type, lb_strategy)
                for chunk, top, bot in chunks_info
            ]
            processed_chunks_info = await asyncio.gather(*tasks)
        else:
            # Two-Phase MapReduce Path
            request_id = str(uuid.uuid4())

            # Phase 1: Scatter & Cache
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
            phase1_results = await asyncio.gather(*phase1_tasks)

            # Synchronization Barrier: Master Global Reduce
            stats_list = [res[0] for res in phase1_results]
            global_stats = reduce_global_stats(stats_list)

            # Phase 2: Sticky Broadcast & Finalize
            use_raw_float = (output_format == "npz") or (normalize != "none")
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
                )
                for _, chunk_id, worker, top, bot in phase1_results
            ]
            processed_chunks_info = await asyncio.gather(*phase2_tasks)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    result_matrix = merge_chunks_vertically(processed_chunks_info)

    if output_format == "npz":
        buf = io.BytesIO()
        save_kwargs = {
            "tensor": result_matrix.astype(np.float32),
            "filter_type": np.array(filter_type),
            "normalize": np.array(normalize),
        }
        if global_stats is not None:
            save_kwargs["global_mean"] = np.array(global_stats["global_mean"], dtype=np.float64)
            save_kwargs["global_std"] = np.array(global_stats["global_std"], dtype=np.float64)
            save_kwargs["global_min"] = np.array(global_stats["global_min"], dtype=np.float64)
            save_kwargs["global_max"] = np.array(global_stats["global_max"], dtype=np.float64)

        np.savez_compressed(buf, **save_kwargs)
        return Response(
            content=buf.getvalue(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="process_output.npz"'},
        )

    result_img = Image.fromarray(np.clip(result_matrix, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    pil_format = "PNG" if output_format == "png" else "JPEG"
    media_type = "image/png" if output_format == "png" else "image/jpeg"
    result_img.save(buf, format=pil_format)

    return Response(content=buf.getvalue(), media_type=media_type)

@app.post("/pipeline")
async def process_pipeline(
    file: UploadFile = File(...),
    filters: str = Form(...),
    mode: str = Form("sequential"),
    chunks: int = Form(1, ge=1, le=16),
    output_format: str = Form("npz"),
    lb_strategy: str = Form("least_connections"),
):

    filter_list = [f.strip() for f in filters.split(",") if f.strip()]
    if not filter_list:
        raise HTTPException(status_code=400, detail="Filter list cannot be empty.")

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

    result_matrix = merge_chunks_vertically(processed_chunks_info)

    if output_format == "npz":
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            tensor=result_matrix.astype(np.float32),
            channel_names=np.array(filter_list),
            mode=np.array(mode),
        )
        return Response(
            content=buf.getvalue(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="pipeline_output.npz"'},
        )

    # JPEG or PNG serialization
    if result_matrix.ndim == 3:
        rgb_uint8 = np.clip(result_matrix, 0, 255).astype(np.uint8)
        result_img = Image.fromarray(rgb_uint8, mode="RGB")
    else:
        result_img = Image.fromarray(np.clip(result_matrix, 0, 255).astype(np.uint8))

    buf = io.BytesIO()
    pil_format = "PNG" if output_format == "png" else "JPEG"
    media_type = "image/png" if output_format == "png" else "image/jpeg"
    result_img.save(buf, format=pil_format)

    return Response(content=buf.getvalue(), media_type=media_type)

@app.post("/extract-features")
async def extract_features(
    file: UploadFile = File(...),
    resize_dim: int = Form(128, ge=32, le=512),
    feature_type: str = Form("combined"),
    chunks: int = Form(4, ge=1, le=16),
    lb_strategy: str = Form("least_connections"),
    response_format: str = Form("json"),
):

    if resize_dim % 16 != 0:
        raise HTTPException(
            status_code=400,
            detail="resize_dim must be a multiple of 16 (e.g., 64, 128, 256).",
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
        headers={"Content-Disposition": 'attachment; filename="features.npy"'},
    )