import io
import os
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import server.gateway as gateway
from server.gateway import app, MAX_FILE_SIZE
from server.load_balancer import LoadBalancer
from server.worker import app as worker_app
import server.worker as worker_module

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "res")
TEST_IMG = os.path.join(RES_DIR, "test.jpg")


# ---------------------------------------------------------------------------
# 1. LoadBalancer Unit Tests
# ---------------------------------------------------------------------------

def test_load_balancer_routing_health_and_failure_metrics():
    async def _run():
        lb = LoadBalancer(["http://w1:8000", "http://w2:8000", "http://w3:8000"])

        # Round-robin cycles in order
        w1 = await lb.get_worker("round_robin")
        w2 = await lb.get_worker("round_robin")
        w3 = await lb.get_worker("round_robin")
        assert [w1.url, w2.url, w3.url] == ["http://w1:8000", "http://w2:8000", "http://w3:8000"]

        # Failed release decrements connections without altering latency or processed count
        await lb.release_worker(w1, 0.0, succeeded=False)
        assert w1.active_connections == 0
        assert w1.total_processed == 0
        assert w1.avg_latency_ms == 100.0

        # Least-connections picks idle w1
        picked = await lb.get_worker("least_connections")
        assert picked.url == "http://w1:8000"
        await lb.release_worker(picked, 20.0, succeeded=True)
        assert picked.total_processed == 1
        assert picked.avg_latency_ms < 100.0  # EMA decreased from 100.0

        # Release remaining workers
        await lb.release_worker(w2, 100.0, succeeded=True)
        await lb.release_worker(w3, 100.0, succeeded=True)

        # Weighted picks fastest worker (w1 has lowest avg_latency_ms)
        weighted_pick = await lb.get_worker("weighted")
        assert weighted_pick.url == "http://w1:8000"
        await lb.release_worker(weighted_pick, 20.0, succeeded=True)

        # Marking unhealthy excludes worker; marking healthy restores it
        await lb.mark_unhealthy(w1)
        unhealthy = await lb.get_unhealthy_workers()
        assert [w.url for w in unhealthy] == ["http://w1:8000"]

        next_pick = await lb.get_worker("weighted")
        assert next_pick.url != "http://w1:8000"
        await lb.release_worker(next_pick, 50.0, succeeded=True)

        await lb.mark_healthy(w1)
        assert await lb.get_unhealthy_workers() == []

        # All workers unhealthy raises RuntimeError
        for w in lb.workers:
            await lb.mark_unhealthy(w)
        with pytest.raises(RuntimeError):
            await lb.get_worker("least_connections")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Worker Endpoint Tests
# ---------------------------------------------------------------------------

def test_worker_compute_chunk_and_pipeline():
    dummy_chunk = np.random.randint(0, 256, size=(32, 32), dtype=np.uint8)

    with TestClient(worker_app) as w_client:
        # Single filter
        resp1 = w_client.post(
            "/compute-chunk",
            content=dummy_chunk.tobytes(),
            headers={
                "X-Row-Count": "32",
                "X-Col-Count": "32",
                "X-Dtype": "uint8",
                "X-Filter": "sobel",
            },
        )
        assert resp1.status_code == 200
        assert resp1.headers["X-Dtype"] == "uint8"
        out_2d = np.frombuffer(resp1.content, dtype=np.uint8).reshape((32, 32))
        assert out_2d.shape == (32, 32)

        # Parallel stack 3D tensor
        resp2 = w_client.post(
            "/compute-pipeline-chunk",
            content=dummy_chunk.tobytes(),
            headers={
                "X-Row-Count": "32",
                "X-Col-Count": "32",
                "X-Dtype": "uint8",
                "X-Filters": "original,sobel,laplace",
                "X-Mode": "stack",
                "X-Raw-Float": "true",
            },
        )
        assert resp2.status_code == 200
        assert resp2.headers["X-Channel-Count"] == "3"
        assert resp2.headers["X-Dtype"] == "float32"
        tensor = np.frombuffer(resp2.content, dtype=np.float32).reshape((32, 32, 3))
        assert tensor.shape == (32, 32, 3)


def test_worker_mapreduce_cache_lifecycle():
    chunk = np.random.randint(0, 256, size=(32, 32), dtype=np.uint8)

    with TestClient(worker_app) as w_client:
        map_resp = w_client.post(
            "/map-chunk",
            content=chunk.tobytes(),
            headers={
                "X-Row-Count": "32",
                "X-Col-Count": "32",
                "X-Dtype": "uint8",
                "X-Filter": "canny",
                "X-Chunk-ID": "req1_0",
                "X-Top-Margin": "0",
                "X-Bottom-Margin": "0",
            },
        )
        assert map_resp.status_code == 200
        stats = map_resp.json()
        assert stats["count"] == 1024
        assert {"count", "mean", "m2", "min", "max"} <= stats.keys()
        fin_resp = w_client.post(
            "/finalize-chunk",
            json={
                "global_mean": 10.0,
                "global_std": 5.0,
                "global_min": 0.0,
                "global_max": stats["max"],
            },
            headers={
                "X-Chunk-ID": "req1_0",
                "X-Filter": "canny",
                "X-Normalize": "none",
                "X-Raw-Float": "false",
            },
        )
        assert fin_resp.status_code == 200
        assert fin_resp.headers["X-Dtype"] == "uint8"

        # Second finalize on the popped chunk ID must fail with 404
        dup_resp = w_client.post(
            "/finalize-chunk",
            json={"global_mean": 0.0, "global_std": 1.0, "global_min": 0.0, "global_max": 1.0},
            headers={"X-Chunk-ID": "req1_0", "X-Filter": "canny"},
        )
        assert dup_resp.status_code == 404


def test_worker_extract_features_chunk():
    # Core 32x128 + 3 top + 3 bottom = 38x128
    padded_strip = np.random.randint(0, 256, size=(38, 128), dtype=np.uint8)

    with TestClient(worker_app) as w_client:
        resp = w_client.post(
            "/extract-features-chunk",
            content=padded_strip.tobytes(),
            headers={
                "X-Row-Count": "38",
                "X-Col-Count": "128",
                "X-Dtype": "uint8",
                "X-Top-Margin": "3",
                "X-Bottom-Margin": "3",
                "X-Feature-Type": "combined",
            },
        )
        assert resp.status_code == 200
        assert resp.headers["X-Feature-Dim"] == "584"
        assert resp.headers["X-Dtype"] == "float32"
        vec = np.frombuffer(resp.content, dtype=np.float32)
        assert vec.shape == (584,)


# ---------------------------------------------------------------------------
# 3. Gateway Endpoint, Failover, MapReduce & Validation Tests
# ---------------------------------------------------------------------------

@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_process_image_success(mock_post):
    mock_post.return_value.status_code = 200
    mock_post.return_value.content = b"\x00" * 10000
    mock_post.return_value.headers = {
        "X-Computation-Time-ms": "50.0",
        "X-Row-Count": "100",
        "X-Col-Count": "100",
        "X-Dtype": "uint8",
    }
    mock_post.return_value.raise_for_status = MagicMock()

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            response = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"filter_type": "laplace", "chunks": 2, "lb_strategy": "round_robin"},
            )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"


@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_gateway_failover_and_4xx_handling(mock_post):
    # Case 1: Network error on first attempt marks worker unhealthy and retries on second
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.content = np.zeros((599, 900), dtype=np.uint8).tobytes()
    ok_resp.headers = {
        "X-Computation-Time-ms": "15.0",
        "X-Row-Count": "599",
        "X-Col-Count": "900",
        "X-Dtype": "uint8",
    }
    ok_resp.raise_for_status = MagicMock()

    mock_post.side_effect = [httpx.ConnectError("Worker down"), ok_resp]

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"filter_type": "original", "chunks": 1, "lb_strategy": "round_robin"},
            )
        assert resp.status_code == 200
        assert mock_post.call_count == 2
        unhealthy = asyncio.run(gateway._load_balancer.get_unhealthy_workers())
        assert len(unhealthy) == 1

    # Case 2: 400 error from worker propagates immediately without penalizing worker
    bad_worker_resp = MagicMock()
    bad_worker_resp.status_code = 400
    bad_worker_resp.json.return_value = {"detail": "Bad worker input"}
    bad_worker_resp.text = "Bad worker input"
    http_400 = httpx.HTTPStatusError("400", request=MagicMock(), response=bad_worker_resp)

    mock_post.reset_mock()
    mock_post.side_effect = [http_400]

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"filter_type": "original", "chunks": 1, "lb_strategy": "round_robin"},
            )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Bad worker input"
        assert mock_post.call_count == 1
        assert asyncio.run(gateway._load_balancer.get_unhealthy_workers()) == []


@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_gateway_two_phase_mapreduce_sticky_routing(mock_post):
    phase1_worker_by_chunk: dict[str, str] = {}

    async def fake_post(url: str, *args, **kwargs):
        headers = kwargs["headers"]
        chunk_id = headers["X-Chunk-ID"]
        worker_base = url.rsplit("/", 1)[0]

        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()

        if url.endswith("/map-chunk"):
            phase1_worker_by_chunk[chunk_id] = worker_base
            rows = int(headers["X-Row-Count"])
            cols = int(headers["X-Col-Count"])
            resp.headers = {"X-Computation-Time-ms": "10.0"}
            resp.json.return_value = {
                "count": rows * cols,
                "mean": 50.0,
                "m2": float(rows * cols * 100),
                "min": 0.0,
                "max": 255.0,
            }
            return resp

        if url.endswith("/canny-hysteresis-chunk"):
            # Must sticky-route Canny hysteresis to the exact worker cached in Phase 1
            assert phase1_worker_by_chunk[chunk_id] == worker_base
            assert kwargs["json"]["global_max"] == 255.0
            resp.headers = {"X-Computation-Time-ms": "5.0"}
            resp.json.return_value = resp.json.return_value = {
                "count": 1000,
                "mean": 25.5,
                "m2": 5852250.0,
                "min": 0.0,
                "max": 255.0,
            }
            return resp

        if url.endswith("/finalize-chunk"):
            # Must sticky-route Phase 3 to the exact worker cached in Phase 1
            assert phase1_worker_by_chunk[chunk_id] == worker_base
            assert headers.get("X-Skip-Canny") == "true"
            out = np.zeros((305, 900), dtype=np.float32)
            resp.content = out.tobytes()
            resp.headers = {
                "X-Computation-Time-ms": "8.0",
                "X-Row-Count": "305",
                "X-Col-Count": "900",
                "X-Dtype": "float32",
            }
            return resp

        raise AssertionError(f"Unexpected endpoint: {url}")

    mock_post.side_effect = fake_post

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={
                    "filter_type": "canny",
                    "chunks": 2,
                    "normalize": "z_score",
                    "output_format": "npz",
                    "lb_strategy": "round_robin",
                },
            )

    assert resp.status_code == 200
    assert len(phase1_worker_by_chunk) == 2
    assert mock_post.call_count == 6  # 2 chunks x 3 phases (map -> hysteresis -> finalize)
    with np.load(io.BytesIO(resp.content), allow_pickle=False) as archive:
        assert "tensor" in archive
        assert np.isclose(archive["global_mean"], 25.5)
        assert np.isclose(archive["global_std"], 76.5)

@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_gateway_sobel_normalize_stays_two_phase(mock_post):
    phase1_worker_by_chunk: dict[str, str] = {}

    async def fake_post(url: str, *args, **kwargs):
        headers = kwargs["headers"]
        chunk_id = headers["X-Chunk-ID"]
        worker_base = url.rsplit("/", 1)[0]

        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()

        if url.endswith("/map-chunk"):
            phase1_worker_by_chunk[chunk_id] = worker_base
            rows = int(headers["X-Row-Count"])
            cols = int(headers["X-Col-Count"])
            resp.headers = {"X-Computation-Time-ms": "10.0"}
            resp.json.return_value = {"count": rows * cols, "mean": 50.0, "m2": float(rows * cols * 100), "min": 0.0, "max": 255.0}
            return resp

        if url.endswith("/finalize-chunk"):
            assert phase1_worker_by_chunk[chunk_id] == worker_base
            assert headers.get("X-Skip-Canny") == "false"
            out = np.zeros((301, 900), dtype=np.float32)  # sobel radius = 1
            resp.content = out.tobytes()
            resp.headers = {
                "X-Computation-Time-ms": "8.0",
                "X-Row-Count": "301",
                "X-Col-Count": "900",
                "X-Dtype": "float32",
            }
            return resp

        raise AssertionError(f"Unexpected endpoint: {url}")

    mock_post.side_effect = fake_post

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={
                    "filter_type": "sobel",
                    "chunks": 2,
                    "normalize": "z_score",
                    "output_format": "npz",
                    "lb_strategy": "round_robin",
                },
            )

    assert resp.status_code == 200
    assert mock_post.call_count == 4  # 2 chunks x 2 phases

@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_gateway_pipeline_npz_and_validation(mock_post):
    fake_tensor_chunk = np.zeros((20, 20, 2), dtype=np.float32)

    mock_post.return_value.status_code = 200
    mock_post.return_value.content = fake_tensor_chunk.tobytes()
    mock_post.return_value.headers = {
        "X-Computation-Time-ms": "25.0",
        "X-Row-Count": "20",
        "X-Col-Count": "20",
        "X-Channel-Count": "2",
        "X-Dtype": "float32",
    }
    mock_post.return_value.raise_for_status = MagicMock()

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            response = live_client.post(
                "/pipeline",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={
                    "filters": "original,laplace",
                    "mode": "stack",
                    "chunks": 2,
                    "output_format": "npz",
                    "lb_strategy": "round_robin",
                },
            )
        assert response.status_code == 200
        with np.load(io.BytesIO(response.content)) as archive:
            assert archive["tensor"].dtype == np.float32
            assert archive["tensor"].shape[2] == 2
            assert archive["channel_names"].tolist() == ["original", "laplace"]

        # Validation failures -> HTTP 400
        for bad_data in [
            {"filters": "gaussian,not_a_filter", "mode": "sequential", "output_format": "npz"},
            {"filters": "original,sobel", "mode": "stack", "output_format": "jpeg"},
            {"filters": "gaussian,canny", "mode": "sequential", "output_format": "npz"},
        ]:
            with open(TEST_IMG, "rb") as f:
                err_resp = live_client.post(
                    "/pipeline",
                    files={"file": ("test.jpg", f, "image/jpeg")},
                    data=bad_data,
                )
            assert err_resp.status_code == 400


@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_gateway_extract_features_and_validation(mock_post):
    fake_vec = np.ones((16,), dtype=np.float32)
    mock_post.return_value.status_code = 200
    mock_post.return_value.content = fake_vec.tobytes()
    mock_post.return_value.headers = {
        "X-Computation-Time-ms": "12.0",
        "X-Feature-Dim": "16",
        "X-Dtype": "float32",
    }
    mock_post.return_value.raise_for_status = MagicMock()

    with TestClient(app) as live_client:
        # JSON response
        with open(TEST_IMG, "rb") as f:
            json_resp = live_client.post(
                "/extract-features",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"resize_dim": 128, "feature_type": "hog", "chunks": 2, "response_format": "json"},
            )
        assert json_resp.status_code == 200
        body = json_resp.json()
        assert body["feature_dim"] == 32
        assert body["chunks_used"] == 2

        # NPY response
        with open(TEST_IMG, "rb") as f:
            npy_resp = live_client.post(
                "/extract-features",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"resize_dim": 128, "feature_type": "hog", "chunks": 2, "response_format": "npy"},
            )
        assert npy_resp.status_code == 200
        loaded_vec = np.load(io.BytesIO(npy_resp.content))
        assert loaded_vec.shape == (32,)
        assert loaded_vec.dtype == np.float32

        # Validation failures -> HTTP 400
        for bad_data in [
            {"resize_dim": 100, "feature_type": "hog", "response_format": "json"},
            {"resize_dim": 128, "feature_type": "invalid", "response_format": "json"},
            {"resize_dim": 128, "feature_type": "hog", "response_format": "jpeg"},
        ]:
            with open(TEST_IMG, "rb") as f:
                err_resp = live_client.post(
                    "/extract-features",
                    files={"file": ("test.jpg", f, "image/jpeg")},
                    data=bad_data,
                )
            assert err_resp.status_code == 400


def test_gateway_upload_size_limit_413():
    oversized_bytes = b"\xff\xd8\xff" + (b"\x00" * MAX_FILE_SIZE)

    with TestClient(app) as live_client:
        endpoints_and_data = [
            ("/process", {"filter_type": "sobel"}),
            ("/pipeline", {"filters": "sobel", "mode": "sequential", "output_format": "npz"}),
            ("/extract-features", {"resize_dim": 128, "feature_type": "hog"}),
        ]
        for path, form_data in endpoints_and_data:
            resp = live_client.post(
                path,
                files={"file": ("huge.jpg", io.BytesIO(oversized_bytes), "image/jpeg")},
                data=form_data,
            )
            assert resp.status_code == 413

# ---------------------------------------------------------------------------
# 4. Regression Tests (Critical & High-Priority Bug Fixes)
# ---------------------------------------------------------------------------

def test_load_balancer_exclude_skips_overloaded_workers():
    async def _run():
        lb = LoadBalancer(["http://w1:8000", "http://w2:8000"])

        # Exclude w1: least_connections must route to w2 even though w1 is healthy & idle
        w1 = lb.workers[0]
        picked = await lb.get_worker("least_connections", exclude={w1})
        assert picked.url == "http://w2:8000"
        await lb.release_worker(picked, 10.0, succeeded=True)

        # If all healthy workers are excluded, fall back to healthy pool instead of failing
        fallback = await lb.get_worker("least_connections", exclude=set(lb.workers))
        assert fallback in lb.workers
        await lb.release_worker(fallback, 10.0, succeeded=True)

    asyncio.run(_run())


def test_worker_payload_and_dimension_limits_413(monkeypatch):
    with TestClient(worker_app) as w_client:
        # 1. Dimensions exceeding MAX_CHUNK_DIM -> 413
        resp_dim = w_client.post(
            "/compute-chunk",
            content=b"",
            headers={
                "X-Row-Count": str(worker_module.MAX_CHUNK_DIM + 1),
                "X-Col-Count": "10",
                "X-Dtype": "uint8",
                "X-Filter": "sobel",
            },
        )
        assert resp_dim.status_code == 413

        # 2. Expected matrix byte size exceeding MAX_CHUNK_BYTES -> 413
        monkeypatch.setattr(worker_module, "MAX_CHUNK_BYTES", 64)
        resp_expected = w_client.post(
            "/compute-chunk",
            content=b"\x00" * 100,
            headers={
                "X-Row-Count": "10",
                "X-Col-Count": "10",
                "X-Dtype": "uint8",
                "X-Filter": "sobel",
            },
        )
        assert resp_expected.status_code == 413

        # 3. Declared shape fits cap, but actual Content-Length exceeds cap -> 413
        resp_cl = w_client.post(
            "/compute-chunk",
            content=b"\x00" * 100,
            headers={
                "X-Row-Count": "4",
                "X-Col-Count": "4",
                "X-Dtype": "uint8",
                "X-Filter": "sobel",
            },
        )
        assert resp_cl.status_code == 413

        # 4. Chunked/streamed body without Content-Length exceeding cap -> 413
        def _oversized_stream():
            yield b"\x00" * 40
            yield b"\x00" * 40

        resp_stream = w_client.post(
            "/compute-chunk",
            content=_oversized_stream(),
            headers={
                "X-Row-Count": "4",
                "X-Col-Count": "4",
                "X-Dtype": "uint8",
                "X-Filter": "sobel",
            },
        )
        assert resp_stream.status_code == 413


@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_gateway_503_backpressure_reroutes_without_blacklisting(mock_post):
    called_urls: list[str] = []
    shapes_by_chunk: dict[str, tuple[int, int]] = {}

    async def fake_post(url: str, *args, **kwargs):
        called_urls.append(url)
        headers = kwargs["headers"]
        chunk_id = headers["X-Chunk-ID"]

        # First worker returns 503 cache full; second worker succeeds
        if url == "http://worker1:8000/map-chunk":
            busy_resp = MagicMock()
            busy_resp.status_code = 503
            busy_resp.json.return_value = {"detail": "Worker cache full. Retry later."}
            busy_resp.text = "Worker cache full. Retry later."
            raise httpx.HTTPStatusError("503", request=MagicMock(), response=busy_resp)

        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()

        if url.endswith("/map-chunk"):
            rows = int(headers["X-Row-Count"])
            cols = int(headers["X-Col-Count"])
            shapes_by_chunk[chunk_id] = (rows, cols)
            resp.headers = {"X-Computation-Time-ms": "10.0"}
            resp.json.return_value = {"count": rows * cols, "mean": 10.0, "m2": float(rows * cols * 25), "min": 0.0, "max": 255.0}
            return resp

        if url.endswith("/finalize-chunk"):
            rows, cols = shapes_by_chunk[chunk_id]
            out = np.zeros((rows, cols), dtype=np.float32)
            resp.content = out.tobytes()
            resp.headers = {
                "X-Computation-Time-ms": "6.0",
                "X-Row-Count": str(rows),
                "X-Col-Count": str(cols),
                "X-Dtype": "float32",
            }
            return resp

        raise AssertionError(f"Unexpected endpoint: {url}")

    mock_post.side_effect = fake_post

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={
                    "filter_type": "sobel",
                    "chunks": 1,
                    "normalize": "z_score",
                    "output_format": "npz",
                    "lb_strategy": "least_connections",
                },
            )
        assert resp.status_code == 200
        assert called_urls == [
            "http://worker1:8000/map-chunk",
            "http://worker2:8000/map-chunk",
            "http://worker2:8000/finalize-chunk",
        ]
        # Worker 1 must remain healthy despite returning 503
        assert asyncio.run(gateway._load_balancer.get_unhealthy_workers()) == []

    # Case 2: Every worker overloaded -> Gateway returns 503 (not 502) and blacklists nobody
    busy_resp = MagicMock()
    busy_resp.status_code = 503
    busy_resp.json.return_value = {"detail": "Worker cache full. Retry later."}
    busy_resp.text = "Worker cache full. Retry later."
    mock_post.reset_mock()
    mock_post.side_effect = httpx.HTTPStatusError("503", request=MagicMock(), response=busy_resp)

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp_all_busy = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={
                    "filter_type": "sobel",
                    "chunks": 1,
                    "normalize": "z_score",
                    "output_format": "npz",
                    "lb_strategy": "least_connections",
                },
            )
        assert resp_all_busy.status_code == 503
        assert asyncio.run(gateway._load_balancer.get_unhealthy_workers()) == []


@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_gateway_canny_unnormalized_npz_exposes_nms_global_max_only(mock_post):
    shapes_by_chunk: dict[str, tuple[int, int]] = {}

    async def fake_post(url: str, *args, **kwargs):
        headers = kwargs["headers"]
        chunk_id = headers["X-Chunk-ID"]

        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()

        if url.endswith("/map-chunk"):
            rows = int(headers["X-Row-Count"])
            cols = int(headers["X-Col-Count"])
            shapes_by_chunk[chunk_id] = (rows, cols)
            resp.headers = {"X-Computation-Time-ms": "10.0"}
            resp.json.return_value = {"count": rows * cols, "mean": 40.0, "m2": float(rows * cols * 400), "min": 0.0, "max": 312.5}
            return resp

        if url.endswith("/finalize-chunk"):
            assert headers.get("X-Skip-Canny") == "false"
            rows, cols = shapes_by_chunk[chunk_id]
            out = np.zeros((rows, cols), dtype=np.float32)
            resp.content = out.tobytes()
            resp.headers = {
                "X-Computation-Time-ms": "7.0",
                "X-Row-Count": str(rows),
                "X-Col-Count": str(cols),
                "X-Dtype": "float32",
            }
            return resp

        raise AssertionError(f"Unexpected endpoint: {url}")

    mock_post.side_effect = fake_post

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={
                    "filter_type": "canny",
                    "chunks": 2,
                    "normalize": "none",
                    "output_format": "npz",
                    "lb_strategy": "round_robin",
                },
            )

    assert resp.status_code == 200
    assert mock_post.call_count == 4  # 2 chunks x 2 phases (no hysteresis barrier)
    with np.load(io.BytesIO(resp.content), allow_pickle=False) as archive:
        assert "tensor" in archive
        assert np.isclose(archive["nms_global_max"], 312.5)
        for misleading_key in ("global_mean", "global_std", "global_min", "global_max"):
            assert misleading_key not in archive


@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_gateway_canny_hysteresis_tracks_load_balancer_metrics(mock_post):
    """
    Guards against duplicate dispatch_canny_hysteresis bypassing _dispatch_sticky:
    all 3 phases (map -> hysteresis -> finalize) must record worker stats and release connections.
    """
    shapes_by_chunk: dict[str, tuple[int, int]] = {}

    async def fake_post(url: str, *args, **kwargs):
        headers = kwargs["headers"]
        chunk_id = headers["X-Chunk-ID"]

        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()

        if url.endswith("/map-chunk"):
            rows = int(headers["X-Row-Count"])
            cols = int(headers["X-Col-Count"])
            shapes_by_chunk[chunk_id] = (rows, cols)
            resp.headers = {"X-Computation-Time-ms": "12.0"}
            resp.json.return_value = {"count": rows * cols, "mean": 50.0, "m2": float(rows * cols * 100), "min": 0.0, "max": 255.0}
            return resp

        if url.endswith("/canny-hysteresis-chunk"):
            resp.headers = {"X-Computation-Time-ms": "6.0"}
            resp.json.return_value = {"count": 1000, "mean": 25.5, "m2": 5852250.0, "min": 0.0, "max": 255.0}
            return resp

        if url.endswith("/finalize-chunk"):
            rows, cols = shapes_by_chunk[chunk_id]
            out = np.zeros((rows, cols), dtype=np.float32)
            resp.content = out.tobytes()
            resp.headers = {
                "X-Computation-Time-ms": "8.0",
                "X-Row-Count": str(rows),
                "X-Col-Count": str(cols),
                "X-Dtype": "float32",
            }
            return resp

        raise AssertionError(f"Unexpected endpoint: {url}")

    mock_post.side_effect = fake_post

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={
                    "filter_type": "canny",
                    "chunks": 2,
                    "normalize": "z_score",
                    "output_format": "npz",
                    "lb_strategy": "round_robin",
                },
            )
        assert resp.status_code == 200
        total_processed = sum(w.total_processed for w in gateway._load_balancer.workers)
        total_active = sum(w.active_connections for w in gateway._load_balancer.workers)
        assert total_processed == 6  # 2 chunks x 3 phases (would be 4 if hysteresis bypassed LB)
        assert total_active == 0

# ---------------------------------------------------------------------------
# 5. Regression Tests (Medium-Priority Fixes)
# ---------------------------------------------------------------------------

def test_weighted_lb_probes_all_workers_and_normalizes_by_work_units():
    async def _run():
        lb = LoadBalancer(["http://w1:8000", "http://w2:8000", "http://w3:8000"])

        # Sequential low-concurrency traffic must probe every idle unprobed worker
        # instead of starving w2/w3 after w1 records a fast latency.
        seen_urls = []
        for latency in (5.0, 20.0, 40.0):
            w = await lb.get_worker("weighted")
            seen_urls.append(w.url)
            await lb.release_worker(w, latency, succeeded=True, work_units=1.0)

        assert seen_urls == ["http://w1:8000", "http://w2:8000", "http://w3:8000"]

        # Once all workers have been probed, weighted prefers fastest (w1)
        picked = await lb.get_worker("weighted")
        assert picked.url == "http://w1:8000"
        await lb.release_worker(picked, 5.0, succeeded=True, work_units=1.0)

        # Workload normalization: 400ms for 4 MP == 100 ms/MP,
        # which beats 50ms for 0.1 MP == 500 ms/MP.
        lb2 = LoadBalancer(["http://fast_big:8000", "http://slow_small:8000"])
        w_big = await lb2.get_worker("weighted")
        await lb2.release_worker(w_big, 400.0, succeeded=True, work_units=4.0)
        w_small = await lb2.get_worker("weighted")
        await lb2.release_worker(w_small, 50.0, succeeded=True, work_units=0.1)

        assert np.isclose(w_big.avg_latency_ms, 100.0)
        assert np.isclose(w_small.avg_latency_ms, 500.0)
        best = await lb2.get_worker("weighted")
        assert best.url == "http://fast_big:8000"
        await lb2.release_worker(best, 100.0, succeeded=True, work_units=1.0)

    asyncio.run(_run())


def test_gateway_health_endpoint_reflects_cluster_state():
    with TestClient(app) as live_client:
        resp = live_client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["healthy_workers"] == body["total_workers"] == len(gateway.WORKER_URLS)

        # Mark one worker unhealthy -> degraded
        asyncio.run(gateway._load_balancer.mark_unhealthy(gateway._load_balancer.workers[0]))
        resp_deg = live_client.get("/health")
        assert resp_deg.status_code == 200
        assert resp_deg.json()["status"] == "degraded"
        assert resp_deg.json()["healthy_workers"] == len(gateway.WORKER_URLS) - 1

        # Mark all workers unhealthy -> unhealthy
        for w in gateway._load_balancer.workers:
            asyncio.run(gateway._load_balancer.mark_unhealthy(w))
        resp_down = live_client.get("/health")
        assert resp_down.status_code == 200
        assert resp_down.json()["status"] == "unhealthy"
        assert resp_down.json()["healthy_workers"] == 0


def test_gateway_extract_features_rejects_excessive_chunks():
    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            # resize_dim=32 allows at most 32 // 16 = 2 chunks
            resp = live_client.post(
                "/extract-features",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"resize_dim": 32, "feature_type": "combined", "chunks": 4, "response_format": "npy"},
            )
        assert resp.status_code == 400

# ---------------------------------------------------------------------------
# 6. Regression Tests (Tier 1 Audit Fixes) & Real ASGI Integration Test
# ---------------------------------------------------------------------------

def test_worker_cache_byte_limit_and_eviction(monkeypatch):
    chunk = np.zeros((32, 32), dtype=np.uint8)  # cached float32 = 32*32*4 = 4096 bytes
    monkeypatch.setattr(worker_module, "MAX_CACHE_BYTES", 5000)

    with TestClient(worker_app) as w_client:
        hdrs_1 = {
            "X-Row-Count": "32", "X-Col-Count": "32", "X-Dtype": "uint8",
            "X-Filter": "sobel", "X-Chunk-ID": "c1", "X-Top-Margin": "0", "X-Bottom-Margin": "0",
        }
        assert w_client.post("/map-chunk", content=chunk.tobytes(), headers=hdrs_1).status_code == 200

        # Second 4096-byte chunk would reach 8192 > 5000 -> must reject with 503
        hdrs_2 = {**hdrs_1, "X-Chunk-ID": "c2"}
        assert w_client.post("/map-chunk", content=chunk.tobytes(), headers=hdrs_2).status_code == 503

        # Evicting c1 frees memory so c2 immediately succeeds
        evict = w_client.post("/evict-chunk", headers={"X-Chunk-ID": "c1"})
        assert evict.status_code == 200 and evict.json()["evicted"] is True
        assert w_client.post("/map-chunk", content=chunk.tobytes(), headers=hdrs_2).status_code == 200


def test_pipeline_filter_count_and_tensor_size_limits(monkeypatch):
    monkeypatch.setattr(gateway, "MAX_PIPELINE_FILTERS", 3)
    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/pipeline",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"filters": "sobel,laplace,gaussian,sharpen", "mode": "stack", "output_format": "npz"},
            )
        assert resp.status_code == 400

    monkeypatch.setattr(worker_module, "MAX_PIPELINE_FILTERS", 2)
    with TestClient(worker_app) as w_client:
        resp_w = w_client.post(
            "/compute-pipeline-chunk",
            content=np.zeros((16, 16), dtype=np.uint8).tobytes(),
            headers={
                "X-Row-Count": "16", "X-Col-Count": "16", "X-Dtype": "uint8",
                "X-Filters": "sobel,laplace,gaussian", "X-Mode": "stack", "X-Raw-Float": "true",
            },
        )
        assert resp_w.status_code == 400


@patch("httpx.AsyncClient.post", new_callable=AsyncMock)
def test_sticky_404_returns_503_without_leaking_worker_url_and_evicts_on_abort(mock_post):
    evicted_ids: list[str] = []

    async def fake_post(url: str, *args, **kwargs):
        headers = kwargs["headers"]
        if url.endswith("/map-chunk"):
            rows, cols = int(headers["X-Row-Count"]), int(headers["X-Col-Count"])
            resp = MagicMock(status_code=200)
            resp.raise_for_status = MagicMock()
            resp.headers = {"X-Computation-Time-ms": "5.0"}
            resp.json.return_value = {
                "count": rows * cols, "mean": 10.0, "m2": 100.0, "min": 0.0, "max": 20.0,
            }
            return resp

        if url.endswith("/finalize-chunk"):
            miss = MagicMock(status_code=404, text="Cached chunk not found")
            miss.json.return_value = {"detail": "Cached chunk not found"}
            raise httpx.HTTPStatusError("404", request=MagicMock(), response=miss)

        if url.endswith("/evict-chunk"):
            evicted_ids.append(headers["X-Chunk-ID"])
            resp = MagicMock(status_code=200)
            resp.raise_for_status = MagicMock()
            return resp

        raise AssertionError(f"Unexpected URL: {url}")

    mock_post.side_effect = fake_post

    with TestClient(app) as live_client:
        with open(TEST_IMG, "rb") as f:
            resp = live_client.post(
                "/process",
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"filter_type": "sobel", "chunks": 2, "normalize": "z_score", "output_format": "npz"},
            )
        assert resp.status_code == 503
        assert "worker" not in resp.json()["detail"].lower() or "http://" not in resp.json()["detail"]
        assert len(evicted_ids) == 2
        assert asyncio.run(gateway._load_balancer.get_unhealthy_workers()) == []


def test_real_gateway_to_worker_asgi_integration():
    """
    End-to-end integration test with ZERO HTTP mocking: routes Gateway's httpx client
    directly into the real worker ASGI app to catch any wire-protocol or schema drift.
    """
    with TestClient(worker_app):
        with TestClient(app) as live_client:
            original_client = gateway._http_client
            asgi_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=worker_app))
            gateway._http_client = asgi_client
            try:
                with open(TEST_IMG, "rb") as f:
                    resp = live_client.post(
                        "/process",
                        files={"file": ("test.jpg", f, "image/jpeg")},
                        data={
                            "filter_type": "canny",
                            "chunks": 2,
                            "normalize": "z_score",
                            "output_format": "npz",
                            "lb_strategy": "round_robin",
                        },
                    )
                assert resp.status_code == 200
                with np.load(io.BytesIO(resp.content), allow_pickle=False) as archive:
                    tensor = archive["tensor"]
                    assert tensor.shape == (599, 900)
                    assert tensor.dtype == np.float32
                    assert np.isclose(tensor.mean(), 0.0, atol=1e-4)
                    assert np.isclose(tensor.std(), 1.0, atol=1e-4)
            finally:
                asyncio.run(asgi_client.aclose())
                gateway._http_client = original_client