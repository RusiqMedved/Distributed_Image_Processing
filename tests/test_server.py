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
        assert {"count", "sum", "sum_sq", "min", "max"} <= stats.keys()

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
                "sum": float(rows * cols * 50),
                "sum_sq": float(rows * cols * 2600),
                "min": 0.0,
                "max": 255.0,
            }
            return resp

        if url.endswith("/finalize-chunk"):
            # Must route Phase 2 to the exact worker cached in Phase 1
            assert phase1_worker_by_chunk[chunk_id] == worker_base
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
    with np.load(io.BytesIO(resp.content)) as archive:
        assert "tensor" in archive
        assert "global_mean" in archive
        assert "global_std" in archive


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