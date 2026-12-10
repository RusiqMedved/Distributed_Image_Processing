import io
import os
import pytest
import requests
import numpy as np
from unittest.mock import patch, Mock
from client.client import (
    send_image,
    request_pipeline,
    request_features,
    extract_dataset_features,
    request_process
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_IMG = os.path.join(BASE_DIR, "res", "test.jpg")


def _mock_response(content: bytes = b"ok", status_code: int = 200, json_data: dict | None = None) -> Mock:
    resp = Mock()
    resp.status_code = status_code
    resp.content = content
    resp.text = content.decode("utf-8", errors="ignore")
    if json_data is not None:
        resp.json.return_value = json_data
    if status_code >= 400:
        err = requests.exceptions.HTTPError(f"{status_code} Error", response=resp)
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status = Mock()
    return resp


@patch("client.client.requests.Session.post")
def test_send_image_success(mock_post, tmp_path):
    mock_post.return_value = _mock_response(b"fake_image_bytes", 200)
    output_path = tmp_path / "mock_out.jpg"

    send_image(TEST_IMG, "gaussian", str(output_path))

    mock_post.assert_called_once()
    assert output_path.exists()
    assert output_path.read_bytes() == b"fake_image_bytes"


def test_send_image_file_not_found(capsys):
    send_image("nonexistent_image.jpg", "sobel", "out.jpg")
    captured = capsys.readouterr()
    assert "Error: Input file 'nonexistent_image.jpg' not found." in captured.out


@patch("client.client.requests.Session.post")
@patch("client.client.time.sleep")
def test_send_image_retry_success(mock_sleep, mock_post, tmp_path):
    mock_post.side_effect = [
        requests.exceptions.ConnectionError("Server offline"),
        _mock_response(b"fake_image_bytes", 200),
    ]
    output_path = tmp_path / "mock_out.jpg"

    send_image(TEST_IMG, "gaussian", str(output_path), chunks=4, max_retries=3, timeout=5)

    assert mock_post.call_count == 2
    mock_sleep.assert_called_once()
    assert output_path.exists()


@patch("client.client.requests.Session.post")
@patch("client.client.time.sleep")
def test_request_pipeline_aborts_immediately_on_4xx(mock_sleep, mock_post):
    mock_post.return_value = _mock_response(b'{"detail":"Invalid filter"}', status_code=400)

    with pytest.raises(requests.exceptions.HTTPError):
        request_pipeline(TEST_IMG, filters=["bad_filter"], max_retries=3)

    assert mock_post.call_count == 1
    mock_sleep.assert_not_called()


@patch("client.client.requests.Session.post")
def test_request_pipeline_npz_and_image_formats(mock_post, tmp_path):
    # 1. NPZ tensor response
    expected_tensor = np.ones((16, 16, 2), dtype=np.float32)
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        tensor=expected_tensor,
        channel_names=np.array(["original", "sobel"]),
    )
    mock_post.return_value = _mock_response(npz_buf.getvalue(), 200)

    npz_out = tmp_path / "pipe.npz"
    tensor, channels = request_pipeline(
        TEST_IMG,
        filters=["original", "sobel"],
        mode="stack",
        output_format="npz",
        output_path=str(npz_out),
    )

    assert np.allclose(tensor, expected_tensor)
    assert channels == ["original", "sobel"]
    assert npz_out.exists()

    # 2. PNG raw bytes + MIME type detection
    png_in = tmp_path / "sample.png"
    png_in.write_bytes(b"fake_png")
    mock_post.return_value = _mock_response(b"processed_png_bytes", 200)

    raw = request_pipeline(str(png_in), filters=["gaussian"], mode="sequential", output_format="png")
    assert raw == b"processed_png_bytes"
    sent_files = mock_post.call_args.kwargs["files"]
    assert sent_files["file"][2] == "image/png"


@patch("client.client.requests.Session.post")
def test_request_features_npy_and_json(mock_post):
    expected_vec = np.arange(16, dtype=np.float32)
    npy_buf = io.BytesIO()
    np.save(npy_buf, expected_vec)
    mock_post.return_value = _mock_response(npy_buf.getvalue(), 200)

    vec = request_features(TEST_IMG, response_format="npy")
    assert isinstance(vec, np.ndarray)
    assert vec.dtype == np.float32
    assert np.allclose(vec, expected_vec)

    payload = {"feature_dim": 16, "features": expected_vec.tolist()}
    mock_post.return_value = _mock_response(b"{}", 200, json_data=payload)
    json_res = request_features(TEST_IMG, response_format="json")
    assert json_res["feature_dim"] == 16


@patch("client.client.requests.Session.post")
def test_extract_dataset_features(mock_post, tmp_path):
    dataset_dir = tmp_path / "images"
    dataset_dir.mkdir()
    (dataset_dir / "b_img.png").write_bytes(b"img_b")
    (dataset_dir / "a_img.jpg").write_bytes(b"img_a")
    (dataset_dir / "notes.txt").write_text("ignore me")

    responses = []
    for idx in range(2):
        vec = np.full((8,), float(idx + 1), dtype=np.float32)
        buf = io.BytesIO()
        np.save(buf, vec)
        responses.append(_mock_response(buf.getvalue(), 200))
    mock_post.side_effect = responses

    out_npz = tmp_path / "dataset_features.npz"
    X, filenames = extract_dataset_features(str(dataset_dir), output_path=str(out_npz))

    assert filenames == ["a_img.jpg", "b_img.png"]
    assert X.shape == (2, 8)
    assert X.dtype == np.float32
    assert np.allclose(X[0], 1.0)
    assert np.allclose(X[1], 2.0)
    assert out_npz.exists()

    with np.load(out_npz) as archive:
        assert archive["X"].shape == (2, 8)
        assert archive["filenames"].tolist() == ["a_img.jpg", "b_img.png"]

@patch("client.client.requests.Session.post")
def test_request_process_npz_metadata_and_raw_bytes(mock_post, tmp_path):
    # 1. NPZ response with unnormalized Canny metadata
    expected_tensor = np.zeros((16, 16), dtype=np.float32)
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        tensor=expected_tensor,
        filter_type=np.array("canny"),
        normalize=np.array("none"),
        nms_global_max=np.array(312.5, dtype=np.float64),
    )
    mock_post.return_value = _mock_response(npz_buf.getvalue(), 200)

    out_npz = tmp_path / "canny.npz"
    tensor, metadata = request_process(
        TEST_IMG,
        filter_type="canny",
        normalize="none",
        output_format="npz",
        output_path=str(out_npz),
    )

    assert np.allclose(tensor, expected_tensor)
    assert metadata["filter_type"] == "canny"
    assert metadata["normalize"] == "none"
    assert np.isclose(metadata["nms_global_max"], 312.5)
    assert out_npz.exists()

    # 2. JPEG raw bytes response
    mock_post.return_value = _mock_response(b"jpeg_bytes", 200)
    raw = request_process(TEST_IMG, filter_type="sobel", output_format="jpeg")
    assert raw == b"jpeg_bytes"

@patch("client.client.requests.Session.post")
def test_send_image_fails_fast_when_output_dir_missing(mock_post, tmp_path):
    bad_out = tmp_path / "does_not_exist" / "out.jpg"
    ok = send_image(TEST_IMG, "sobel", str(bad_out))
    assert ok is False
    mock_post.assert_not_called()

    with pytest.raises(FileNotFoundError):
        send_image(TEST_IMG, "sobel", str(bad_out), raise_on_error=True)
    mock_post.assert_not_called()
