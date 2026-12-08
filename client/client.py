import io
import os
import time
import requests
import numpy as np

MIME_MAP = {
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def _detect_mime_type(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower()
    return MIME_MAP.get(ext, "image/jpeg")


def _post_with_retry(
    url: str,
    image_path: str,
    data: dict,
    timeout: int = 30,
    max_retries: int = 3,
    session: requests.Session | None = None,
) -> requests.Response:
    """
    Posts an image file with exponential backoff retries.
    Aborts immediately on 4xx client errors; retries timeouts, network errors, and 5xx.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input file '{image_path}' not found.")

    content_type = _detect_mime_type(image_path)
    filename = os.path.basename(image_path)
    owns_session = session is None
    active_session = session or requests.Session()

    try:
        for attempt in range(1, max_retries + 1):
            try:
                with open(image_path, "rb") as img_file:
                    files = {"file": (filename, img_file, content_type)}
                    response = active_session.post(url, files=files, data=data, timeout=timeout)
                    response.raise_for_status()
                return response

            except requests.exceptions.HTTPError as e:
                err_response = e.response
                print(f"Attempt {attempt}/{max_retries} failed for '{filename}': HTTP error: {e}")
                if err_response is not None:
                    print(f"Server message: {err_response.text}")
                    if 400 <= err_response.status_code < 500:
                        print("Client error detected. Aborting retries.")
                        raise
                if attempt == max_retries:
                    raise
            except requests.exceptions.Timeout:
                print(f"Attempt {attempt}/{max_retries} failed for '{filename}': timed out after {timeout}s.")
                if attempt == max_retries:
                    raise
            except requests.exceptions.ConnectionError:
                print(f"Attempt {attempt}/{max_retries} failed for '{filename}': could not connect to server.")
                if attempt == max_retries:
                    raise
            except requests.exceptions.RequestException as e:
                print(f"Attempt {attempt}/{max_retries} failed for '{filename}': network error: {e}")
                if attempt == max_retries:
                    raise

            wait_time = 2 ** attempt
            print(f"Retrying in {wait_time} seconds...\n")
            time.sleep(wait_time)

        raise RuntimeError(f"Exhausted {max_retries} attempts for '{filename}'.")
    finally:
        if owns_session:
            active_session.close()


def send_image(
    input_path: str,
    filter_type: str,
    output_path: str,
    chunks: int = 4,
    max_retries: int = 3,
    timeout: int = 15,
    url: str = "http://127.0.0.1:8000/process",
    session: requests.Session | None = None,
):
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        return

    print(f"Sending {input_path} to server (Filter: {filter_type}, Chunks: {chunks})...")

    try:
        response = _post_with_retry(
            url=url,
            image_path=input_path,
            data={"filter_type": filter_type, "chunks": chunks},
            timeout=timeout,
            max_retries=max_retries,
            session=session,
        )
    except requests.exceptions.RequestException:
        print("Image processing failed.")
        return

    with open(output_path, "wb") as out_file:
        out_file.write(response.content)

    print(f"Success! Processed image saved to {output_path}")


def request_pipeline(
    image_path: str,
    filters: list[str],
    mode: str = "stack",
    chunks: int = 4,
    output_format: str = "npz",
    output_path: str | None = None,
    lb_strategy: str = "least_connections",
    url: str = "http://127.0.0.1:8000/pipeline",
    timeout: int = 30,
    max_retries: int = 3,
    session: requests.Session | None = None,
):
    """
    Sends an image to /pipeline with automatic retries and MIME detection.
    - When output_format == 'npz': returns (tensor, channel_names) as NumPy arrays
      (and optionally writes the .npz file to output_path).
    - When output_format is 'jpeg' or 'png': saves the image to output_path and returns raw bytes.
    """
    data = {
        "filters": ",".join(filters),
        "mode": mode,
        "chunks": str(chunks),
        "output_format": output_format,
        "lb_strategy": lb_strategy,
    }

    response = _post_with_retry(
        url=url,
        image_path=image_path,
        data=data,
        timeout=timeout,
        max_retries=max_retries,
        session=session,
    )

    if output_path:
        with open(output_path, "wb") as out_f:
            out_f.write(response.content)

    if output_format.lower() == "npz":
        with np.load(io.BytesIO(response.content)) as archive:
            tensor = archive["tensor"]
            channel_names = archive["channel_names"].tolist()
        return tensor, channel_names

    return response.content


def request_features(
    image_path: str,
    resize_dim: int = 128,
    feature_type: str = "combined",
    chunks: int = 4,
    response_format: str = "npy",
    lb_strategy: str = "least_connections",
    url: str = "http://127.0.0.1:8000/extract-features",
    timeout: int = 30,
    max_retries: int = 3,
    session: requests.Session | None = None,
) -> np.ndarray | dict:
    """
    Sends a single image to /extract-features with automatic retries.
    - When response_format == 'npy': returns a 1D float32 NumPy feature vector.
    - When response_format == 'json': returns the full JSON response dict.
    """
    data = {
        "resize_dim": str(resize_dim),
        "feature_type": feature_type,
        "chunks": str(chunks),
        "response_format": response_format,
        "lb_strategy": lb_strategy,
    }

    response = _post_with_retry(
        url=url,
        image_path=image_path,
        data=data,
        timeout=timeout,
        max_retries=max_retries,
        session=session,
    )

    if response_format.lower() == "npy":
        return np.load(io.BytesIO(response.content))

    return response.json()


def extract_dataset_features(
    folder_path: str,
    output_path: str = "dataset_features.npz",
    resize_dim: int = 128,
    feature_type: str = "combined",
    chunks: int = 4,
    lb_strategy: str = "least_connections",
    url: str = "http://127.0.0.1:8000/extract-features",
    timeout: int = 30,
    max_retries: int = 3,
) -> tuple[np.ndarray, list[str]]:
    """
    Iterates over a folder of images using a pooled HTTP session with retries,
    extracts a 1D feature vector per image, stacks them into (N, D) float32 matrix X,
    and saves the dataset to a compressed .npz file.
    """
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"Folder '{folder_path}' not found.")

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    image_files = sorted(
        fname for fname in os.listdir(folder_path)
        if fname.lower().endswith(valid_exts)
    )

    if not image_files:
        raise ValueError(f"No supported image files found in '{folder_path}'.")

    vectors = []
    filenames = []

    with requests.Session() as session:
        for fname in image_files:
            full_path = os.path.join(folder_path, fname)
            vec = request_features(
                image_path=full_path,
                resize_dim=resize_dim,
                feature_type=feature_type,
                chunks=chunks,
                response_format="npy",
                lb_strategy=lb_strategy,
                url=url,
                timeout=timeout,
                max_retries=max_retries,
                session=session,
            )
            vectors.append(vec)
            filenames.append(fname)

    X = np.vstack(vectors).astype(np.float32)

    np.savez_compressed(
        output_path,
        X=X,
        filenames=np.array(filenames),
        feature_type=np.array(feature_type),
        resize_dim=np.array(resize_dim),
    )

    print(f"Saved dataset matrix X with shape {X.shape} to '{output_path}'.")
    return X, filenames
