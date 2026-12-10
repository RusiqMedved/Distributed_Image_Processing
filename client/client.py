import argparse
import io
import json
import mimetypes
import os
import random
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

RETRYABLE_4XX = frozenset({408, 429})


def _detect_mime_type(image_path: str) -> str:
    """Infers the HTTP Content-Type (MIME type) of an image from its file extension."""

    ext = os.path.splitext(image_path)[1].lower()
    if ext in MIME_MAP:
        return MIME_MAP[ext]
    guessed, _ = mimetypes.guess_type(image_path)
    return guessed or "application/octet-stream"


def _validate_output_path(output_path: str) -> None:
    """Checks that the destination path is not a directory and that its parent folder exists."""

    abs_path = os.path.abspath(output_path)
    if os.path.isdir(abs_path):
        raise IsADirectoryError(f"Output path '{output_path}' is a directory, not a file.")
    output_dir = os.path.dirname(abs_path)
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Output directory '{output_dir}' does not exist.")


def _post_with_retry(
    url: str,
    image_path: str,
    data: dict,
    timeout: int | float = 30,
    max_retries: int = 3,
    session: requests.Session | None = None,
) -> requests.Response:
    """
    Sends a multipart image POST request with jittered exponential backoff,
    aborting immediately on non-retryable 4xx errors.
    """
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Input file '{image_path}' not found.")

    content_type = _detect_mime_type(image_path)
    filename = os.path.basename(image_path)
    req_timeout = (min(3.0, float(timeout)), float(timeout))
    owns_session = session is None
    active_session = session or requests.Session()

    try:
        for attempt in range(1, max_retries + 1):
            try:
                with open(image_path, "rb") as img_file:
                    files = {"file": (filename, img_file, content_type)}
                    response = active_session.post(url, files=files, data=data, timeout=req_timeout)
                    response.raise_for_status()
                return response

            except requests.exceptions.HTTPError as e:
                err_response = e.response
                print(f"Attempt {attempt}/{max_retries} failed for '{filename}': HTTP error: {e}")
                if err_response is not None:
                    print(f"Server message: {err_response.text}")
                    if 400 <= err_response.status_code < 500 and err_response.status_code not in RETRYABLE_4XX:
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

            wait_time = (2 ** attempt) * random.uniform(0.5, 1.5)
            print(f"Retrying in {wait_time:.2f} seconds...\n")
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
    lb_strategy: str = "least_connections",
    normalize: str = "none",
    output_format: str = "jpeg",
    max_retries: int = 3,
    timeout: int = 30,
    url: str = "http://127.0.0.1:8000/process",
    session: requests.Session | None = None,
    raise_on_error: bool = False,
) -> bool:
    """
    High-level helper that posts an image to /process and saves the resulting file,
    returning True/False on success/failure.
    """

    if not os.path.isfile(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        if raise_on_error:
            raise FileNotFoundError(f"Input file '{input_path}' not found.")
        return False

    try:
        _validate_output_path(output_path)
    except OSError as e:
        print(f"Error: {e}")
        if raise_on_error:
            raise
        return False

    fmt = output_format.lower()
    print(
        f"Sending {input_path} to server "
        f"(Filter: {filter_type}, Chunks: {chunks}, Normalize: {normalize}, Format: {fmt})..."
    )

    data = {
        "filter_type": filter_type,
        "chunks": str(chunks),
        "lb_strategy": lb_strategy,
        "normalize": normalize,
        "output_format": fmt,
    }

    try:
        response = _post_with_retry(
            url=url,
            image_path=input_path,
            data=data,
            timeout=timeout,
            max_retries=max_retries,
            session=session,
        )
        with open(output_path, "wb") as out_file:
            out_file.write(response.content)
    except (requests.exceptions.RequestException, ValueError, OSError) as e:
        print(f"Image processing failed: {e}")
        if raise_on_error:
            raise
        return False

    print(f"Success! Processed image saved to {output_path}")
    return True


def request_process(
    image_path: str,
    filter_type: str,
    chunks: int = 4,
    lb_strategy: str = "least_connections",
    normalize: str = "none",
    output_format: str = "npz",
    output_path: str | None = None,
    url: str = "http://127.0.0.1:8000/process",
    timeout: int = 30,
    max_retries: int = 3,
    session: requests.Session | None = None,
):
    """
    Calls /process and returns either a (tensor, metadata) tuple for .npz outputs or raw image bytes for JPEG/PNG.
    """
    if output_path:
        _validate_output_path(output_path)

    fmt = output_format.lower()
    data = {
        "filter_type": filter_type,
        "chunks": str(chunks),
        "lb_strategy": lb_strategy,
        "normalize": normalize,
        "output_format": fmt,
    }

    response = _post_with_retry(
        url=url,
        image_path=image_path,
        data=data,
        timeout=timeout,
        max_retries=max_retries,
        session=session,
    )

    if fmt == "npz":
        with np.load(io.BytesIO(response.content), allow_pickle=False) as archive:
            tensor = archive["tensor"]
            metadata = {
                key: archive[key].item() if archive[key].ndim == 0 else archive[key].tolist()
                for key in archive.files
                if key != "tensor"
            }
        if output_path:
            with open(output_path, "wb") as out_f:
                out_f.write(response.content)
        return tensor, metadata

    if output_path:
        with open(output_path, "wb") as out_f:
            out_f.write(response.content)
    return response.content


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
    Calls /pipeline for sequential or stacked multi-filter execution,
    returning (tensor, channel_names) for .npz or raw bytes.
    """
    if output_path:
        _validate_output_path(output_path)

    fmt = output_format.lower()
    data = {
        "filters": ",".join(filters),
        "mode": mode,
        "chunks": str(chunks),
        "output_format": fmt,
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

    if fmt == "npz":
        with np.load(io.BytesIO(response.content), allow_pickle=False) as archive:
            tensor = archive["tensor"]
            channel_names = archive["channel_names"].tolist()
        if output_path:
            with open(output_path, "wb") as out_f:
                out_f.write(response.content)
        return tensor, channel_names

    if output_path:
        with open(output_path, "wb") as out_f:
            out_f.write(response.content)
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
    Calls /extract-features for a single image and returns
    a 1D float32 NumPy vector (.npy) or a JSON dictionary.
    """
    fmt = response_format.lower()
    data = {
        "resize_dim": str(resize_dim),
        "feature_type": feature_type,
        "chunks": str(chunks),
        "response_format": fmt,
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

    if fmt == "npy":
        return np.load(io.BytesIO(response.content), allow_pickle=False)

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
    Batch-processes a folder of images over a pooled HTTP session and
    saves the stacked (N, D) float32 matrix to a .npz archive.
    """
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"Folder '{folder_path}' not found.")

    _validate_output_path(output_path)

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    image_files = sorted(
        fname for fname in os.listdir(folder_path)
        if fname.lower().endswith(valid_exts)
        and os.path.isfile(os.path.join(folder_path, fname))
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

def _build_parser() -> argparse.ArgumentParser:
    """Defines the CLI argument parser and subcommands (process, pipeline, features, dataset)."""
    parser = argparse.ArgumentParser(
        description="CLI client for the Distributed Image Processing cluster."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Gateway base URL (default: http://127.0.0.1:8000).",
    )
    parser.add_argument("--timeout", type=int, default=30, help="Request timeout in seconds.")
    parser.add_argument("--retries", type=int, default=3, help="Max retry attempts.")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Single filter / MapReduce (/process)
    p_proc = subparsers.add_parser("process", help="Apply a single filter via /process.")
    p_proc.add_argument("--image", required=True, help="Path to input image.")
    p_proc.add_argument("--filter", dest="filter_type", required=True, help="Filter name (e.g. sobel, harris, canny).")
    p_proc.add_argument("--out", required=True, help="Output file path (e.g. out.jpg or out.npz).")
    p_proc.add_argument("--chunks", type=int, default=4, help="Number of parallel chunks (1-16).")
    p_proc.add_argument(
        "--strategy",
        default="least_connections",
        choices=["round_robin", "least_connections", "weighted"],
        help="Load balancer strategy.",
    )
    p_proc.add_argument(
        "--normalize",
        default="none",
        choices=["none", "z_score", "min_max"],
        help="Global MapReduce normalization (requires --format npz).",
    )
    p_proc.add_argument(
        "--format",
        dest="output_format",
        default="jpeg",
        choices=["jpeg", "png", "npz"],
        help="Output format.",
    )

    # 2. Multi-stage DAG (/pipeline)
    p_pipe = subparsers.add_parser("pipeline", help="Run a sequential or stacked pipeline via /pipeline.")
    p_pipe.add_argument("--image", required=True, help="Path to input image.")
    p_pipe.add_argument("--filters", required=True, help="Comma-separated filters (e.g. original,sobel,laplace).")
    p_pipe.add_argument("--out", required=True, help="Output file path.")
    p_pipe.add_argument("--mode", default="stack", choices=["sequential", "stack"], help="Pipeline mode.")
    p_pipe.add_argument("--chunks", type=int, default=4, help="Number of parallel chunks (1-16).")
    p_pipe.add_argument(
        "--strategy",
        default="least_connections",
        choices=["round_robin", "least_connections", "weighted"],
    )
    p_pipe.add_argument(
        "--format",
        dest="output_format",
        default="npz",
        choices=["jpeg", "png", "npz"],
    )

    # 3. Single-image ML features (/extract-features)
    p_feat = subparsers.add_parser("features", help="Extract a 1D ML feature vector via /extract-features.")
    p_feat.add_argument("--image", required=True, help="Path to input image.")
    p_feat.add_argument("--out", default=None, help="Optional output file path (.npy or .json).")
    p_feat.add_argument("--resize-dim", type=int, default=128, help="Square resize dim (multiple of 16).")
    p_feat.add_argument("--feature-type", default="combined", choices=["hog", "stats", "combined"])
    p_feat.add_argument("--chunks", type=int, default=4)
    p_feat.add_argument(
        "--strategy",
        default="least_connections",
        choices=["round_robin", "least_connections", "weighted"],
    )
    p_feat.add_argument("--format", dest="response_format", default="npy", choices=["npy", "json"])

    # 4. Batch dataset builder (/extract-features)
    p_data = subparsers.add_parser("dataset", help="Extract features for a folder of images.")
    p_data.add_argument("--folder", required=True, help="Input directory containing images.")
    p_data.add_argument("--out", default="dataset_features.npz", help="Output .npz dataset path.")
    p_data.add_argument("--resize-dim", type=int, default=128)
    p_data.add_argument("--feature-type", default="combined", choices=["hog", "stats", "combined"])
    p_data.add_argument("--chunks", type=int, default=4)
    p_data.add_argument(
        "--strategy",
        default="least_connections",
        choices=["round_robin", "least_connections", "weighted"],
    )

    return parser


def main() -> None:
    """CLI entry point that parses command-line arguments and dispatches the selected client command."""
    args = _build_parser().parse_args()
    base_url = args.base_url.rstrip("/")

    if args.command == "process":
        ok = send_image(
            input_path=args.image,
            filter_type=args.filter_type,
            output_path=args.out,
            chunks=args.chunks,
            lb_strategy=args.strategy,
            normalize=args.normalize,
            output_format=args.output_format,
            max_retries=args.retries,
            timeout=args.timeout,
            url=f"{base_url}/process",
        )
        if not ok:
            raise SystemExit(1)

    elif args.command == "pipeline":
        filter_list = [f.strip() for f in args.filters.split(",") if f.strip()]
        result = request_pipeline(
            image_path=args.image,
            filters=filter_list,
            mode=args.mode,
            chunks=args.chunks,
            output_format=args.output_format,
            output_path=args.out,
            lb_strategy=args.strategy,
            url=f"{base_url}/pipeline",
            timeout=args.timeout,
            max_retries=args.retries,
        )
        if args.output_format == "npz":
            tensor, channels = result
            print(f"Saved pipeline tensor {tensor.shape} ({tensor.dtype}), channels={channels} to '{args.out}'.")
        else:
            print(f"Saved pipeline image ({len(result)} bytes) to '{args.out}'.")

    elif args.command == "features":
        if args.out:
            _validate_output_path(args.out)
        result = request_features(
            image_path=args.image,
            resize_dim=args.resize_dim,
            feature_type=args.feature_type,
            chunks=args.chunks,
            response_format=args.response_format,
            lb_strategy=args.strategy,
            url=f"{base_url}/extract-features",
            timeout=args.timeout,
            max_retries=args.retries,
        )
        if args.response_format == "npy":
            if args.out:
                np.save(args.out, result)
                print(f"Saved feature vector {result.shape} ({result.dtype}) to '{args.out}'.")
            else:
                print(f"Extracted feature vector: shape={result.shape}, dtype={result.dtype}")
        else:
            if args.out:
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(result, f)
                print(f"Saved JSON features (dim={result['feature_dim']}) to '{args.out}'.")
            else:
                print(f"Extracted JSON features: feature_dim={result['feature_dim']}, chunks_used={result['chunks_used']}")

    elif args.command == "dataset":
        extract_dataset_features(
            folder_path=args.folder,
            output_path=args.out,
            resize_dim=args.resize_dim,
            feature_type=args.feature_type,
            chunks=args.chunks,
            lb_strategy=args.strategy,
            url=f"{base_url}/extract-features",
            timeout=args.timeout,
            max_retries=args.retries,
        )


if __name__ == "__main__":
    main()