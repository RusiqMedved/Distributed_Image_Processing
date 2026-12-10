import math
import numpy as np
from server.image_math import FILTER_REGISTRY


def strip_chunk_margins(matrix: np.ndarray, top_margin: int, bottom_margin: int) -> np.ndarray:
    """Removes the top and bottom overlap halo rows from a processed chunk to isolate its core region."""

    if top_margin < 0 or bottom_margin < 0:
        raise ValueError(f"Margins must be non-negative, got top={top_margin}, bottom={bottom_margin}.")
    if (top_margin + bottom_margin) >= matrix.shape[0]:
        raise ValueError(
            f"Margins (top={top_margin}, bottom={bottom_margin}) exceed chunk height {matrix.shape[0]}."
        )
    keep_start = top_margin
    keep_end = matrix.shape[0] - bottom_margin if bottom_margin > 0 else matrix.shape[0]
    return matrix[keep_start:keep_end]


def chunk_matrix_horizontally(img_matrix: np.ndarray, num_chunks: int, margin: int) -> list:
    """Splits a 2D matrix into balanced horizontal strips with symmetric top/bottom overlap margins."""

    if img_matrix.ndim < 2 or img_matrix.shape[0] <= 0 or img_matrix.shape[1] <= 0:
        raise ValueError(f"Expected a non-empty 2D+ matrix, got shape {img_matrix.shape}.")
    if margin < 0:
        raise ValueError(f"Margin must be non-negative, got {margin}.")

    height = img_matrix.shape[0]
    num_chunks = max(1, min(num_chunks, height))
    chunks = []

    for i in range(num_chunks):
        start_row = (i * height) // num_chunks
        end_row = ((i + 1) * height) // num_chunks

        start_overlap = max(0, start_row - margin)
        end_overlap = min(height, end_row + margin)

        chunk = img_matrix[start_overlap:end_overlap, :].copy()

        top_margin = start_row - start_overlap
        bottom_margin = end_overlap - end_row

        chunks.append((chunk, top_margin, bottom_margin))

    return chunks

def chunk_matrix_cell_aligned(img_matrix: np.ndarray, num_chunks: int, margin: int, unit_size=16) -> list :
    """Splits a 2D matrix into horizontal strips aligned to multiples of unit_size (16 px) for block-invariant HOG extraction."""

    if img_matrix.ndim < 2:
        raise ValueError(f"Expected at least a 2D matrix, got {img_matrix.ndim}D.")

    if unit_size <= 0:
        raise ValueError(f"unit_size must be positive, got {unit_size}.")

    if margin < 0:
        raise ValueError(f"margin must be non-negative, got {margin}.")

    height, width = img_matrix.shape[0], img_matrix.shape[1]
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got height={height}, width={width}.")

    if height % unit_size != 0:
        raise ValueError(f"Image height ({height}) must be divisible by unit_size ({unit_size}).")

    if width % unit_size != 0:
        raise ValueError(f"Image width ({width}) must be divisible by unit_size ({unit_size}).")

    total_bands = height // unit_size
    num_chunks = max(1, min(num_chunks, total_bands))
    chunks = []

    for i in range(num_chunks):
        start_band = (i * total_bands) // num_chunks
        end_band = ((i + 1) * total_bands) // num_chunks
        start_row = start_band * unit_size
        end_row = end_band * unit_size

        start_overlap = max(0, start_row - margin)
        end_overlap = min(height, end_row + margin)

        chunk = img_matrix[start_overlap:end_overlap, :].copy()

        top_margin = start_row - start_overlap
        bottom_margin = end_overlap - end_row

        chunks.append((chunk, top_margin, bottom_margin))

    return chunks


def merge_chunks_vertically(processed_chunks_info: list) -> np.ndarray:
    """Strips overlap margins from each processed chunk and concatenates them vertically into the full 2D/3D result."""
    if not processed_chunks_info:
        raise ValueError("processed_chunks_info cannot be empty.")

    stripped_chunks = [
        strip_chunk_margins(chunk, top_margin, bottom_margin)
        for chunk, top_margin, bottom_margin in processed_chunks_info
    ]
    return np.concatenate(stripped_chunks, axis=0)

def merge_feature_vectors(feature_vectors: list[np.ndarray])-> np.ndarray:
    """Concatenates per-chunk 1D feature vectors in strip order into a single float32 descriptor."""
    if not feature_vectors:
        raise ValueError("Feature vectors is empty.")

    return  np.concatenate(feature_vectors, axis=0).astype(np.float32)

def calculate_pipeline_margin(filter_names: list[str], mode:str)->int:
    """Computes the required overlap radius for a pipeline: sum of radii for sequential mode, max radius for stack mode."""

    if not filter_names:
        raise ValueError("Filter list cannot be empty.")

    radii = []
    for name in filter_names:
        entry = FILTER_REGISTRY.get(name)
        if entry is None:
            raise ValueError(f"Invalid filter: {name}")
        radii.append(entry["radius"])

    if mode == "sequential":
        return sum(radii)
    elif mode == "stack":
        return max(radii)
    else:
        raise ValueError(f"Invalid execution mode: {mode}")

def run_seq_pipeline(
    chunk: np.ndarray,
    filter_names: list[str],
    final_raw_float: bool = False,
) -> np.ndarray:
    """Executes an ordered chain of filters in memory on a chunk while keeping intermediate steps in float32."""
    if not filter_names:
        raise ValueError("Filter list cannot be empty.")

    cur = chunk
    last_id = len(filter_names) - 1

    for i, name in enumerate(filter_names):
        entry = FILTER_REGISTRY.get(name)
        if entry is None:
            raise ValueError(f"Invalid filter: {name}")

        is_last = i == last_id
        # Keep intermediate 'original' in [0, 255] float32 so downstream filters
        # with [0, 255] thresholds/offsets (sketch, harris, emboss) do not break.
        if name == "original" and not is_last:
            cur = cur.astype(np.float32)
            continue

        use_raw_float = final_raw_float if is_last else True
        cur = entry["func"](cur, raw_float=use_raw_float)

    return cur

def run_par_stack(chunk: np.ndarray, filter_names: list[str], raw_float: bool = True)->np.ndarray:
    """Independently applies multiple filters to the same chunk and stacks their outputs along the channel axis (H, W, C)."""

    if not filter_names:
        raise ValueError("Filter list cannot be empty.")

    levels = []
    for name in filter_names:
        entry = FILTER_REGISTRY.get(name)
        if entry is None:
            raise ValueError(f"Invalid filter: {name}")
        feature_map = entry["func"](chunk, raw_float=raw_float)
        levels.append(feature_map)

    out_dtype = np.float32 if raw_float else np.uint8
    return np.stack(levels, axis=-1).astype(out_dtype)

def compute_chunk_stats(chunk: np.ndarray, top_margin: int, bottom_margin: int) -> dict:
    """Computes Chan's local summary statistics (count, mean, m2, min, max) strictly over a chunk's margin-stripped core."""

    core = strip_chunk_margins(chunk, top_margin, bottom_margin).astype(np.float64)
    count = int(core.size)
    mean = float(np.mean(core))
    m2 = float(np.sum((core - mean) ** 2, dtype=np.float64))
    return {
        "count": count,
        "mean": mean,
        "m2": m2,
        "min": float(np.min(core)),
        "max": float(np.max(core)),
    }

def reduce_global_stats(stats_list: list[dict]) -> dict:
    """Combines per-chunk summaries into exact whole-image mean, standard deviation, min, and max using Chan's parallel variance formula."""

    if not stats_list:
        raise ValueError("stats_list cannot be empty.")

    total_count = 0
    global_mean = 0.0
    global_m2 = 0.0
    global_min = float("inf")
    global_max = float("-inf")

    for stats in stats_list:
        n_b = int(stats["count"])
        if n_b < 0:
            raise ValueError(f"Chunk pixel count cannot be negative, got {n_b}.")
        if n_b == 0:
            continue

        mean_b = float(stats["mean"])
        m2_b = float(stats["m2"])

        if total_count == 0:
            total_count = n_b
            global_mean = mean_b
            global_m2 = m2_b
        else:
            n_a = total_count
            new_count = n_a + n_b
            delta = mean_b - global_mean
            global_mean = global_mean + delta * (n_b / new_count)
            global_m2 = global_m2 + m2_b + (delta ** 2) * (n_a * n_b / new_count)
            total_count = new_count

        global_min = min(global_min, float(stats["min"]))
        global_max = max(global_max, float(stats["max"]))

    if total_count == 0:
        raise ValueError("Total pixel count cannot be zero.")

    variance = max(0.0, global_m2 / total_count)
    global_std = math.sqrt(variance)

    return {
        "global_mean": global_mean,
        "global_std": global_std,
        "global_min": global_min,
        "global_max": global_max,
    }
