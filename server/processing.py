import math
import numpy as np
from server.image_math import FILTER_REGISTRY


def strip_chunk_margins(matrix: np.ndarray, top_margin: int, bottom_margin: int) -> np.ndarray:
    keep_start = top_margin
    keep_end = matrix.shape[0] - bottom_margin if bottom_margin > 0 else matrix.shape[0]
    return matrix[keep_start:keep_end]


def chunk_matrix_horizontally(img_matrix: np.ndarray, num_chunks: int, margin: int) -> list:
    """
    Splits a 2D numpy array into balanced horizontal bands with overlapping margins.
    Returns a list of tuples: (chunk_data, top_margin_size, bottom_margin_size)
    """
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


def merge_chunks_vertically(processed_chunks_info: list) -> np.ndarray:
    """
    Strips the overlapping margins from processed chunks and stitches them back together.
    """
    stripped_chunks = [
        strip_chunk_margins(chunk, top_margin, bottom_margin)
        for chunk, top_margin, bottom_margin in processed_chunks_info
    ]
    return np.concatenate(stripped_chunks, axis=0)

def calculate_pipeline_margin(filter_names: list[str], mode:str)->int:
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
        final_raw_float: bool = False
)->np.ndarray:
    if not filter_names:
        raise ValueError("Filter list cannot be empty.")

    cur = chunk
    last_id = len(filter_names) - 1

    for i,name in enumerate(filter_names):
        entry = FILTER_REGISTRY.get(name)
        if entry is None:
            raise ValueError(f"Invalid filter: {name}")

        use_raw_float = final_raw_float if i == last_id else True
        cur = entry["func"](cur, raw_float=use_raw_float)

    return cur

def run_par_stack(chunk: np.ndarray, filter_names: list[str])->np.ndarray:
    if not filter_names:
        raise ValueError("Filter list cannot be empty.")

    levels = []
    for name in filter_names:
        entry = FILTER_REGISTRY.get(name)
        if entry is None:
            raise ValueError(f"Invalid filter: {name}")
        feature_map = entry["func"](chunk, raw_float=True)
        levels.append(feature_map)

    return np.stack(levels, axis=-1).astype(np.float32)

def compute_chunk_stats(chunk: np.ndarray, top_margin: int, bottom_margin: int) -> dict:
    core = strip_chunk_margins(chunk, top_margin, bottom_margin).astype(np.float64)
    return {
        "count": int(core.size),
        "sum": float(np.sum(core)),
        "sum_sq": float(np.sum(core ** 2)),
        "min": float(np.min(core)),
        "max": float(np.max(core)),
    }

def reduce_global_stats(stats_list: list):
    if not stats_list:
        raise ValueError("stats_list cannot be empty.")
    total_count = 0
    total_sum = 0.0
    total_sum_sq = 0.0
    global_min = float("inf")
    global_max = float("-inf")

    for stats in stats_list:
        total_count += stats["count"]
        total_sum += stats["sum"]
        total_sum_sq += stats["sum_sq"]
        global_min = min(global_min, stats["min"])
        global_max = max(global_max, stats["max"])

    if total_count == 0:
        raise ValueError("Total pixel count cannot be zero.")

    global_mean = total_sum / total_count
    variance = (total_sum_sq / total_count) - (global_mean ** 2)
    variance = max(0.0, variance)
    global_std = math.sqrt(variance)

    return {
        "global_mean": global_mean,
        "global_std": global_std,
        "global_min": global_min,
        "global_max": global_max,
    }

def chunk_matrix_cell_aligned(img_matrix: np.ndarray, num_chunks: int, margin: int, unit_size=16) -> list :
    if img_matrix.ndim < 2:
        raise ValueError(f"Expected at least a 2D matrix, got {img_matrix.ndim}D.")

    if unit_size <= 0:
        raise ValueError(f"unit_size must be positive, got {unit_size}.")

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

def merge_feature_vectors(feature_vectors: list[np.ndarray])-> np.ndarray:
    if not feature_vectors:
        raise ValueError("Feature vectors is empty.")

    return  np.concatenate(feature_vectors, axis=0).astype(np.float32)
