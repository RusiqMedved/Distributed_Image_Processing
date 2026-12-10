import numpy as np
from server.image_math import (
    gradient_and_orient_calc,
    laplace_filter,
    harris_corner_detection,
)
from server.processing import strip_chunk_margins

def _signed_log1p(value: float) -> float:
    """Applies sign-preserving log1p compression to tame heavy-tailed energy features (e.g., Harris R, Laplacian variance)."""
    return float(np.sign(value) * np.log1p(abs(value)))


def compute_chunk_hog(
    chunk: np.ndarray,
    top_margin: int,
    bottom_margin: int,
    cell_size: int = 8,
    block_size: int = 2,
    num_bins: int = 9,
    precomputed_grad: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Extracts a vectorized, L2-normalized Histogram of Oriented Gradients descriptor over non-overlapping 2x2 cell blocks."""

    if precomputed_grad is not None:
        magnitude, angle = precomputed_grad
    else:
        magnitude, angle = gradient_and_orient_calc(chunk)

    mag_core = strip_chunk_margins(magnitude, top_margin, bottom_margin)
    ang_core = strip_chunk_margins(angle, top_margin, bottom_margin)

    h_core, w = mag_core.shape
    block_px = cell_size * block_size

    if h_core % block_px != 0 or w % block_px != 0:
        raise ValueError(
            f"Core chunk shape {(h_core, w)} must be divisible by {block_px} "
            f"(cell_size={cell_size} * block_size={block_size})."
        )

    n_cell_y = h_core // cell_size
    n_cell_x = w // cell_size

    mag_cell = mag_core.reshape(n_cell_y, cell_size, n_cell_x, cell_size)
    ang_cells = ang_core.reshape(n_cell_y, cell_size, n_cell_x, cell_size)

    bin_width = 180.0 / num_bins
    bin_indices = np.clip((ang_cells // bin_width).astype(np.int32), 0, num_bins - 1)

    histograms = np.zeros((n_cell_y, n_cell_x, num_bins), dtype=np.float64)
    for b in range(num_bins):
        histograms[:, :, b] = np.sum(
            np.where(bin_indices == b, mag_cell, 0.0),
            axis=(1, 3),
        )

    n_blocks_y = n_cell_y // block_size
    n_blocks_x = n_cell_x // block_size

    blocks = (
        histograms
        .reshape(n_blocks_y, block_size, n_blocks_x, block_size, num_bins)
        .transpose(0, 2, 1, 3, 4)
        .reshape(n_blocks_y, n_blocks_x, -1)
    )

    eps = 1e-5
    l2_norm = np.sqrt(np.sum(blocks ** 2, axis=-1, keepdims=True) + eps ** 2)
    normalized_blocks = blocks / l2_norm

    return normalized_blocks.reshape(-1).astype(np.float32)


def compute_chunk_stats_vector(
    chunk: np.ndarray,
    top_margin: int,
    bottom_margin: int,
    edge_threshold: float = 60.0,
    corner_threshold: float = 1e6,
    precomputed_magnitude: np.ndarray | None = None,
) -> np.ndarray:
    """Computes an 8-element intensity, gradient, Laplacian texture, and Harris corner summary vector for a chunk."""

    core = strip_chunk_margins(chunk, top_margin, bottom_margin).astype(np.float64)
    mean_int = np.mean(core)
    std_int = np.std(core)

    norm_mean = mean_int / 255.0
    norm_std = std_int / 255.0

    if std_int > 1e-8:
        skewness = np.mean(((core - mean_int) / std_int) ** 3)
    else:
        skewness = 0.0

    if precomputed_magnitude is not None:
        magnitude = precomputed_magnitude
    else:
        magnitude, _ = gradient_and_orient_calc(chunk)
    mag_core = strip_chunk_margins(magnitude, top_margin, bottom_margin)

    mean_grad_mag = np.mean(mag_core)
    edge_density = np.mean(mag_core > edge_threshold)

    laplace_raw = laplace_filter(chunk, raw_float=True)
    laplace_core = strip_chunk_margins(laplace_raw, top_margin, bottom_margin)
    laplace_var = _signed_log1p(float(np.var(laplace_core, dtype=np.float64)))

    harris_raw = harris_corner_detection(chunk, raw_float=True)
    harris_core = strip_chunk_margins(harris_raw, top_margin, bottom_margin)

    corner_density = np.mean(harris_core > corner_threshold)
    corner_strength_p99 = _signed_log1p(float(np.percentile(harris_core, 99)))

    return np.array(
        [
            norm_mean,
            norm_std,
            skewness,
            mean_grad_mag,
            edge_density,
            laplace_var,
            corner_density,
            corner_strength_p99,
        ],
        dtype=np.float32,
    )


def extract_chunk_features(
    chunk: np.ndarray,
    top_margin: int,
    bottom_margin: int,
    feature_type: str = "combined",
) -> np.ndarray:
    """Dispatches chunk feature extraction for 'hog', 'stats', or 'combined' (reusing Sobel gradients in combined mode)."""

    if feature_type == "hog":
        return compute_chunk_hog(chunk, top_margin, bottom_margin)
    elif feature_type == "stats":
        return compute_chunk_stats_vector(chunk, top_margin, bottom_margin)
    elif feature_type == "combined":
        magnitude, angle = gradient_and_orient_calc(chunk)
        hog_vec = compute_chunk_hog(
            chunk,
            top_margin,
            bottom_margin,
            precomputed_grad=(magnitude, angle),
        )
        stats_vec = compute_chunk_stats_vector(
            chunk,
            top_margin,
            bottom_margin,
            precomputed_magnitude=magnitude,
        )
        return np.concatenate([hog_vec, stats_vec]).astype(np.float32)
    else:
        raise ValueError(
            f"Invalid feature_type '{feature_type}'. "
            "Expected 'hog', 'stats', or 'combined'."
        )