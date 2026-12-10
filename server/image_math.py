from PIL import Image
from scipy.signal import convolve2d
import numpy as np
_LAPLACE_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
_SOBEL_X =        np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
_SOBEL_Y =        np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
_GAUSSIAN_KERNEL = (np.array(
[
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1],
        ], dtype=np.float64, ) / 256.0)

_SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)
_EMBOSS_KERNEL =  np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float64)

def original_normalized(img_matrix: np.ndarray, raw_float: bool = False) -> np.ndarray:
    """Identity filter that returns either uint8 luminance or [0, 1] normalized float32 values."""
    if raw_float:
        return img_matrix.astype(np.float32) / 255.0
    return np.clip(img_matrix, 0, 255).astype(np.uint8)

def gaussian_blur(img_matrix: np.ndarray, raw_float: bool = False) -> np.ndarray:
    """Smooths the image using a 5x5 binomial Gaussian kernel to suppress high-frequency noise."""
    gaussian_kernel = _GAUSSIAN_KERNEL

    proc_matrix = convolve2d(img_matrix.astype(np.float64), gaussian_kernel, mode='same', boundary='symm')

    if raw_float:
        return proc_matrix.astype(np.float32)

    proc_matrix = np.clip(proc_matrix, 0, 255)
    return proc_matrix.astype(np.uint8)

def laplace_filter(img_matrix: np.ndarray, raw_float: bool = False) -> np.ndarray:
    """Computes the 2nd-order spatial derivative via a 3x3 Laplacian kernel (signed in float32, absolute value in uint8)."""
    proc_matrix = convolve2d(
        img_matrix.astype(np.float64), _LAPLACE_KERNEL, mode="same", boundary="symm"
    )
    if raw_float:
        return proc_matrix.astype(np.float32)

    proc_matrix = np.clip(np.abs(proc_matrix), 0, 255)
    return proc_matrix.astype(np.uint8)

def sobel_detection(img_matrix: np.ndarray, raw_float: bool = False) -> np.ndarray:
    """Computes 1st-order edge gradient magnitude using horizontal and vertical 3x3 Sobel kernels."""
    sobel_x = _SOBEL_X
    sobel_y = _SOBEL_Y

    img_float = img_matrix.astype(np.float64)
    grad_x = convolve2d(img_float, sobel_x, mode='same', boundary='symm')
    grad_y = convolve2d(img_float, sobel_y, mode='same', boundary='symm')

    proc_matrix = np.sqrt(grad_x ** 2 + grad_y ** 2)

    if raw_float:
        return proc_matrix.astype(np.float32)

    proc_matrix = np.clip(proc_matrix, 0, 255)
    return proc_matrix.astype(np.uint8)

def image_sharpening(img_matrix: np.ndarray, raw_float: bool = False) -> np.ndarray:
    """
    Enhances high-frequency details by applying a direct sharpening kernel.
    Requires margin=1 in chunking.
    """
    sharpen_kernel = _SHARPEN_KERNEL

    proc_matrix = convolve2d(img_matrix.astype(np.float64), sharpen_kernel, mode='same', boundary='symm')

    if raw_float:
        return proc_matrix.astype(np.float32)

    proc_matrix = np.clip(proc_matrix, 0, 255)
    return proc_matrix.astype(np.uint8)


def laplacian_enhancement(img_matrix: np.ndarray, raw_float: bool = False) -> np.ndarray:
    """Boosts edge contrast by subtracting the Laplacian second derivative from the original image."""
    laplace_kernel = _LAPLACE_KERNEL

    img_float = img_matrix.astype(np.float64)
    edges = convolve2d(img_float, laplace_kernel, mode='same', boundary='symm')

    proc_matrix = img_float - edges

    if raw_float:
        return proc_matrix.astype(np.float32)

    proc_matrix = np.clip(proc_matrix, 0, 255)
    return proc_matrix.astype(np.uint8)


def emboss_effect(img_matrix: np.ndarray, raw_float: bool = False) -> np.ndarray:
    """Creates a 3D diagonal relief effect by convolving with an emboss kernel and adding a 128 mid-gray offset."""
    emboss_kernel = _EMBOSS_KERNEL

    proc_matrix = convolve2d(img_matrix.astype(np.float64), emboss_kernel, mode='same', boundary='symm')
    proc_matrix = proc_matrix + 128.0

    if raw_float:
        return proc_matrix.astype(np.float32)

    proc_matrix = np.clip(proc_matrix, 0, 255)
    return proc_matrix.astype(np.uint8)


def binarize_and_sketch(img_matrix: np.ndarray, raw_float: bool = False, threshold: int = 60) -> np.ndarray:
    """Thresholds Sobel gradient magnitudes into an inverted black-and-white pencil-sketch mask."""
    sobel_x = _SOBEL_X
    sobel_y = _SOBEL_Y

    img_float = img_matrix.astype(np.float64)
    grad_x = convolve2d(img_float, sobel_x, mode='same', boundary='symm')
    grad_y = convolve2d(img_float, sobel_y, mode='same', boundary='symm')

    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    sketch_matrix = np.where(magnitude > threshold, 0, 255)

    if raw_float:
        return sketch_matrix.astype(np.float32)

    sketch_matrix = np.clip(sketch_matrix, 0, 255)
    return sketch_matrix.astype(np.uint8)

def gradient_and_orient_calc(matrix : np.ndarray)-> tuple:
    """Computes both Sobel gradient magnitude and unsigned edge orientation angles in [0, 180) degrees."""
    matrix = matrix.astype(np.float64)
    sobel_x = _SOBEL_X
    sobel_y = _SOBEL_Y

    grad_x = convolve2d(matrix, sobel_x, mode='same', boundary='symm')
    grad_y = convolve2d(matrix, sobel_y, mode='same', boundary='symm')

    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    angle = np.arctan2(grad_y, grad_x) * 180.0 / np.pi
    angle[angle < 0] += 180
    angle[angle >= 180] = 0

    return magnitude, angle

def harris_corner_detection(img_matrix: np.ndarray, raw_float: bool = False, k: float = 0.04, threshold: float = 1e6) -> np.ndarray:
    """Computes the Harris corner response matrix R from Gaussian-smoothed gradient structure tensors."""
    sobel_x = _SOBEL_X
    sobel_y = _SOBEL_Y

    img_float = img_matrix.astype(np.float64)
    I_x = convolve2d(img_float, sobel_x, mode='same', boundary='symm')
    I_y = convolve2d(img_float, sobel_y, mode='same', boundary='symm')

    I_xx = I_x ** 2
    I_yy = I_y ** 2
    I_xy = I_x * I_y

    gaussian_kernel = _GAUSSIAN_KERNEL

    S_xx = convolve2d(I_xx, gaussian_kernel, mode='same', boundary='symm')
    S_yy = convolve2d(I_yy, gaussian_kernel, mode='same', boundary='symm')
    S_xy = convolve2d(I_xy, gaussian_kernel, mode='same', boundary='symm')

    det_M = (S_xx * S_yy) - (S_xy ** 2)
    trace_M = S_xx + S_yy
    R = det_M - k * (trace_M ** 2)

    if raw_float:
        return R.astype(np.float32)

    corner_matrix = np.clip(img_matrix, 0, 255).astype(np.uint8)
    corner_matrix[R > threshold] = 255

    return corner_matrix

def canny_stage1_nms(img_matrix: np.ndarray) -> np.ndarray:
    """Stage 1 of Canny: applies Gaussian smoothing, Sobel gradients, and 4-direction Non-Maximum Suppression."""
    blurred = gaussian_blur(img_matrix, True).astype(np.float64)
    magnitude, angle = gradient_and_orient_calc(blurred)

    Z = np.zeros(magnitude.shape, dtype=np.float32)
    if magnitude.shape[0] < 3 or magnitude.shape[1] < 3:
        return Z

    mag = magnitude[1:-1, 1:-1]
    ang = angle[1:-1, 1:-1]

    # 0° / 180°: horizontal neighbors (j+1, j-1)
    dir_0 = ((0 <= ang) & (ang < 22.5)) | ((157.5 <= ang) & (ang <= 180))
    max_0 = (mag >= magnitude[1:-1, 2:]) & (mag >= magnitude[1:-1, :-2])

    # 45°: main diagonal neighbors (i+1, j+1) and (i-1, j-1)
    dir_45 = (22.5 <= ang) & (ang < 67.5)
    max_45 = (mag >= magnitude[2:, 2:]) & (mag >= magnitude[:-2, :-2])

    # 90°: vertical neighbors (i+1, j) and (i-1, j)
    dir_90 = (67.5 <= ang) & (ang < 112.5)
    max_90 = (mag >= magnitude[2:, 1:-1]) & (mag >= magnitude[:-2, 1:-1])

    # 135°: anti-diagonal neighbors (i+1, j-1) and (i-1, j+1)
    dir_135 = (112.5 <= ang) & (ang < 157.5)
    max_135 = (mag >= magnitude[2:, :-2]) & (mag >= magnitude[:-2, 2:])

    keep_mask = (
            (dir_0 & max_0) |
            (dir_45 & max_45) |
            (dir_90 & max_90) |
            (dir_135 & max_135)
    )

    interior = Z[1:-1, 1:-1]
    interior[keep_mask] = mag[keep_mask]

    return Z

def canny_stage2_hysteresis(z: np.ndarray, global_max=None, raw_float=False) -> np.ndarray:
    """Stage 2 of Canny: applies dual thresholding (using global_max) and 1-hop 8-neighbor weak-edge promotion."""
    max_val = float(z.max()) if global_max is None else float(global_max)

    if max_val <= 0.0:
        return np.zeros(z.shape, dtype=np.float32 if raw_float else np.uint8)

    high_threshold = max_val * 0.15
    low_threshold = high_threshold * 0.05

    strong_mask = z >= high_threshold
    weak_mask = (z < high_threshold) & (z >= low_threshold)

    res = np.zeros(z.shape, dtype=np.uint8)
    res[strong_mask] = 255

    if z.shape[0] >= 3 and z.shape[1] >= 3:
        has_strong_neighbor = (
            strong_mask[:-2, :-2] | strong_mask[:-2, 1:-1] | strong_mask[:-2, 2:] |
            strong_mask[1:-1, :-2] |                         strong_mask[1:-1, 2:] |
            strong_mask[2:, :-2]  | strong_mask[2:, 1:-1]  | strong_mask[2:, 2:]
        )
        interior = res[1:-1, 1:-1]
        interior[weak_mask[1:-1, 1:-1] & has_strong_neighbor] = 255

    if raw_float:
        return res.astype(np.float32)

    return res

def canny_edge_detection(img_matrix: np.ndarray, raw_float: bool = False) -> np.ndarray:
    """Convenience wrapper running Canny Stage 1 (NMS) and Stage 2 (hysteresis) sequentially on a single matrix."""
    return canny_stage2_hysteresis(canny_stage1_nms(img_matrix), global_max=None, raw_float=raw_float)

def apply_z_score_normalization(matrix: np.ndarray, global_mean: float, global_std: float, eps: float = 1e-12) -> np.ndarray:
    """Standardizes a matrix to zero mean and unit variance using global statistics, safely returning zeros on flat inputs."""
    if not np.isfinite(global_std) or global_std <= eps:
        return np.zeros(matrix.shape, dtype=np.float32)
    normalized = (matrix.astype(np.float64) - float(global_mean)) / float(global_std)
    return normalized.astype(np.float32)


def apply_minmax_normalization(matrix: np.ndarray, global_min: float, global_max: float, eps: float = 1e-12) -> np.ndarray:
    """Rescales a matrix into [0, 1] using global min/max statistics, safely returning zeros on constant inputs."""
    value_range = float(global_max) - float(global_min)
    if not np.isfinite(value_range) or value_range <= eps:
        return np.zeros(matrix.shape, dtype=np.float32)
    normalized = (matrix.astype(np.float64) - float(global_min)) / value_range
    return normalized.astype(np.float32)

def save_filter_result(image_path: str, filter_f, output_path: str):
    """Local utility that loads a grayscale image from disk, applies a filter function, and saves the output."""
    img = Image.open(image_path).convert('L')
    img_matrix = np.array(img)

    res_matrix = filter_f(img_matrix)

    res_img = Image.fromarray(res_matrix)
    res_img.save(output_path)

FILTER_REGISTRY = {
    "original":        {"func": original_normalized,     "radius": 0},
    "laplace":         {"func": laplace_filter,          "radius": 1},
    "sobel":           {"func": sobel_detection,         "radius": 1},
    "sharpen":         {"func": image_sharpening,        "radius": 1},
    "laplace_enhance": {"func": laplacian_enhancement,   "radius": 1},
    "emboss":          {"func": emboss_effect,           "radius": 1},
    "sketch":          {"func": binarize_and_sketch,     "radius": 1},
    "gaussian":        {"func": gaussian_blur,           "radius": 2},
    "harris":          {"func": harris_corner_detection, "radius": 3},
    "canny":           {"func": canny_edge_detection,    "radius": 5},
}