import os
import pytest
import numpy as np
from PIL import Image
from server.image_math import (
    save_filter_result,
    laplace_filter,
    gaussian_blur,
    sobel_detection,
    canny_edge_detection,
    canny_stage1_nms,
    canny_stage2_hysteresis,
    image_sharpening,
    laplacian_enhancement,
    emboss_effect,
    binarize_and_sketch,
    harris_corner_detection,
    apply_z_score_normalization,
    apply_minmax_normalization,
)
from server.processing import (
    calculate_pipeline_margin,
    chunk_matrix_horizontally,
    merge_chunks_vertically,
    run_seq_pipeline,
    run_par_stack,
    compute_chunk_stats,
    reduce_global_stats,
    chunk_matrix_cell_aligned,
    merge_feature_vectors,
)
from server.features import extract_chunk_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "res", "test.jpg")


def _run_filter_test(filter_func, tmp_path, filename):
    output_file = tmp_path / filename
    save_filter_result(INPUT_FILE, filter_func, str(output_file))
    assert output_file.exists()
    assert output_file.stat().st_size > 0


def test_laplace_creates_file(tmp_path):
    _run_filter_test(laplace_filter, tmp_path, "laplace_out.jpg")


def test_canny_creates_file(tmp_path):
    _run_filter_test(canny_edge_detection, tmp_path, "canny_out.jpg")


def test_gaussian_creates_file(tmp_path):
    _run_filter_test(gaussian_blur, tmp_path, "gaussian_out.jpg")


def test_sobel_creates_file(tmp_path):
    _run_filter_test(sobel_detection, tmp_path, "sobel_out.jpg")


def test_sharpen_creates_file(tmp_path):
    _run_filter_test(image_sharpening, tmp_path, "sharpen_out.jpg")


def test_laplace_enhance_creates_file(tmp_path):
    _run_filter_test(laplacian_enhancement, tmp_path, "laplace_enhance_out.jpg")


def test_emboss_creates_file(tmp_path):
    _run_filter_test(emboss_effect, tmp_path, "emboss_out.jpg")


def test_sketch_creates_file(tmp_path):
    _run_filter_test(binarize_and_sketch, tmp_path, "sketch_out.jpg")


def test_harris_creates_file(tmp_path):
    _run_filter_test(harris_corner_detection, tmp_path, "harris_out.jpg")


def test_sequential_pipeline_zero_seam():
    """
    Proves cumulative margin math eliminates chunk border seams:
    4-chunk sequential execution must match 1-chunk execution in float32.
    """
    img = Image.open(INPUT_FILE).convert("L")
    img_matrix = np.array(img)

    pipeline = ["gaussian", "sharpen", "sobel"]
    margin = calculate_pipeline_margin(pipeline, mode="sequential")
    assert margin == 4  # 2 (gaussian) + 1 (sharpen) + 1 (sobel)

    single_res = run_seq_pipeline(img_matrix, pipeline, final_raw_float=True)

    chunks_info = chunk_matrix_horizontally(img_matrix, num_chunks=4, margin=margin)
    processed_chunks = [
        (run_seq_pipeline(chunk, pipeline, final_raw_float=True), top, bot)
        for chunk, top, bot in chunks_info
    ]
    stitched_res = merge_chunks_vertically(processed_chunks)

    assert stitched_res.dtype == np.float32
    assert stitched_res.shape == single_res.shape
    assert np.allclose(single_res, stitched_res, atol=1e-5)


def test_parallel_stack_tensor_precision_and_shape():
    """
    Verifies 3D (H, W, C) float32 tensor stitching and that negative derivatives
    (e.g., Laplace) are preserved without uint8 clipping.
    """
    img = Image.open(INPUT_FILE).convert("L")
    img_matrix = np.array(img)

    filters = ["original", "sobel", "laplace", "harris"]
    margin = calculate_pipeline_margin(filters, mode="stack")
    assert margin == 3  # max(0, 1, 1, 3)

    single_tensor = run_par_stack(img_matrix, filters)

    chunks_info = chunk_matrix_horizontally(img_matrix, num_chunks=4, margin=margin)
    processed_chunks = [
        (run_par_stack(chunk, filters), top, bot)
        for chunk, top, bot in chunks_info
    ]
    stitched_tensor = merge_chunks_vertically(processed_chunks)

    assert stitched_tensor.dtype == np.float32
    assert stitched_tensor.shape == (img_matrix.shape[0], img_matrix.shape[1], len(filters))
    assert np.allclose(single_tensor, stitched_tensor, atol=1e-4)

    # Channel 0 ("original") should be normalized to [0.0, 1.0]
    assert stitched_tensor[:, :, 0].min() >= 0.0
    assert stitched_tensor[:, :, 0].max() <= 1.0

    # Channel 2 ("laplace") must preserve negative second-derivative values
    assert stitched_tensor[:, :, 2].min() < 0.0


def test_two_phase_mapreduce_canny_eliminates_seams():
    """
    Proves 4-chunk Two-Phase MapReduce Canny matches single-image Canny
    by sharing global_max across all chunks before hysteresis.
    """
    img = Image.open(INPUT_FILE).convert("L")
    img_matrix = np.array(img)

    single_canny = canny_edge_detection(img_matrix, raw_float=False)

    chunks_info = chunk_matrix_horizontally(img_matrix, num_chunks=4, margin=5)
    phase1 = []
    stats_list = []
    for chunk, top, bot in chunks_info:
        z = canny_stage1_nms(chunk)
        stats_list.append(compute_chunk_stats(z, top, bot))
        phase1.append((z, top, bot))

    global_stats = reduce_global_stats(stats_list)
    phase2 = [
        (canny_stage2_hysteresis(z, global_max=global_stats["global_max"], raw_float=False), top, bot)
        for z, top, bot in phase1
    ]
    stitched_canny = merge_chunks_vertically(phase2)

    assert stitched_canny.dtype == np.uint8
    assert np.array_equal(single_canny, stitched_canny)


def test_two_phase_global_zscore_and_minmax_normalization():
    """
    Verifies global MapReduce statistics produce exact global Z-score (mean=0, std=1)
    and Min-Max ([0, 1]) tensors across chunk boundaries.
    """
    img = Image.open(INPUT_FILE).convert("L")
    img_matrix = np.array(img)

    chunks_info = chunk_matrix_horizontally(img_matrix, num_chunks=4, margin=1)
    phase1 = []
    stats_list = []
    for chunk, top, bot in chunks_info:
        sobel_f32 = sobel_detection(chunk, raw_float=True)
        stats_list.append(compute_chunk_stats(sobel_f32, top, bot))
        phase1.append((sobel_f32, top, bot))

    g = reduce_global_stats(stats_list)

    z_chunks = [
        (apply_z_score_normalization(mat, g["global_mean"], g["global_std"]), top, bot)
        for mat, top, bot in phase1
    ]
    z_stitched = merge_chunks_vertically(z_chunks)
    assert np.isclose(z_stitched.mean(), 0.0, atol=1e-4)
    assert np.isclose(z_stitched.std(), 1.0, atol=1e-4)

    mm_chunks = [
        (apply_minmax_normalization(mat, g["global_min"], g["global_max"]), top, bot)
        for mat, top, bot in phase1
    ]
    mm_stitched = merge_chunks_vertically(mm_chunks)
    assert np.isclose(mm_stitched.min(), 0.0, atol=1e-5)
    assert np.isclose(mm_stitched.max(), 1.0, atol=1e-5)


def test_hog_parallel_invariance():
    """
    Proves cell-aligned 2x2 block HOG extraction is invariant across
    1, 2, and 4 chunks.
    """
    img = Image.open(INPUT_FILE).convert("L").resize((128, 128), Image.Resampling.BILINEAR)
    img_matrix = np.array(img)

    vectors = {}
    for k in (1, 2, 4):
        chunks_info = chunk_matrix_cell_aligned(img_matrix, num_chunks=k, margin=1, unit_size=16)
        chunk_vecs = [
            extract_chunk_features(chunk, top, bot, feature_type="hog")
            for chunk, top, bot in chunks_info
        ]
        vectors[k] = merge_feature_vectors(chunk_vecs)

    # 128x128 -> 16x16 cells -> 8x8 non-overlapping 2x2 blocks * 36 bins = 2304
    assert vectors[1].shape == (2304,)
    assert vectors[2].shape == (2304,)
    assert vectors[4].shape == (2304,)
    assert np.allclose(vectors[1], vectors[2], atol=1e-5)
    assert np.allclose(vectors[1], vectors[4], atol=1e-5)


def test_features_zero_variance_safety_and_alignment_guard():
    """
    Verifies solid-color images do not produce NaN/Inf in skewness or L2 norm,
    and unaligned dimensions raise ValueError.
    """
    solid = np.full((128, 128), 128, dtype=np.uint8)
    chunks_info = chunk_matrix_cell_aligned(solid, num_chunks=4, margin=3, unit_size=16)

    stats_vec = merge_feature_vectors([
        extract_chunk_features(c, t, b, feature_type="stats") for c, t, b in chunks_info
    ])
    combined_vec = merge_feature_vectors([
        extract_chunk_features(c, t, b, feature_type="combined") for c, t, b in chunks_info
    ])

    assert stats_vec.shape == (32,)
    assert combined_vec.shape == (2336,)
    assert not np.isnan(combined_vec).any()
    assert not np.isinf(combined_vec).any()

    unaligned = np.zeros((100, 128), dtype=np.uint8)
    with pytest.raises(ValueError):
        chunk_matrix_cell_aligned(unaligned, num_chunks=4, margin=1, unit_size=16)

