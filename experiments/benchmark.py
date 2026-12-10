"""
Comprehensive Benchmark Suite for Distributed_Image_Processing.

Experiments:
  1. speedup   - Parallel scaling across N={1, 2, 4, 8} chunks + Amdahl's Law fit
                 on heavy CV/ML workloads (harris, canny, 4-channel pipeline stack).
  2. lb        - Load balancer comparison (round_robin, least_connections, weighted)
                 under concurrent burst traffic with EMA warm-up.
  3. endpoints - End-to-end ML Hub comparison (Fast Path vs 2-Phase vs 3-Phase
                 MapReduce, Pipeline Sequential vs Stack, Feature Extraction .npy vs JSON).

Outputs:
  - Formatted console tables
  - Markdown report (experiments/results/benchmark_report.md)
  - Raw JSON + CSV data (experiments/results/)
  - Speedup, Load Balancer, and Endpoint PNG plots (if matplotlib is installed)
"""

import argparse
import csv
import io
import json
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from PIL import Image

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# ---------------------------------------------------------------------------
# Test Image Preparation (In-Memory — Zero Disk I/O During Timing)
# ---------------------------------------------------------------------------

def generate_synthetic_image_bytes(size: int = 2048, seed: int = 42) -> tuple[bytes, str, str]:
    """
    Generates a deterministic high-frequency grayscale image rich in edges,
    gradients, corners, and texture so Sobel/Canny/Harris/HOG exercise all paths.
    Returns (jpeg_bytes, filename, mime_type).
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)

    # Smooth background gradient + sinusoidal textures + sharp checkerboard blocks
    base = 128.0 + 45.0 * np.sin(x / 18.0) * np.cos(y / 22.0)
    checker = (((x // 64).astype(np.int32) + (y // 64).astype(np.int32)) % 2) * 70.0
    rings = 35.0 * np.sin(np.sqrt((x - size / 2) ** 2 + (y - size / 2) ** 2) / 14.0)
    noise = rng.normal(0.0, 12.0, size=(size, size)).astype(np.float32)

    img_arr = np.clip(base + checker + rings + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_arr, mode="L").save(buf, format="JPEG", quality=92)
    return buf.getvalue(), f"synthetic_{size}x{size}.jpg", "image/jpeg"


def load_image_bytes(image_path: str | None, synthetic_size: int) -> tuple[bytes, str, str]:
    if image_path is None:
        return generate_synthetic_image_bytes(size=synthetic_size)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Benchmark image not found: {image_path}")

    ext = os.path.splitext(image_path)[1].lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }
    mime = mime_map.get(ext, "image/jpeg")
    with open(image_path, "rb") as f:
        return f.read(), os.path.basename(image_path), mime


# ---------------------------------------------------------------------------
# HTTP Helper & Statistics / Amdahl Math
# ---------------------------------------------------------------------------
def fetch_cluster_health(base_url: str) -> dict:
    """Queries Gateway /health to inspect worker health and processed-chunk counters."""
    resp = requests.get(f"{base_url}/health", timeout=5)
    resp.raise_for_status()
    return resp.json()


def _format_worker_dist(dist: dict[str, int]) -> str:
    """Formats {'http://worker1:8000': 32, ...} as 'worker1=32, worker2=32'."""
    parts = []
    for worker_url, count in dist.items():
        short_name = worker_url.replace("http://", "").replace("https://", "").split(":")[0]
        parts.append(f"{short_name}={count}")
    return ", ".join(parts)

def timed_post(
    session: requests.Session,
    url: str,
    img_bytes: bytes,
    filename: str,
    mime: str,
    data: dict,
    timeout: int = 60,
) -> tuple[float, int]:
    """Posts an in-memory image and returns (elapsed_seconds, response_byte_len)."""
    files = {"file": (filename, io.BytesIO(img_bytes), mime)}
    t0 = time.perf_counter()
    resp = session.post(url, files=files, data=data, timeout=timeout)
    elapsed = time.perf_counter() - t0
    if resp.status_code != 200:
        raise RuntimeError(f"POST {url} failed ({resp.status_code}): {resp.text[:200]}")
    return elapsed, len(resp.content)


def fit_amdahl_alpha(chunk_counts: list[int], avg_times: dict[int, float]) -> float:
    """
    Fits the parallelizable fraction alpha in [0, 1] using closed-form least squares
    on Amdahl's Law: T_p / T_1 = 1 - alpha * (1 - 1/p).
    """
    t1 = avg_times[1]
    xs, ys = [], []
    for p in chunk_counts:
        if p <= 1:
            continue
        x = 1.0 - (1.0 / p)
        y = 1.0 - (avg_times[p] / t1)
        xs.append(x)
        ys.append(y)

    denom = sum(x * x for x in xs)
    if denom <= 0:
        return 0.0
    alpha = sum(x * y for x, y in zip(xs, ys)) / denom
    return max(0.0, min(1.0, alpha))


def amdahl_speedup(alpha: float, p: int) -> float:
    return 1.0 / ((1.0 - alpha) + (alpha / p))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


# ---------------------------------------------------------------------------
# Experiment 1: Speedup & Amdahl's Law Scaling
# ---------------------------------------------------------------------------

def run_speedup_experiment(
    base_url: str,
    img_bytes: bytes,
    filename: str,
    mime: str,
    chunk_counts: list[int],
    runs: int,
    warmup: int,
) -> dict:
    workloads = [
        {
            "name": "Harris Corner (Fast Path)",
            "endpoint": "/process",
            "data": {"filter_type": "harris", "lb_strategy": "round_robin", "output_format": "jpeg"},
        },
        {
            "name": "Canny Edge (2-Phase MapReduce)",
            "endpoint": "/process",
            "data": {"filter_type": "canny", "lb_strategy": "round_robin", "output_format": "jpeg"},
        },
        {
            "name": "4-Channel ML Stack (/pipeline .npz)",
            "endpoint": "/pipeline",
            "data": {
                "filters": "original,sobel,laplace,harris",
                "mode": "stack",
                "output_format": "npz",
                "lb_strategy": "round_robin",
            },
        },
    ]

    results = {}
    print("\n" + "=" * 86)
    print(f"EXPERIMENT 1: PARALLEL SPEEDUP & AMDAHL'S LAW (chunks={chunk_counts}, runs={runs})")
    print("=" * 86)

    with requests.Session() as session:
        # Global warm-up to spin up ProcessPoolExecutor workers and HTTP pools
        print(f"Warming up cluster ({warmup} requests)...")
        for _ in range(warmup):
            timed_post(
                session,
                f"{base_url}/process",
                img_bytes,
                filename,
                mime,
                {"filter_type": "sobel", "chunks": str(max(chunk_counts)), "lb_strategy": "round_robin"},
            )

        for wl in workloads:
            wl_name = wl["name"]
            url = f"{base_url}{wl['endpoint']}"
            print(f"\n--- Workload: {wl_name} ---")
            print(
                f"{'Chunks (p)':<11} | {'Mean (s)':<10} | {'Std (s)':<9} | "
                f"{'Speedup (Sp)':<13} | {'Efficiency':<11} | {'Amdahl Pred':<11}"
            )
            print("-" * 80)

            raw_by_p: dict[int, list[float]] = {}
            avg_by_p: dict[int, float] = {}
            std_by_p: dict[int, float] = {}

            for p in chunk_counts:
                payload = {**wl["data"], "chunks": str(p)}
                # 1 config warm-up
                timed_post(session, url, img_bytes, filename, mime, payload)

                samples = []
                for _ in range(runs):
                    elapsed, _ = timed_post(session, url, img_bytes, filename, mime, payload)
                    samples.append(elapsed)

                raw_by_p[p] = samples
                avg_by_p[p] = statistics.mean(samples)
                std_by_p[p] = statistics.stdev(samples) if len(samples) > 1 else 0.0

            alpha = fit_amdahl_alpha(chunk_counts, avg_by_p)
            t1 = avg_by_p[1]
            max_theoretical = (1.0 / (1.0 - alpha)) if alpha < 0.9999 else float("inf")

            rows = []
            for p in chunk_counts:
                sp = t1 / avg_by_p[p]
                eff = sp / p
                pred = amdahl_speedup(alpha, p)
                rows.append({
                    "p": p,
                    "mean_s": round(avg_by_p[p], 4),
                    "std_s": round(std_by_p[p], 4),
                    "speedup": round(sp, 4),
                    "efficiency": round(eff, 4),
                    "amdahl_pred": round(pred, 4),
                })
                print(
                    f"{p:<11} | {avg_by_p[p]:<10.4f} | {std_by_p[p]:<9.4f} | "
                    f"{sp:<13.3f} | {eff * 100:<10.1f}% | {pred:<11.3f}"
                )

            print(
                f"Fitted Amdahl parallel fraction alpha = {alpha:.3f} "
                f"(serial = {1.0 - alpha:.3f}, theoretical S_inf = {max_theoretical:.2f}x)"
            )

            results[wl_name] = {
                "alpha": round(alpha, 4),
                "serial_fraction": round(1.0 - alpha, 4),
                "theoretical_max_speedup": round(max_theoretical, 3) if max_theoretical != float("inf") else None,
                "rows": rows,
            }

    return results


# ---------------------------------------------------------------------------
# Experiment 2: Load Balancer Strategy Comparison (Concurrent Burst Load)
# ---------------------------------------------------------------------------

def run_lb_experiment(
    base_url: str,
    img_bytes: bytes,
    filename: str,
    mime: str,
    total_requests: int,
    concurrency: int,
    chunks: int,
    warmup: int,
) -> list[dict]:
    strategies = ["round_robin", "least_connections", "weighted"]
    url = f"{base_url}/process"

    print("\n" + "=" * 86)
    print(
        f"EXPERIMENT 2: LOAD BALANCER STRATEGIES "
        f"(requests={total_requests}, concurrency={concurrency}, chunks={chunks}, filter=harris)"
    )
    print("=" * 86)
    print(
        f"{'Strategy':<19} | {'Wall (s)':<9} | {'Req/s':<8} | "
        f"{'Mean (s)':<9} | {'P95 (s)':<9} | {'Errors':<6}"
    )
    print("-" * 74)

    # Warm up worker EMA latencies across all nodes so 'weighted' has accurate estimates
    with requests.Session() as warm_session:
        for _ in range(max(warmup, 4)):
            timed_post(
                warm_session,
                url,
                img_bytes,
                filename,
                mime,
                {"filter_type": "harris", "chunks": str(chunks), "lb_strategy": "round_robin"},
            )

    summary = []
    for strategy in strategies:
        before = {w["url"]: w["total_processed"] for w in fetch_cluster_health(base_url)["workers"]}
        latencies: list[float] = []
        errors = 0
        thread_local = threading.local()
        created_sessions: list[requests.Session] = []
        sessions_lock = threading.Lock()

        def _worker_req() -> float:
            s = getattr(thread_local, "session", None)
            if s is None:
                s = requests.Session()
                thread_local.session = s
                with sessions_lock:
                    created_sessions.append(s)
            elapsed, _ = timed_post(
                s,
                url,
                img_bytes,
                filename,
                mime,
                {"filter_type": "harris", "chunks": str(chunks), "lb_strategy": strategy},
            )
            return elapsed

        wall_t0 = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_worker_req) for _ in range(total_requests)]
                for fut in as_completed(futures):
                    try:
                        latencies.append(fut.result())
                    except Exception as exc:
                        errors += 1
                        print(f"  [!] Request error ({strategy}): {exc}")
        finally:
            for s in created_sessions:
                s.close()
        wall_s = time.perf_counter() - wall_t0

        after = {w["url"]: w["total_processed"] for w in fetch_cluster_health(base_url)["workers"]}
        dist = {url_k: after.get(url_k, 0) - before.get(url_k, 0) for url_k in after}

        succeeded = len(latencies)
        throughput = succeeded / wall_s if wall_s > 0 else 0.0
        mean_lat = statistics.mean(latencies) if latencies else 0.0
        p95_lat = percentile(latencies, 95)

        summary.append({
            "strategy": strategy,
            "wall_s": round(wall_s, 4),
            "throughput_rps": round(throughput, 3),
            "mean_latency_s": round(mean_lat, 4),
            "p95_latency_s": round(p95_lat, 4),
            "errors": errors,
            "worker_distribution": dist,
        })
        print(
            f"{strategy:<19} | {wall_s:<9.3f} | {throughput:<8.2f} | "
            f"{mean_lat:<9.3f} | {p95_lat:<9.3f} | {errors:<6} | {_format_worker_dist(dist)}"
        )

    return summary


# ---------------------------------------------------------------------------
# Experiment 3: ML Hub Endpoints & Serialization Overhead
# ---------------------------------------------------------------------------

def run_endpoints_experiment(
    base_url: str,
    img_bytes: bytes,
    filename: str,
    mime: str,
    chunks: int,
    runs: int,
) -> list[dict]:
    cases = [
        (
            "Fast Path: /process (sobel, jpeg)",
            "/process",
            {"filter_type": "sobel", "chunks": str(chunks), "normalize": "none", "output_format": "jpeg"},
        ),
        (
            "Fast Path: /process (sobel, npz float32)",
            "/process",
            {"filter_type": "sobel", "chunks": str(chunks), "normalize": "none", "output_format": "npz"},
        ),
        (
            "2-Phase MapReduce: /process (sobel + z_score)",
            "/process",
            {"filter_type": "sobel", "chunks": str(chunks), "normalize": "z_score", "output_format": "npz"},
        ),
        (
            "2-Phase MapReduce: /process (canny, jpeg)",
            "/process",
            {"filter_type": "canny", "chunks": str(chunks), "normalize": "none", "output_format": "jpeg"},
        ),
        (
            "3-Phase MapReduce: /process (canny + z_score)",
            "/process",
            {"filter_type": "canny", "chunks": str(chunks), "normalize": "z_score", "output_format": "npz"},
        ),
        (
            "Pipeline Sequential: gaussian->sobel (jpeg)",
            "/pipeline",
            {"filters": "gaussian,sobel", "mode": "sequential", "chunks": str(chunks), "output_format": "jpeg"},
        ),
        (
            "Pipeline Stack: 4-ch ML Tensor (.npz)",
            "/pipeline",
            {"filters": "original,sobel,laplace,harris", "mode": "stack", "chunks": str(chunks), "output_format": "npz"},
        ),
        (
            "Features: /extract-features (combined, npy)",
            "/extract-features",
            {"resize_dim": "128", "feature_type": "combined", "chunks": str(chunks), "response_format": "npy"},
        ),
        (
            "Features: /extract-features (combined, json)",
            "/extract-features",
            {"resize_dim": "128", "feature_type": "combined", "chunks": str(chunks), "response_format": "json"},
        ),
    ]

    print("\n" + "=" * 86)
    print(f"EXPERIMENT 3: ML HUB ENDPOINTS & PROTOCOL OVERHEAD (chunks={chunks}, runs={runs})")
    print("=" * 86)
    print(f"{'Endpoint / Configuration':<48} | {'Mean (s)':<9} | {'Std (s)':<8} | {'Payload KB':<10}")
    print("-" * 86)

    rows = []
    with requests.Session() as session:
        for label, ep, data in cases:
            url = f"{base_url}{ep}"
            # 1 warm-up per case
            timed_post(session, url, img_bytes, filename, mime, data)

            times = []
            payload_bytes = 0
            for _ in range(runs):
                elapsed, nbytes = timed_post(session, url, img_bytes, filename, mime, data)
                times.append(elapsed)
                payload_bytes = nbytes

            mean_s = statistics.mean(times)
            std_s = statistics.stdev(times) if len(times) > 1 else 0.0
            kb = payload_bytes / 1024.0

            rows.append({
                "label": label,
                "endpoint": ep,
                "mean_s": round(mean_s, 4),
                "std_s": round(std_s, 4),
                "payload_kb": round(kb, 2),
            })
            print(f"{label:<48} | {mean_s:<9.4f} | {std_s:<8.4f} | {kb:<10.1f}")

    return rows


# ---------------------------------------------------------------------------
# Report Export (Markdown, CSV, JSON) & Matplotlib Plots
# ---------------------------------------------------------------------------

def save_reports_and_plots(report: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # 1. Raw JSON
    json_path = os.path.join(out_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # 2. Markdown report ready to paste into docs/documentation.md
    md_lines = [
        "# Benchmark Results",
        "",
        f"- **Target:** `{report['meta']['base_url']}`",
        f"- **Image:** `{report['meta']['image']}` ({report['meta']['image_kb']} KB)",
        f"- **Runs per config:** {report['meta']['runs']}",
        "",
    ]

    if "speedup" in report:
        md_lines.append("## 1. Parallel Speedup & Amdahl's Law")
        md_lines.append("")
        csv_rows = []
        for wl_name, wl_data in report["speedup"].items():
            s_inf_str = (
                f"{wl_data['theoretical_max_speedup']}"
                if wl_data["theoretical_max_speedup"] is not None
                else "\\infty"
            )
            md_lines.append(
                f"### {wl_name} (fitted $\\alpha = {wl_data['alpha']}$, "
                f"$S_\\infty = {s_inf_str}\\times$)"
            )
            md_lines.append("")
            md_lines.append("| Chunks ($p$) | Mean Time (s) | Std Dev (s) | Speedup ($S_p$) | Efficiency ($E_p$) | Amdahl Predicted $S_p$ |")
            md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
            for r in wl_data["rows"]:
                md_lines.append(
                    f"| {r['p']} | {r['mean_s']:.4f} | {r['std_s']:.4f} | "
                    f"{r['speedup']:.3f}x | {r['efficiency'] * 100:.1f}% | {r['amdahl_pred']:.3f}x |"
                )
                csv_rows.append({"workload": wl_name, "alpha": wl_data["alpha"], **r})
            md_lines.append("")

        with open(os.path.join(out_dir, "speedup.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    if "load_balancer" in report:
        md_lines.append("## 2. Load Balancer Strategy Comparison")
        md_lines.append("")
        md_lines.append(
            "| Strategy | Total Wall Time (s) | Throughput (req/s) | Mean Latency (s) | "
            "P95 Latency (s) | Errors | Worker Chunk Distribution |"
        )
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        lb_csv_rows = []
        for r in report["load_balancer"]:
            dist_str = _format_worker_dist(r.get("worker_distribution", {}))
            md_lines.append(
                f"| `{r['strategy']}` | {r['wall_s']:.3f} | {r['throughput_rps']:.2f} | "
                f"{r['mean_latency_s']:.3f} | {r['p95_latency_s']:.3f} | {r['errors']} | {dist_str} |"
            )
            lb_csv_rows.append({
                **{k: v for k, v in r.items() if k != "worker_distribution"},
                "worker_distribution": json.dumps(r.get("worker_distribution", {})),
            })
        md_lines.append("")

        with open(os.path.join(out_dir, "load_balancer.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(lb_csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(lb_csv_rows)

    if "endpoints" in report:
        md_lines.append("## 3. ML Hub Endpoints & Serialization Overhead")
        md_lines.append("")
        md_lines.append("| Configuration | Mean Time (s) | Std Dev (s) | Response Size (KB) |")
        md_lines.append("| :--- | :---: | :---: | :---: |")
        for r in report["endpoints"]:
            md_lines.append(f"| {r['label']} | {r['mean_s']:.4f} | {r['std_s']:.4f} | {r['payload_kb']:.1f} |")
        md_lines.append("")

        with open(os.path.join(out_dir, "endpoints.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report["endpoints"][0].keys()))
            writer.writeheader()
            writer.writerows(report["endpoints"])

    md_path = os.path.join(out_dir, "benchmark_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\nSaved Markdown report -> {md_path}")
    print(f"Saved JSON & CSV data -> {out_dir}")

    # 3. Charts (optional, requires matplotlib)
    if not HAS_MATPLOTLIB:
        print("Tip: install matplotlib (`pip install matplotlib`) to auto-generate PNG charts.")
        return

    if "speedup" in report:
        fig, ax = plt.subplots(figsize=(8, 5))
        all_ps = sorted({r["p"] for wl in report["speedup"].values() for r in wl["rows"]})
        ax.plot(all_ps, all_ps, linestyle="--", color="gray", label="Ideal Linear Speedup ($S_p = p$)")

        for wl_name, wl_data in report["speedup"].items():
            ps = [r["p"] for r in wl_data["rows"]]
            sps = [r["speedup"] for r in wl_data["rows"]]
            preds = [r["amdahl_pred"] for r in wl_data["rows"]]
            line, = ax.plot(ps, sps, marker="o", linewidth=2, label=f"{wl_name} (measured)")
            ax.plot(
                ps,
                preds,
                linestyle=":",
                color=line.get_color(),
                alpha=0.8,
                label=f"{wl_name} (Amdahl α={wl_data['alpha']:.2f})",
            )

        ax.set_title("Distributed Image Processing — Speedup vs. Chunks (Amdahl's Law)")
        ax.set_xlabel("Number of Parallel Chunks (p)")
        ax.set_ylabel("Speedup ($S_p = T_1 / T_p$)")
        ax.set_xticks(all_ps)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "speedup_amdahl.png"), dpi=160)
        plt.close(fig)

    if "load_balancer" in report:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
        names = [r["strategy"] for r in report["load_balancer"]]
        rps = [r["throughput_rps"] for r in report["load_balancer"]]
        means = [r["mean_latency_s"] for r in report["load_balancer"]]
        p95s = [r["p95_latency_s"] for r in report["load_balancer"]]

        ax1.bar(names, rps, color=["#4C72B0", "#55A868", "#C44E52"])
        ax1.set_title("Cluster Throughput (Higher is Better)")
        ax1.set_ylabel("Requests / second")
        ax1.grid(axis="y", alpha=0.3)

        x = np.arange(len(names))
        w = 0.35
        ax2.bar(x - w / 2, means, w, label="Mean Latency")
        ax2.bar(x + w / 2, p95s, w, label="P95 Latency")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names)
        ax2.set_title("Request Latency (Lower is Better)")
        ax2.set_ylabel("Latency (s)")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "lb_comparison.png"), dpi=160)
        plt.close(fig)

    if "endpoints" in report:
        fig, ax = plt.subplots(figsize=(9, 5))
        labels = [r["label"] for r in report["endpoints"]]
        means = [r["mean_s"] for r in report["endpoints"]]
        stds = [r["std_s"] for r in report["endpoints"]]
        y_pos = np.arange(len(labels))

        ax.barh(y_pos, means, xerr=stds, capsize=3, color="#4C72B0")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Execution Time (s)")
        ax.set_title("ML Hub Endpoints & MapReduce Barrier Overhead")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "ml_endpoints.png"), dpi=160)
        plt.close(fig)

    print(f"Saved PNG plots       -> {out_dir}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Distributed Image Processing cluster.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Gateway base URL.")
    parser.add_argument(
        "--image",
        default=None,
        help="Path to test image. If omitted, generates a deterministic synthetic high-res image.",
    )
    parser.add_argument("--size", type=int, default=2048, help="Synthetic image dimension (default: 2048).")
    parser.add_argument(
        "--chunks",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Chunk counts for Experiment 1 (must include 1). Default: 1 2 4 8.",
    )
    parser.add_argument("--runs", type=int, default=5, help="Measured runs per config (default: 5).")
    parser.add_argument("--warmup", type=int, default=2, help="Warm-up requests before timing (default: 2).")
    parser.add_argument("--lb-requests", type=int, default=32, help="Total requests in Experiment 2 (default: 32).")
    parser.add_argument("--lb-concurrency", type=int, default=4, help="Concurrent clients in Experiment 2 (default: 4).")
    parser.add_argument("--lb-chunks", type=int, default=4, help="Chunks per request in Experiments 2 & 3 (default: 4).")
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=["speedup", "lb", "endpoints"],
        default=["speedup", "lb", "endpoints"],
        help="Which experiments to run (default: all three).",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"),
        help="Directory for Markdown/CSV/JSON/PNG outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_url = args.url.rstrip("/")
    unique_chunks = sorted(set(args.chunks))

    if "speedup" in args.experiments and 1 not in unique_chunks:
        raise ValueError("--chunks must include 1 as the serial baseline T_1.")

    img_bytes, filename, mime = load_image_bytes(args.image, args.size)
    print(f"Loaded benchmark image '{filename}' ({len(img_bytes) / 1024:.1f} KB, {mime})")

    report = {
        "meta": {
            "base_url": base_url,
            "image": filename,
            "image_kb": round(len(img_bytes) / 1024.0, 1),
            "runs": args.runs,
            "chunks": unique_chunks,
        }
    }

    try:
        health = fetch_cluster_health(base_url)
        healthy = health.get("healthy_workers", 0)
        total = health.get("total_workers", 0)
        print(f"Cluster health: {health.get('status', 'unknown')} ({healthy}/{total} workers healthy)")
        if healthy < total:
            print(
                f"[WARNING] Only {healthy}/{total} workers are healthy! "
                "Speedup and LB results may reflect a degraded cluster."
            )
        report["meta"]["cluster_health_before"] = {
            "status": health.get("status"),
            "healthy_workers": healthy,
            "total_workers": total,
        }

        if "speedup" in args.experiments:
            report["speedup"] = run_speedup_experiment(
                base_url, img_bytes, filename, mime, unique_chunks, args.runs, args.warmup
            )

        if "lb" in args.experiments:
            report["load_balancer"] = run_lb_experiment(
                base_url,
                img_bytes,
                filename,
                mime,
                args.lb_requests,
                args.lb_concurrency,
                args.lb_chunks,
                args.warmup,
            )

        if "endpoints" in args.experiments:
            report["endpoints"] = run_endpoints_experiment(
                base_url, img_bytes, filename, mime, args.lb_chunks, args.runs
            )
    except requests.exceptions.ConnectionError:
        print(f"\n[ERROR] Could not connect to Gateway at {base_url}. Is `docker compose up` running?")
        raise SystemExit(1)

    save_reports_and_plots(report, args.out_dir)

if __name__ == "__main__":
    main()