# Benchmark Results

- **Target:** `http://127.0.0.1:8000`
- **Image:** `synthetic_2048x2048.jpg` (1789.3 KB)
- **Runs per config:** 5

## 1. Parallel Speedup & Amdahl's Law

### Harris Corner (Fast Path) (fitted $\alpha = 0.7736$, $S_\infty = 4.417\times$)

| Chunks ($p$) | Mean Time (s) | Std Dev (s) | Speedup ($S_p$) | Efficiency ($E_p$) | Amdahl Predicted $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.1454 | 0.0629 | 1.000x | 100.0% | 1.000x |
| 2 | 0.6496 | 0.0421 | 1.763x | 88.1% | 1.631x |
| 4 | 0.5400 | 0.0347 | 2.121x | 53.0% | 2.382x |
| 8 | 0.3494 | 0.0861 | 3.278x | 41.0% | 3.095x |

### Canny Edge (2-Phase MapReduce) (fitted $\alpha = 0.88$, $S_\infty = 8.334\times$)

| Chunks ($p$) | Mean Time (s) | Std Dev (s) | Speedup ($S_p$) | Efficiency ($E_p$) | Amdahl Predicted $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.1052 | 0.0413 | 1.000x | 100.0% | 1.000x |
| 2 | 0.5640 | 0.0180 | 1.960x | 98.0% | 1.786x |
| 4 | 0.3722 | 0.0188 | 2.970x | 74.2% | 2.941x |
| 8 | 0.2887 | 0.0188 | 3.829x | 47.9% | 4.348x |

### 4-Channel ML Stack (/pipeline .npz) (fitted $\alpha = 0.3232$, $S_\infty = 1.477\times$)

| Chunks ($p$) | Mean Time (s) | Std Dev (s) | Speedup ($S_p$) | Efficiency ($E_p$) | Amdahl Predicted $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5.3486 | 0.1882 | 1.000x | 100.0% | 1.000x |
| 2 | 4.5818 | 0.2130 | 1.167x | 58.4% | 1.193x |
| 4 | 3.9928 | 0.1945 | 1.339x | 33.5% | 1.320x |
| 8 | 3.8314 | 0.0656 | 1.396x | 17.4% | 1.394x |

## 3. ML Hub Endpoints & Serialization Overhead

| Configuration | Mean Time (s) | Std Dev (s) | Response Size (KB) |
| :--- | :---: | :---: | :---: |
| Fast Path: /process (sobel, jpeg) | 0.1960 | 0.0193 | 1648.0 |
| Fast Path: /process (sobel, npz float32) | 3.9834 | 0.0573 | 8750.6 |
| 2-Phase MapReduce: /process (sobel + z_score) | 4.0160 | 0.0537 | 8816.2 |
| 2-Phase MapReduce: /process (canny, jpeg) | 0.3602 | 0.0258 | 2135.2 |
| 3-Phase MapReduce: /process (canny + z_score) | 0.8182 | 0.0269 | 539.8 |
| Pipeline Sequential: gaussian->sobel (jpeg) | 0.2452 | 0.0260 | 833.5 |
| Pipeline Stack: 4-ch ML Tensor (.npz) | 3.9704 | 0.1230 | 41246.3 |
| Features: /extract-features (combined, npy) | 0.0763 | 0.0042 | 9.2 |
| Features: /extract-features (combined, json) | 0.0763 | 0.0105 | 44.7 |
