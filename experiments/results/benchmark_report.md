# Benchmark Results

- **Target:** `http://127.0.0.1:8000`
- **Image:** `synthetic_2048x2048.jpg` (1789.3 KB)
- **Runs per config:** 5

## 1. Parallel Speedup & Amdahl's Law

### Harris Corner (Fast Path) (fitted $\alpha = 0.8639$, $S_\infty = 7.349\times$)

| Chunks ($p$) | Mean Time (s) | Std Dev (s) | Speedup ($S_p$) | Efficiency ($E_p$) | Amdahl Predicted $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.2210 | 0.1112 | 1.000x | 100.0% | 1.000x |
| 2 | 0.6197 | 0.0302 | 1.970x | 98.5% | 1.760x |
| 4 | 0.3849 | 0.0497 | 3.172x | 79.3% | 2.841x |
| 8 | 0.3787 | 0.0312 | 3.224x | 40.3% | 4.097x |

### Canny Edge (2-Phase MapReduce) (fitted $\alpha = 0.8324$, $S_\infty = 5.968\times$)

| Chunks ($p$) | Mean Time (s) | Std Dev (s) | Speedup ($S_p$) | Efficiency ($E_p$) | Amdahl Predicted $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.0249 | 0.0177 | 1.000x | 100.0% | 1.000x |
| 2 | 0.5460 | 0.0199 | 1.877x | 93.8% | 1.713x |
| 4 | 0.3513 | 0.0294 | 2.918x | 72.9% | 2.662x |
| 8 | 0.3372 | 0.0222 | 3.040x | 38.0% | 3.682x |

### 4-Channel ML Stack (/pipeline .npz) (fitted $\alpha = 0.3191$, $S_\infty = 1.469\times$)

| Chunks ($p$) | Mean Time (s) | Std Dev (s) | Speedup ($S_p$) | Efficiency ($E_p$) | Amdahl Predicted $S_p$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5.1510 | 0.1011 | 1.000x | 100.0% | 1.000x |
| 2 | 4.3219 | 0.0798 | 1.192x | 59.6% | 1.190x |
| 4 | 3.8670 | 0.0242 | 1.332x | 33.3% | 1.315x |
| 8 | 3.7609 | 0.1143 | 1.370x | 17.1% | 1.387x |

## 3. ML Hub Endpoints & Serialization Overhead

| Configuration | Mean Time (s) | Std Dev (s) | Response Size (KB) |
| :--- | :---: | :---: | :---: |
| Fast Path: /process (sobel, jpeg) | 0.1838 | 0.0137 | 1648.0 |
| Fast Path: /process (sobel, npz float32) | 3.9428 | 0.0708 | 8750.6 |
| 2-Phase MapReduce: /process (sobel + z_score) | 3.9502 | 0.0520 | 8825.4 |
| 2-Phase MapReduce: /process (canny, jpeg) | 0.3402 | 0.0158 | 2135.2 |
| 3-Phase MapReduce: /process (canny + z_score) | 0.7627 | 0.0134 | 539.8 |
| Pipeline Sequential: gaussian->sobel (jpeg) | 0.2228 | 0.0188 | 833.5 |
| Pipeline Stack: 4-ch ML Tensor (.npz) | 3.7874 | 0.0461 | 41246.3 |
| Features: /extract-features (combined, npy) | 0.0682 | 0.0112 | 9.2 |
| Features: /extract-features (combined, json) | 0.0828 | 0.0117 | 44.7 |
