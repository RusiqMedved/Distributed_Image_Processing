# Benchmark Results

- **Target:** `http://127.0.0.1:8000`
- **Image:** `synthetic_2048x2048.jpg` (1789.3 KB)
- **Runs per config:** 5

## 2. Load Balancer Strategy Comparison

| Strategy | Total Wall Time (s) | Throughput (req/s) | Mean Latency (s) | P95 Latency (s) | Errors | Worker Chunk Distribution |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `round_robin` | 59.263 | 0.54 | 7.049 | 8.520 | 0 | worker1=32, worker2=32, worker3=32, worker4=32 |
| `least_connections` | 15.276 | 2.10 | 1.574 | 5.293 | 0 | worker1=40, worker2=40, worker3=39, worker4=9 |
| `weighted` | 6.960 | 4.60 | 0.840 | 1.018 | 0 | worker1=42, worker2=43, worker3=43, worker4=0 |
