# Uncached End-to-End GPU Latency Benchmark (NVIDIA GTX 1060 6GB)

Median wall-clock latency in milliseconds per sample (15 runs after 3 warmup runs; includes parsing + tokenization + batched GPU inference).

| Model | Input | SAVE Spans | Raw (ms) | Sliding-Win (ms) | SAVE (ms) | SAVE+ (ms) | SAVE p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `piguard` | `1row_json` | 1 | 28.9 | 28.7 | **26.0** | 25.9 | 26.1 |
| `piguard` | `30row_csv` | 36 | 102.0 | 186.1 | **145.3** | 248.4 | 146.2 |
| `prompt-guard-2-86m` | `1row_json` | 1 | 32.6 | 32.8 | **33.6** | 33.6 | 33.9 |
| `prompt-guard-2-86m` | `30row_csv` | 36 | 102.7 | 219.8 | **152.3** | 276.3 | 153.5 |
| `pangolin-base` | `1row_json` | 1 | 19.9 | 19.0 | **18.9** | 20.2 | 20.9 |
| `pangolin-base` | `30row_csv` | 36 | 90.7 | 160.2 | **94.0** | 173.3 | 95.8 |
| `sentinel` | `1row_json` | 1 | 24.9 | 25.4 | **23.7** | 23.7 | 26.4 |
| `sentinel` | `30row_csv` | 36 | 211.2 | 401.9 | **223.2** | 415.8 | 244.6 |
