# Benchmarks / 实测基准

Measured on a single consumer desktop GPU with Strata CLI `0.2.41` (engine `0.1.93`) on Linux (Fedora 45, NVIDIA driver 620.85.02, CUDA 13.5).
以下数据来自 **Strata 0.2.41（引擎 0.1.93）** 在本机的真实运行日志。

## Hardware / 测试平台

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Ti 16 GB (Ada Lovelace, `sm_89`) |
| PCIe link | **PCIe 3.0 x8** (8.0 GT/s, measured link ~**6.1 GB/s**) |
| CPU | Intel Xeon E5-2698B v3 @ 2.00 GHz (16 cores / 32 threads, Haswell-EP, AVX2) |
| RAM | 62.7 GiB DDR4 + 8 GiB swap |
| OS | Fedora Linux 45 (x86_64) |

## Model & Runtime Configuration / 模型与运行参数

- Model layout: Qwen4-35B-A3B fine-tune split into `trunk40.gguf` (40 trunk layers, Strata `qwen4exp` layout) + original GGUF shard 2 for the PLE (Engram) table, plus a Q4-lite pack (`pack/`) built from 40 expert layers.
- Expert cache: `--expert-cache auto` -> **4,857 expert slots (9.04 GiB VRAM)** resident out of **10,240** total experts (47.4% of experts resident in VRAM).
- Drafting: **DFlash2** Q4_0 pack with `--spec 8 --draft-conf 0.4 --draft-tap block-input` and a custom draft vocabulary (`draft_vocab.bin`).
- KV cache: `int8`, elastic (`--kv-grow`), max context `262,144` tokens, `--vram-reserve-mib 1024`.
- Prefill: `auto:16384` with W8A8 INT8 tensor-core GEMM, fused INT8 prompt expert kernels, and CPU expert share over PCIe.

## Results / 性能汇总

Data aggregated from **70 logged requests** (`requests.csv`). All numbers are single-stream server timings (excluding model load).

基于 **70 条真实请求** 汇总（完整数值见 `requests.csv`，所有请求均无多并发干扰）。

| Workload / 负载场景 | Runs | Decode mean / 平均解码 | Decode median / 中位解码 | Decode range / 区间 | Prefill / 预填充 | Draft accept / 草稿接受率 |
|---|---:|---:|---:|---:|---:|---:|
| **400-token generations** / 400-token 定长生成 | 17 | **119.4 tok/s** | **121.5 tok/s** | 99.7–133.2 tok/s | — | 66.2% |
| **Sustained chat (>=100 out, <=2K in)** / 常规对话 | 19 | **115.8 tok/s** | **117.6 tok/s** | 83.0–133.2 tok/s | ~162 tok/s* | 65.1% |
| **Long context (>=20K input)** / 20K+ 长上下文 | 4 | **94.6 tok/s** | **92.5 tok/s** | 77.3–116.2 tok/s | **mean 2,724, peak 3,706 tok/s** | 63.8% |

\* Short prompts of 40–180 tokens spend a large fraction of time in fixed per-chunk overhead (~200–550 ms); long prompts reach much higher prefill throughput.

### Notable single runs / 代表性单次请求

| Prompt tokens | Reused | Prefill time | Prefill speed | Output tokens | Decode time | Decode speed |
|---:|---:|---:|---:|---:|---:|---:|
| 31,938 | 0 | 8.62 s | **3,706.0 tok/s** | 300 | 2.83 s | **106.0 tok/s** |
| 31,423 | 0 | 8.90 s | **3,530.4 tok/s** | 224 | 1.93 s | **116.2 tok/s** |
| 40 | 36 | 32 ms | — | 400 | 3.13 s | **128.0 tok/s** |
| 40 | 0 | 0.20 s | — | 400 | 3.26 s | **122.6 tok/s** |

## Why is expert caching effective here? / 专家缓存为什么有效

- Out of **10,240 routed experts** per token step across the 40 layers, **4,857 (~47.4%)** stay in VRAM.
- With the pre-computed routing frequency profile (`profiles/expert-profile-40x256.bin`), VRAM is pre-populated in **1.6 seconds** (~6.0 GB/s initial upload, one-time pinned-memory read).
- Steady-state decode expert-cache hit rate is typically **85%–95%** (median across all logged windows: **92.4%**). Missed experts are computed by concurrent CPU workers (`CpuMoeMissPool`, calibrated to the 6.1 GB/s PCIe link) or streamed over PCIe.
- Context KV growth borrows VRAM slots elastically from the expert cache (e.g., growing KV to 32K cells borrows 85 slots and moves those cold experts out without reloading the model).

## Files / 数据文件

- `requests.csv` — per-request numeric metrics only (token counts, timings, tok/s, draft acceptance). No prompts, no timestamps, no file paths.
- `sample-metrics.txt` — sanitized plain-text excerpt of the timing lines from the original server log.
