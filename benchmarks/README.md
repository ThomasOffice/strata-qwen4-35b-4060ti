# Benchmarks / 实测基准

Measured on a single consumer desktop GPU with Strata CLI `0.2.41` (engine `0.1.93`) on Linux (Fedora 45, NVIDIA driver 620.85.02, CUDA 13.5).
以下数据来自 **Strata 0.2.41（引擎 0.1.93）** 在本机的真实运行日志。

## Hardware / 测试平台

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Ti 16 GB (Ada Lovelace, `sm_89`) |
| PCIe link | **PCIe 3.0 x8** (8.0 GT/s, measured link ~**6.1 GB/s**) |
| CPU | Intel Xeon E5-2698B v3 @ 2.00 GHz (16 cores / 32 threads, Haswell-EP, AVX2) |
| RAM | 62.7 GiB DDR3 + 8 GiB swap |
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
| 32,033 (latest verify, `reasoning_budget_tokens=200`) | 0 | 8.36 s | **3,833.3 tok/s** | 500 | 4.00 s | **125.0 tok/s** (answer content 531 chars) |
| 31,423 | 0 | 8.90 s | **3,530.4 tok/s** | 224 | 1.93 s | **116.2 tok/s** |
| 40 | 36 | 32 ms | — | 400 | 3.13 s | **128.0 tok/s** |
| 40 | 0 | 0.20 s | — | 400 | 3.26 s | **122.6 tok/s** |

## Why is expert caching effective here? / 专家缓存为什么有效

- Out of **10,240 routed experts** per token step across the 40 layers, **4,857 (~47.4%)** stay in VRAM.
- With the pre-computed routing frequency profile (`profiles/expert-profile-40x256.bin`), VRAM is pre-populated in **1.6 seconds** (~6.0 GB/s initial upload, one-time pinned-memory read).
- Steady-state decode expert-cache hit rate is typically **85%–95%** (median across all logged windows: **92.4%**). Missed experts are computed by concurrent CPU workers (`CpuMoeMissPool`, calibrated to the 6.1 GB/s PCIe link) or streamed over PCIe.
- Context KV growth borrows VRAM slots elastically from the expert cache (e.g., growing KV to 32K cells borrows 85 slots and moves those cold experts out without reloading the model).

## Tuning A/B & ABBA Experiments / 调优对照实验

Methodology / 方法说明: engine-restart arms are run in strict **ABBA** order after a discarded warm-up pass; within each run, 4 workloads (Chinese prose, Python code, JSON output, repetitive code-edit refactor) are interleaved over 5 rounds and round 1 is dropped. Metrics below are engine-reported decode tok/s (`timings.predicted_per_second`).

Single- and cross-restart runs on a desktop that is also used for browsing have a large **carryover/warm-up drift**: identical `--ple-io mmap` runs measured back-to-back moved from **107.3 → 130.9 tok/s (+21.9%)** purely from OS page-cache warming, CPU/GPU clock ramping and desktop VRAM shifts (expert slots drifted 4,420–4,775). That is why we only adopt candidates that clear an interleaved ABBA baseline.

### 1. VRAM reserve (`--vram-reserve-mib`)

| Reserve (MiB) | Expert slots | VRAM free after load | `nvidia-smi` free idle serving / after 32K | Cold 32K prefill | Decode median range |
|---|---:|---:|---|---:|---|
| 384 (old) | 5,193 | 592 MiB | request-start log: **494 MiB (<512 MiB driver warning)** | 3,427.5 tok/s | 124.1–126.3 |
| 768 | 4,992 | 976 MiB | no <512 MiB warning | 3,698 tok/s | 125.4 |
| **1,024 (adopted)** | **4,857** | **1,232 MiB** | **1,135 MiB / 1,053–1,052 MiB** | **3,701–3,833 tok/s** | 116.7–127.8 (noise band) |
| 1,536 | 4,590 | 1,744 MiB | no <512 MiB warning | 3,694 tok/s | 127.1 |

Note: with desktop apps currently holding ~660–1,030 MiB VRAM, `--expert-cache auto` gives 4,764–4,775 slots instead of 4,857; free VRAM outside the model still stays ≥1,050 MiB. `--kv-grow` borrows K/V cells from expert slots and returns them when sessions shrink (at 32K cells K/V takes only **0.35 GiB ≈ 85 slots**; full 262,144 cells is **2.58 GiB** total).

### 2. DFlash2 window & confidence (ABBA, reserve 1024)

| Workload | Base `spec 8 / conf 0.4` (p10–p90) | `spec 6 / conf 0.35` median | Δ median / Δ ABBA block | Base `conf 0.4` | `spec 8 / conf 0.7` median | Δ median / Δ ABBA block |
|---|---:|---:|---:|---:|---:|---:|
| Chinese prose | 100.3 (97.7–107.4) | 105.1 | +4.8% / +3.6% (overlapping) | 106.5 | 103.2 | -3.1% / -2.3% |
| Python code | 138.7 (133.9–146.9) | 138.6 | -0.1% / -0.3% | 142.7 | 126.9 | **-11.1% / -10.9%** |
| JSON output | 132.4 (127.5–140.3) | 131.6 | -0.6% / -1.8% | 137.6 | 130.8 | -4.9% / -4.6% |
| Repetitive code edit | 218.8 (202.3–222.6) | 203.2 | **-7.1% / -6.7%** | 222.2 | 220.8 | -0.6% / -1.9% |
| Draft acceptance (engine log) | **70.0–71.1%** | 69.4–69.5% | — | **71.0–71.1%** | **85.5–86.4%** | — |

Key lesson: `conf 0.7` raises acceptance from 71% to **86%** yet is **slower on code by ~11%** (fewer candidate tokens per verify round → shorter average accepted length). Keep `spec 8 / conf 0.4` and the BF16-selector `q4_0.pack`.

### 3. PCIe / CPU expert routing & other decode knobs

| Variant | Decode median tok/s | Verdict |
|---|---:|---|
| Baseline (auto PCIe share + `CpuMoeMissPool` self-calibration, initial `pcie_frac 0.17`) | 125.2–127.8 | Keep |
| `--pcie-frac 0` (explicit; disables link calibration, all misses on CPU pool) | 123.7 / 128.7 / 131.3 / 132.7 across 4 runs | Within run-to-run noise — not adopted |
| `--pcie-frac 0.35` (more traffic over the 6.1 GB/s link) | 110.4 | **-13%, worse** |
| `STRATA_CPU_EXPERTS=0` (disable CPU expert pool) | 67.6 | **-46%, much worse on this CPU/link** |
| `--draft-conf 0.35` / `--draft-conf 0.5` (at spec 8) | 124.0 / 126.2 | Within noise |
| `STRATA_HC_SOA128=1` + `STRATA_GDN_PIPE_T8=1` | 121.0 (mean 125.0) | No gain on this machine (other reports measured +2.7–3.5%) |

### 4. PLE table I/O (`--ple-io`)

| `--ple-io` | Startup log / probe | Cold 4K | Cold 32K | Decode median |
|---|---|---:|---:|---:|
| `mmap` (kept) run 1 (cold page cache) | baseline | 1,553 tok/s | 3,479 tok/s | 107.3 |
| `direct` run 1 | probe: 13,844 rows/s (~57 MB/s 4K random), stall warning | 1,641 tok/s | 3,603 tok/s | 108.7 |
| `ram` run 1 | **mlock failed** (hard `RLIMIT_MEMLOCK` = 8,192 KiB); pre-faulted 13.1 GiB reclaimable pages in 12.4 s | 1,850 tok/s | 3,848 tok/s | 126.8 |
| `ram` run 2 | mlock failed; PLE pre-fault 0.0 s (already in page cache) | 1,721 tok/s | 3,817 tok/s | 127.4 |
| `direct` run 2 | 13,951 rows/s | 1,652 tok/s | 3,765 tok/s | 117.4 |
| `mmap` run 2 (warmed) | same setting as run 1, after warm-up | 1,777 tok/s | **3,865 tok/s** | **130.9** |

Conclusion: on this DRAM-less NVMe (`Colorful CN600 512GB`) and with an 8 MiB memlock limit, plain `mmap` is the right setting once page cache is warm; `direct` is slower on unbuffered 4K random reads and `ram` cannot lock RAM without root raising `RLIMIT_MEMLOCK`.

### 5. Session hydration (disk `SAVE` / `RESTORE` across full server restarts)

Measured via `POST /slots/0?action=save|restore` (`slot_save_path` in the run config). Cold prefill uses greedy `temperature=0` with `reasoning_budget_tokens` so the model finishes thinking and emits an answer.

| Stage | 32K conversation | 100K conversation |
|---|---:|---:|
| Cold prompt read (fresh nonce, `reused=0`) | 31,856 tokens in **8.48 s** (3,757 tok/s); earlier 32,033 in 8.36 s | 99,459 tokens in **25.82 s** (3,853 tok/s) |
| `SAVE` time / file size / tokens saved | **0.67 s** / 493 MiB / 32,462 tokens | **1.04 s** / 1,253.6 MiB / 99,771 tokens |
| Fresh server process `RESTORE` time | **0.67 s** (`restore_ms` 673.6) | **1.65 s** (`restore_ms` 1653.2) |
| First follow-up after restore (exact prefix incl. `thinking` blocks) | `31,880 = 31,859 reused + 21 read in 313 ms`; whole turn (500 out) **4.53 s** | — |

Behavior with clients that drop `reasoning_content` / `thinking` blocks after a server restart: Strata's `recent_reasoning` map lives in server RAM and is empty after restart, and the session file holds **1 checkpoint at the end of the saved live sequence**. The first request after such a restore gets `0 reused` (one normal full prefill, e.g. 26 s at 100K); the next request already reuses the rebuilt prompt cache (e.g. `99,635 = 99,618 reused + 17 read in 65 ms`). `--prompt-cache-spread` was tested and did **not** change that post-restore behavior.

### 6. GPU overclock (`oc/nvidia-oc`, ABBA)

Persistent overclock applied by `oc/nvidia-oc` (NVML via ctypes, no X needed): **core +150 MHz, memory +3500 MT/s, power limit 182 W**.

Methodology / 方法说明:

- **A** = factory (`CORE_OFFSET=0`, `MEM_OFFSET=0`, `POWER_LIMIT=165`); **B** = adopted (`+150 / +3500 / 182 W`).
- **One engine process for the whole experiment** — the overclock is switched *live* between arms with `nvidia-oc apply`, so page cache, expert slots and thermal state are shared across arms instead of restarting per arm. 5 s settle before each arm.
- 1 discarded warm-up arm + **3 rounds of ABBA (A B B A) = 12 arms**, 4 requests per arm (Chinese prose, Python code, JSON output, code-edit refactor), each a 400-token generation. Every prompt carries a unique per-arm prefix so prefill stays cold (`cached_tokens = 0` in all 48 rows).
- Metrics are engine-reported (`timings.predicted_per_second` for decode, `timings.prompt_per_second` for prefill). Raw rows: [`oc-abba.csv`](oc-abba.csv).
- The workload prompt texts are a synthetic set written for this test, **not** the requests behind `requests.csv`, so absolute tok/s here are not comparable to the main Results table above.

| Workload / 负载 | A factory median | B overclock median | Δ |
|---|---:|---:|---:|
| Chinese prose | 76.9 | 83.8 | **+9.0%** |
| Python code | 97.5 | 120.0 | **+23.0%** |
| JSON output | 118.5 | 141.7 | **+19.5%** |
| Repetitive code edit | 106.8 | 118.2 | **+10.7%** |
| **All requests (n=24 vs 24)** | **100.7** (mean 96.5) | **118.2** (mean 112.7) | **+17.4%** (mean +16.8%) |
| Prefill median | 171.3 tok/s | 177.8 tok/s | +3.8% |
| Draft acceptance | 62.9% | 62.7% | unchanged |

Per-round paired deltas (mean of the two arm medians per config): **+16.6% / +32.1% / +13.5%** — positive in all three rounds. Mann-Whitney U on all 48 decode values (24 vs 24): **p = 0.0106** (two-sided).

Measured clocks while serving (sampled every 2 s per arm):

| | Core avg / peak | Memory | Power peak | Max temp |
|---|---|---|---|---|
| A factory | 2,804 / 2,835 MHz | 8,751 MHz | 117–120 W | 57 °C |
| B overclock | 2,935 / 2,985 MHz | 10,501 MHz | 131–135 W | 57 °C |

Why decode gains +17% but prefill only +4%: the **memory clock rose 20.0%** (8,751 → 10,501 MHz) while the **core rose 4.7%** (2,804 → 2,935 MHz). Decode is bandwidth-bound (expert-cache streaming plus int8 KV reads), prefill is compute-bound (W8A8 INT8 tensor-core GEMM), so each tracks its own bottleneck.

Caveats / 注意事项:

- One stock arm (`r2A5`) collapsed to 70.7 tok/s median with all four requests low — most likely desktop interference; the +17.4% figure **includes** it, and dropping it would raise the stock median to 106.4 (+13.9%).
- Ordering is not perfectly separated: the two best stock arms (109.2 / 109.7) beat the weakest overclock arm (100.2). Treat +17% as the central estimate, not a floor.
- Stability (not speed) is what constrained the settings — see the notes in [`../oc/nvidia-oc.conf`](../oc/nvidia-oc.conf): core ≥ +165 MHz silently corrupts INT8 kernels (0.27–2.4% of iterations), memory ≥ +4000 MT/s corrupts GEMM results outright, and +5000 MT/s locks the GPU hard enough to need a reboot.

## Files / 数据文件

- `requests.csv` — per-request numeric metrics only (token counts, timings, tok/s, draft acceptance). No prompts, no timestamps, no file paths.
- `sample-metrics.txt` — sanitized plain-text excerpt of the timing lines from the original server log.
- `tuning-ab.csv` — numeric summaries of the tuning A/B, ABBA, VRAM-reserve and PLE-I/O variants documented above.
- `oc-abba.csv` — 48 raw rows (12 arms x 4 workloads) of the GPU-overclock ABBA in section 6: per-request token counts, prefill/decode timings and tok/s, draft acceptance, plus the GPU clocks, power and temperature sampled during that arm.
