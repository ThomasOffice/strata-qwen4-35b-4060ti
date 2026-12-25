# strata-qwen4-35b-4060ti

[中文说明 (README.zh-CN.md)](README.zh-CN.md)

Run **Qwen4-35B-A3B** (35B MoE, ~3B active) on a **16 GB GPU over slow PCIe 3.0 x8** at **~120 tok/s decode** with [Strata](https://github.com/Niko1221/Strata) `q4_lite` + **DFlash2** speculative decoding + a pre-filled **hot-expert VRAM cache**.

> This repo is a ready-to-use run profile, launch scripts, desktop launcher, and real benchmark data. It does **not** host model weights — see [docs/model-preparation.md](docs/model-preparation.md) to build the local files.

## Highlights

- **~120 tok/s decode** on a 16 GB card (median **121.5 tok/s** over 17 fixed 400-token generations, peak **133.2 tok/s**; warmed ABBA runs reach **~140 tok/s** median overall).
- **~3,706–3,833 tok/s prefill** on cold 32K-token prompts (32,033 tokens read from scratch in **8.36 s**).
- **Works on slow PCIe**: GPU runs at **PCIe 3.0 x8 (~6.1 GB/s)** on a 2014-era Xeon E5-2698B v3 (16C/32T, DDR3) — no PCIe 4.0/5.0, no DDR4/DDR5 needed.
- **Hot-expert VRAM cache + real desktop headroom**: ~4,760–4,857 of 10,240 experts stay in VRAM (~9.0 GiB), pre-filled from an included 81 KB routing profile in 1.6 s, achieving **85–95% hit rate** during decode. `--vram-reserve-mib 1024` keeps **>1 GiB VRAM free** for desktop apps (measured 1,135 MiB free while serving idle and ~1,052 MiB after a 32K prompt), avoiding the driver's <512 MiB paging cliff.
- **Elastic 256K context**: `int8` KV cache that grows on demand and borrows VRAM slots from the expert cache (`--kv-grow`).
- **Disk session hydration**: save a long conversation to disk in ~1 s and restore it into a fresh server process in ~0.7–1.6 s (instead of a 8.5–26 s cold prefill), via `slot_save_path` + `scripts/qwen4-session.sh`.
- OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) compatible HTTP server, with vision input enabled (picture reader runs on CPU so it does not eat expert-cache VRAM).

## Measured Performance

Tested with Strata CLI `0.2.41` / engine `0.1.93` on Fedora Linux 45:

| Hardware | Spec |
|---|---|
| GPU | RTX 4060 Ti 16 GB (`sm_89`, Ada Lovelace) |
| PCIe link | PCIe 3.0 x8 (measured ~6.1 GB/s) |
| CPU | Xeon E5-2698B v3 @ 2.0 GHz (AVX2 only, Haswell-EP) |
| RAM | 62.7 GiB DDR3 |

| Workload | Runs | Mean Decode | Median Decode | Peak Prefill | Draft Acceptance |
|---|---:|---:|---:|---:|---:|
| 400-token generations | 17 | **119.4 tok/s** | **121.5 tok/s** | — | 66.2% |
| Sustained chat (>=100 out, <=2K in) | 19 | **115.8 tok/s** | **117.6 tok/s** | — | 65.1% |
| Long context (>=20K input) | 4 | **94.6 tok/s** | **92.5 tok/s** | **3,706 tok/s** | 63.8% |

Latest verification with the committed profile: a cold 32,033-token prompt was read in **8.36 s (3,833.3 tok/s)** with **125.0 tok/s** decode on the follow-up answer. Full data (all 70 logged requests, numeric-only CSV), sanitized logs, and the **ABBA tuning A/B tables** (VRAM reserve, draft window/confidence, PCIe share, PLE I/O, session save/restore) are in [`benchmarks/`](benchmarks/README.md).

## Why this works on 16 GB VRAM + PCIe 3.0

1. **Split trunk + mmap PLE**: The 40-layer trunk (`trunk40.gguf`, ~22 GB at Q4_K_M) is separated from the large per-layer token embedding / PLE table, which stays in the original GGUF shard and is read via `mmap` (`--ple-io mmap`).
2. **Expert cache instead of full model residency**: You don't need 23 GB of VRAM like a 4090. `--expert-cache auto` fills ~9 GiB of free VRAM with the most frequently routed experts using `expert-profile-40x256.bin`. Missed experts run on CPU workers (`CpuMoeMissPool`) calibrated to your measured PCIe bandwidth.
3. **DFlash2 with tuned speculation depth**: `--draft-model ... --spec 8 --draft-conf 0.4 --draft-tap block-input` uses a Q4_0 DFlash2 block drafter (without Q4_0-quantized selector codebooks, preserving draft acceptance). Suffix drafting and prompt caching (3 parked prompts + up to 8 GiB conversation cache) make agentic loops very fast.
4. **Fast prefill**: `auto:16384` chunking, W8A8 INT8 tensor-core prefill GEMMs, fused INT8 prompt expert kernels, and automatic CPU expert-share for small/medium chunks on slow PCIe links.

## Repository Layout

```text
.
├── README.md                      # English documentation (this file)
├── README.zh-CN.md                # 中文文档
├── assets/icon.png                # Launcher icon
├── benchmarks/                    # Real benchmark summary, requests.csv, sanitized logs
├── config/
│   └── strata-qwen4.example.json  # Portable run profile template (placeholders only)
├── docs/
│   └── model-preparation.md       # How to generate trunk40.gguf, pack/, DFlash2 pack
├── profiles/
│   └── expert-profile-40x256.bin  # 81 KB expert routing frequency table (40 layers x 256)
├── oc/                            # Optional persistent GPU overclock (nvidia-oc + systemd unit + resume hook)
├── scripts/
│   ├── start.sh                   # Generalized server launcher (resolves paths safely)
│   ├── install-desktop.sh         # Installs GNOME .desktop launcher + icon into ~/.local/share
│   └── qwen4-session.sh           # Save / restore / list / delete disk sessions via HTTP
└── desktop/                       # Reference .desktop template
```

## Quickstart

### 1. Prerequisites

- Linux (tested on Fedora 45; other distros should work with NVIDIA CUDA driver support).
- [Strata](https://github.com/Niko1221/Strata) installed (`strata` CLI on `PATH` or `~/.local/bin/strata`), with the `strata-q4-lite` component installed. Verify with:
  ```bash
  strata --version
  strata components engines
  ```
- Python 3 (used by `start.sh` to resolve JSON placeholders and by `qwen4-session.sh` for HTTP JSON).
- Prepared model directory (see **[docs/model-preparation.md](docs/model-preparation.md)** for exact commands to build `trunk40.gguf`, `pack/`, and the DFlash2 pack):
  - `trunk40.gguf`
  - original GGUF shard containing the PLE table (`*-00002-of-00002.gguf` by default, override with `PLE_SHARD`)
  - `pack/`
  - DFlash2 pack folder (`DRAFT_DIR/qwen4-35b-a3b-dflash2.q4_0.pack` and `draft_vocab.bin`)
  - Optional vision projector (`*mmproj*.gguf`)

### 2. Run

```bash
git clone https://github.com/ThomasOffice/strata-qwen4-35b-4060ti.git
cd strata-qwen4-35b-4060ti
chmod +x scripts/*.sh

MODEL_DIR=/path/to/model DRAFT_DIR=/path/to/dflash2 ./scripts/start.sh 8080
```

Server endpoints once running:
- OpenAI-compatible: `http://127.0.0.1:8080/v1`
- Anthropic-compatible: `http://127.0.0.1:8080/v1/messages`
- Web UI: `http://127.0.0.1:8080/`

### 3. Optional: Desktop Launcher Icon

```bash
# Bake your MODEL_DIR (and optional DRAFT_DIR) into a clickable desktop icon:
./scripts/install-desktop.sh /path/to/model /path/to/dflash2
```

Then search for **"启动 Qwen4-35B-A3B (Strata)"** or **"Start Qwen4-35B-A3B (Strata)"** in your application launcher.

## Disk Session Hydration (Save / Restore Long Conversations)

The profile enables Strata's native session files (`"slot_save_path": "sessions"`, resolved against `cwd` = `MODEL_DIR`, so files land in `MODEL_DIR/sessions/`). Zero overhead unless you call `save`/`restore`. Session files are **not** model weights (~0.5 GB per 32K tokens of conversation; server reports ~1.2 GB per 63K-token conversation).

| Stage | 32K conversation | 100K conversation |
|---|---:|---:|
| Cold prompt read (`reused=0`) | **~8.4–8.5 s** | **~25.8 s** |
| Save to disk | **~0.38–0.67 s** | **~1.04 s** |
| Restore into a fresh server process | **~0.67 s** | **~1.5–1.65 s** |
| First follow-up right after restore (exact prefix incl. thinking blocks) | 31,859 of 31,880 tokens reused (21 read in 0.31 s) | — |

Using the helper script (replace `PORT` with your server port if not `8080`):

```bash
# Model must be running via scripts/start.sh
./scripts/qwen4-session.sh save myproject 8080      # save current live conversation
./scripts/qwen4-session.sh list                     # list saved .bin files (set MODEL_DIR for path lookup)
./scripts/qwen4-session.sh restore myproject 8080   # works across full server restarts
./scripts/qwen4-session.sh delete myproject         # delete a saved file
```

Or plain HTTP: `POST /slots/0?action=save` with body `{"filename":"myproject.bin"}` (and `action=restore`).

**Two caveats you must know (measured on engine 0.1.93):**
1. **Continue from the saved tail.** Only **one checkpoint** — the end of the live sequence at save time — is stored in the file. Ask your next question directly on top of that saved conversation tail. Rewinding to an earlier prompt prefix or branching after many parked forks can miss the checkpoint (see upstream issue #10451) and trigger a full re-read.
2. **Thinking blocks after a server restart.** Strata remembers assistant reasoning for clients that omit `reasoning_content` using an **in-memory map that is cleared on server restart**. After a cross-restart restore:
   - Clients that send reasoning back (**Anthropic `/v1/messages` with `thinking` blocks**, or OpenAI clients that preserve `reasoning_content`) match the saved token prefix exactly and reuse ~99.9% of restored tokens on the very first turn.
   - Clients that strip reasoning get **one full prompt re-read** on that first post-restore turn (e.g. ~26 s at 100K), after which prompt/conversation caching resumes normally (`99,618 reused + 17 read` on the next turn). Restoring does not error in either case.

Also enabled in the profile: `--conversation-cache-min-tokens 2048`, so tiny side questions (~90 tokens) no longer get parked into RAM conversation slots and evict long conversations.

## Tuning Tips

- **VRAM headroom for desktop apps**: `--vram-reserve-mib 1024` was A/B-tested against `384 / 768 / 1536`. The old `384` left only **494 MiB free at request start** (below the engine's 512 MiB driver-paging warning threshold). `1024` costs ~336 expert slots (~6.6% of cache) with **no measurable decode or prefill loss** and keeps >1 GiB free. Need more VRAM for Blender/video tools? Use `1536` (also measured cost-free) or launch those apps **before** starting Strata so `--expert-cache auto` sizes the cache around them.
- **Thinking eats `max_tokens`?** This profile sets `"effort": "high"`, `"thinking": "on"`. With greedy `temperature: 0` and a small `max_tokens` (e.g. 600), long thinking can consume the entire budget and return **empty `content`**. Either use the model card sampling (server default for thinking: `temperature=1.0, top_p=0.95, top_k=20`), raise `max_tokens`, or pass `"reasoning_budget_tokens": 2000` per request (Strata closes thinking cleanly and writes the answer).
- **Draft vocabulary (corrected)**: the `draft_vocab.bin` that Strata's `drafting fetch` ships **is already the CJK subset** (106,299 tokens) — Chinese drafting needs no rebuild. Pure English/code users can optionally switch `--mtp-draft-vocab` to Strata's `draft_vocab_en.bin` (~40.5K tokens; Strata measured +3.1% on English prompts). See `docs/model-preparation.md`.
- **Too slow on 8 GB cards?** This profile is tuned for 16 GB. For <=12 GB, reduce `--max-context` to `32768` and consider the `--q4_0-selector` DFlash2 pack variant to save ~174 MiB.
- **Context length**: Default is `262,144` (256K) with `int8` KV. KV cache starts at 16,384 cells (0.20 GiB) and grows elastically (only 0.35 GiB / ~85 expert slots at 32K cells; 2.58 GiB total at 256K). Raising it higher on 16 GB will eat into the expert cache at very long contexts.

### Tested and deliberately NOT adopted (ABBA A/B on this machine)

Measured with a discarded warm-up pass, interleaved workloads, and ABBA ordering — cross-start drift from cold page cache and desktop load alone reached **+21.9%** on identical configs, so single runs are never trusted. Full tables in [`benchmarks/README.md`](benchmarks/README.md) and `benchmarks/tuning-ab.csv`.

| Candidate | Measured result | Why rejected |
|---|---|---|
| `--draft-conf 0.7` (Control's slot-based step for 3,000–7,500 slots) | Acceptance **71% → 86%**, yet Python code decode **142.7 → 126.9 tok/s (-10.9%)** | Fewer drafted tokens per verify round → lower tokens/round despite higher hit ratio |
| `--spec 6 --draft-conf 0.35` (Control's generic Qwen4 GGUF recipe) | Prose +4.8% (overlapping p10–p90), code -0.1%, **repetitive code edits -6.7%** (218.8 → 203.2) | Window 8 wins on copy/suffix-heavy work on this setup |
| `--pcie-frac 0.35` | Decode **110.4 tok/s** vs **125.2–127.8** baseline | 6.1 GB/s PCIe link cannot feed more missed experts over DMA |
| `STRATA_CPU_EXPERTS=0` | Decode **67.6 tok/s (-46%)** | CPU expert pool is essential for uncached experts on this CPU |
| `--pcie-frac 0` / `--draft-conf 0.35` / `0.5` / `STRATA_HC_SOA128` + `STRATA_GDN_PIPE_T8` | Differences within cross-run noise band | Unproven difference ≠ improvement |
| `--ple-io direct` | Engine probe: 4K random unbuffered read only **~57 MB/s** (13,844 rows/s), stall warning | DRAM-less NVMe (`Colorful CN600`) prefers page cache (`mmap`) |
| `--ple-io ram` | `mlock` of 13.1 GiB fails (hard `RLIMIT_MEMLOCK` = **8 MiB**); falls back to reclaimable pre-faulted pages + 12.4 s slower start | Cannot lock RAM as non-root; warmed `mmap` matches its speed |
| `--kv-resident` KV streaming / `--kv q4_0` 4-bit KV | KV at 32K is only 0.35 GiB (85 slots); `--kv-grow` already returns slots dynamically | No capacity wall to solve, adds PCIe traffic / precision cost |
| `nvidia-oc` core `+200 MHz` (the older default in earlier configs) | INT8 attention kernel produces wrong results in **0.64–2.4%** of iterations; +165 MHz still 0.94%, +175 MHz 0.27–0.38% | Silent compute corruption — surfaces as `CUDA error: an illegal memory access was encountered` or plain wrong output, not as a slowdown |
| `nvidia-oc` memory `+4000` / `+5000 MT/s` | +4000: bf16 GEMM wrong on **every** iteration, 10 GB pattern check fails; +5000: GPU lockup, driver watchdog, reboot required | No usable gain — hardware-level failure |

## Optional: Persistent GPU Overclock (`oc/`)

`oc/` ships a small NVML-based tool (`nvidia-oc`) plus the systemd unit and resume hook that keep it applied across reboots and suspend. It calls NVML directly through ctypes, so it works headless — no X display and no `nvidia-settings` needed.

```bash
sudo bash oc/install.sh              # installs script + unit + resume hook; keeps an existing /etc/nvidia-oc.conf
sudo systemctl start nvidia-oc.service
nvidia-oc status                     # what is actually applied right now
sudo nvidia-oc reset                 # back to factory at any time
```

Adopted settings (`oc/nvidia-oc.conf`): **core +150 MHz, memory +3500 MT/s (18 → 21 Gbps), power limit 182 W**.

Measured on this machine with the ABBA protocol in [`benchmarks/README.md`](benchmarks/README.md) — 12 arms, 48 requests, one engine process, overclock switched live between arms:

| | Factory | Overclock | Δ |
|---|---:|---:|---:|
| Decode median | 100.7 tok/s | 118.2 tok/s | **+17.4%** (Mann-Whitney p = 0.0106) |
| Prefill median | 171.3 tok/s | 177.8 tok/s | +3.8% |
| Draft acceptance | 62.9% | 62.7% | unchanged |

Decode is memory-bandwidth-bound and tracks the memory clock (+20.0%, 8,751 → 10,501 MHz); prefill is compute-bound and tracks the core (+4.7%, 2,804 → 2,935 MHz). Raw rows: [`benchmarks/oc-abba.csv`](benchmarks/oc-abba.csv).

**These settings are stability-limited, not speed-limited.** `oc/nvidia-oc.conf` documents the measured cliffs: core ≥ +165 MHz makes INT8 kernels silently wrong, memory ≥ +4000 MT/s corrupts GEMM results outright, and +5000 MT/s locks the GPU hard enough to need a reboot. That matters here because prefill runs W8A8 INT8 tensor-core GEMM — a silently wrong answer is worse than a crash.

## License & Credits

- Scripts, config templates, and documentation: **MIT** (see [LICENSE](LICENSE)). Model weights and engines are **not** covered by this license.
- Built on top of **[Strata](https://github.com/Niko1221/Strata)**.
- Drafter: **DFlash2** for Qwen4-35B-A3B (fetched/packed by Strata's tooling).
- Base model: **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** by Qwen, using **[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)** (`AD-Q4_K_M`, Apache-2.0).
