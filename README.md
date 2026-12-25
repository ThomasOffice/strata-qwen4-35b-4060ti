# strata-qwen4-35b-4060ti

[中文说明 (README.zh-CN.md)](README.zh-CN.md)

Run **Qwen4-35B-A3B** (35B MoE, ~3B active) on a **16 GB GPU over slow PCIe 3.0 x8** at **~120 tok/s decode** with [Strata](https://github.com/Niko1221/Strata) `q4_lite` + **DFlash2** speculative decoding + a pre-filled **hot-expert VRAM cache**.

> This repo is a ready-to-use run profile, launch scripts, desktop launcher, and real benchmark data. It does **not** host model weights — see [docs/model-preparation.md](docs/model-preparation.md) to build the local files.

## Highlights

- **~120 tok/s decode** on a 16 GB card (median **121.5 tok/s** over 17 fixed 400-token generations, peak **133.2 tok/s**).
- **~3,706 tok/s prefill** on 32K-token prompts (31,938 tokens read in **8.6 s**).
- **Works on slow PCIe**: GPU runs at **PCIe 3.0 x8 (~6.1 GB/s)** on a 2014-era Xeon E5-2698B v3 (16C/32T, DDR4) — no PCIe 4.0/5.0, no DDR5 needed.
- **Hot-expert VRAM cache**: 4,857 of 10,240 experts stay in VRAM (~9.0 GiB), pre-filled from an included 81 KB routing profile in 1.6 s, achieving **85–95% hit rate** during decode.
- **Elastic 256K context**: `int8` KV cache that grows on demand and borrows VRAM slots from the expert cache (`--kv-grow`).
- OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) compatible HTTP server, with optional vision support.

## Measured Performance

Tested with Strata CLI `0.2.41` / engine `0.1.93` on Fedora Linux 45:

| Hardware | Spec |
|---|---|
| GPU | RTX 4060 Ti 16 GB (`sm_89`, Ada Lovelace) |
| PCIe link | PCIe 3.0 x8 (measured ~6.1 GB/s) |
| CPU | Xeon E5-2698B v3 @ 2.0 GHz (AVX2 only, Haswell-EP) |
| RAM | 62.7 GiB DDR4 |

| Workload | Runs | Mean Decode | Median Decode | Peak Prefill | Draft Acceptance |
|---|---:|---:|---:|---:|---:|
| 400-token generations | 17 | **119.4 tok/s** | **121.5 tok/s** | — | 66.2% |
| Sustained chat (>=100 out, <=2K in) | 19 | **115.8 tok/s** | **117.6 tok/s** | — | 65.1% |
| Long context (>=20K input) | 4 | **94.6 tok/s** | **92.5 tok/s** | **3,706 tok/s** | 63.8% |

Full data (all 70 logged requests, numeric-only CSV) and sanitized logs are in [`benchmarks/`](benchmarks/README.md).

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
├── scripts/
│   ├── start.sh                   # Generalized server launcher (resolves paths safely)
│   └── install-desktop.sh         # Installs GNOME .desktop launcher + icon into ~/.local/share
└── desktop/                       # Reference .desktop template
```

## Quickstart

### 1. Prerequisites

- Linux (tested on Fedora 45; other distros should work with NVIDIA CUDA driver support).
- [Strata](https://github.com/Niko1221/Strata) installed (`strata` CLI on `PATH` or `~/.local/bin/strata`), with the `strata-q4-lite` component installed. Verify with:
  ```bash
  strata --version
  strata components
  ```
- Python 3 (used only to resolve JSON placeholders in `start.sh`).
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

## Tuning Tips

- **VRAM OOM on desktop?** Increase `--vram-reserve-mib` from `1024` to `1536` or `2048` in `config/strata-qwen4.example.json`, or close browser GPU tabs before starting. The profile uses `--expert-cache auto`, so a smaller VRAM reserve will automatically shrink the expert cache.
- **Too slow on 8 GB cards?** This profile is tuned for 16 GB. For <=12 GB, reduce `--max-context` to `32768` and consider the `--q4_0-selector` DFlash2 pack variant to save ~174 MiB.
- **Chinese prompt drafting**: If draft acceptance is low in Chinese, extend `draft_vocab.bin` with CJK tokens using Strata's `tools/draft_vocab.py --add cjk` (see `docs/model-preparation.md`).
- **Context length**: Default is `262,144` (`262K`) with `int8` KV. KV cache starts small in VRAM and grows elastically. Raising it higher on 16 GB will eat into the expert cache and lower decode speed.

## A Note on Engine Choice (Strata vs. Seppia / others)

On 24 GB cards (RTX 3090/4090) where the whole model fits in VRAM, engines like Seppia with NVFP4 and hybrid DFlash2+Suffix can hit 500–800+ tok/s. On a **16 GB card over PCIe 3.0 x8**, model spilling over the PCIe link dominates. In our setup Strata's profile-driven expert cache plus PCIe-aware CPU miss pool reaches ~120 tok/s sustained decode on commodity DDR4 hardware. Always benchmark with your own workload and context lengths.

## License & Credits

- Scripts, config templates, and documentation: **MIT** (see [LICENSE](LICENSE)). Model weights and engines are **not** covered by this license.
- Built on top of **[Strata](https://github.com/Niko1221/Strata)**.
- Drafter: **DFlash2** for Qwen4-35B-A3B (fetched/packed by Strata's tooling).
- Base model: **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** by Qwen, using **[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)** (`AD-Q4_K_M`, Apache-2.0).
