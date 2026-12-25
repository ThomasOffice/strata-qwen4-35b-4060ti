# Model Preparation / 模型文件准备

This repository intentionally does **not** host any model weights (GitHub's 100 MB file limit and upstream model licenses apply). The repository contains only the run profile, tuning parameters, launch scripts, and a tiny expert-routing frequency table (`profiles/expert-profile-40x256.bin`, 81 KB).

本仓库不上传模型权重，只提供运行配置、启动脚本和 81 KB 的专家路由频率画像。下面说明各文件的作用和生成方法。

## Directory Layout / 目标目录结构

Your local model folder (`MODEL_DIR`) should look like this:

```
MODEL_DIR/                          # e.g. ~/LLMs/Qwen4-35B-A3B
├── trunk40.gguf                    # ~22 GB (at Q4_K_M): 40-layer trunk, Strata qwen4exp layout
├── <name>-00002-of-00002.gguf       # ~14 GB: original GGUF shard 2 (provides the PLE / Engram table via --ple-gguf)
├── pack/                           # ~751 MB metadata + tokenizer (plus dense.bin inside pack is ~776 MB)
│   ├── dense.bin                   # dense non-expert tensors read by Strata's pack loader
│   ├── index.txt                   # tensor index
│   ├── native_experts.txt          # byte offsets of experts in trunk40.gguf
│   └── tokenizer/                  # tokenizer files for the server
├── mtp-rt-blk40/                   # (optional) 881 MB native MTP runtime, only used as fallback
└── mmproj-BF16.gguf                # (optional) ~861 MB vision projector

DRAFT_DIR/                          # default: sibling folder named dflash2/
├── qwen4-35b-a3b-dflash2.q4_0.pack # ~387 MB Q4_0 DFlash2 drafter runtime
└── draft_vocab.bin                 # draft-head token subset (int32 ids)
```

---

## 1. Base Model Weights / 基础模型权重

You need a Q4_K_M GGUF of a Qwen4-35B-A3B checkpoint (official or a fine-tune):

- This setup was originally built with a local **Qwen4-35B-A3B-Uncensored** GGUF (`Qwen4-35B-A3B-Uncensored-AD-Q4_K_M`).
  - **TODO (upstream source link)**: The original Hugging Face repository for the specific uncensored GGUF used on the author's machine was not recorded. If you know it, open an issue or PR to add the link. Any standard Q4_K_M GGUF of `Qwen/Qwen4-35B-A3B` works with the exact same commands.
- For a stock official run, use Unsloth's dynamic GGUF or the official `ggml-org` / Qwen GGUF. For a 16 GB card + 32–64 GB RAM, Q4_K_M or `UD-IQ4_XS` are good trade-offs.

> **License & safety notice**: Fine-tuned "uncensored" models are third-party derivative weights. Respect both Qwen's model license and the derivative author's terms. You are responsible for the outputs.

## 2. Build `trunk40.gguf` (`qwen4_split_gguf.py`)

Published Qwen4 GGUF files have 41 blocks (`block_count` 41: 40 trunk layers + 1 in-file MTP block `blk.40`) and merged tensors (`attn_qkv_gate`, etc.) in llama.cpp layout. Strata's `qwen4exp` layout wants the 40 trunk layers alone with tensors unmerged.

Use Strata's bundled tool `tools/qwen4_split_gguf.py` (inside Strata's installation directory — find it with `strata components` or under `~/.local/share/strata/terminal/current/tools/`):

```bash
STRATA_TOOLS="$HOME/.local/share/strata/terminal/current/tools"

python3 "$STRATA_TOOLS/qwen4_split_gguf.py" \
  --gguf /path/to/model-00001-of-00002.gguf \
  --out  "$MODEL_DIR/trunk40.gguf"
```

Notes:
- The split is **byte-exact slicing** of quantized rows — no re-quantization or quality loss.
- The MTP block (`blk.40`) and the per-layer token embedding (PLE/Engram table) are omitted from `trunk40.gguf`. That is why `--ple-gguf` in the config still points to the **original GGUF shard 2** (`--ple-io mmap`) so the PLE table is read directly from disk via mmap.
- `--ple-gguf` does **not** have to be shard 2 if your download is a single GGUF — point it to any file where the PLE tensor is present, and set `PLE_SHARD=<filename>` for `scripts/start.sh`.

## 3. Build `pack/` (`strata_pack.py`)

Build the Strata runtime pack from `trunk40.gguf`. For Qwen4-35B-A3B, pass `--layers 40` (the tool's default is 48 for other model families):

```bash
python3 "$STRATA_TOOLS/strata_pack.py" build \
  --gguf "$MODEL_DIR/trunk40.gguf" \
  --out  "$MODEL_DIR/pack" \
  --layers 40
```

Verify the pack:

```bash
python3 "$STRATA_TOOLS/strata_pack.py" verify "$MODEL_DIR/pack"
```

This also writes `native_experts.txt`, which records the absolute byte offsets of every expert in `trunk40.gguf` — that is how the engine reads uncached experts directly without loading a 36 GB monolithic GGUF.

## 4. Fetch & Pack the DFlash2 Drafter (`DRAFT_DIR`)

Strata has a built-in command to download and pack the pinned DFlash2 drafter for a model:

```bash
# Preview what would be downloaded:
strata drafting plan --family qwen --model Qwen4-35B-A3B --mode dflash2

# Fetch & pack into a specific data folder:
strata drafting fetch \
  --data-dir "$DRAFT_DIR" \
  --family qwen \
  --model Qwen4-35B-A3B \
  --mode dflash2
```

Alternatively, pack a manually downloaded DFlash2 `model.safetensors` from its Hugging Face repo (e.g. the `Qwen4-35B-A3B-DFlash2` release referenced by Strata's feed) with:

```bash
# Recommended on 16 GB GPUs: Q4_0 matrices, BF16 selector codebooks
# (the --q4_0-selector variant saves ~174 MiB but costs ~4.2 pp draft acceptance)
python3 "$STRATA_TOOLS/dflash2_pack.py" \
  model.safetensors config.json \
  "$DRAFT_DIR/qwen4-35b-a3b-dflash2.q4_0.pack" \
  --q4_0

# Optional: generate a draft vocabulary subset with CJK support (important for Chinese prompts!)
python3 "$STRATA_TOOLS/draft_vocab.py" \
  --gguf /path/to/model-00001-of-00002.gguf \
  --add cjk \
  --out "$DRAFT_DIR/draft_vocab.bin"
```

> **Tip on Chinese performance**: The stock draft vocabulary was built mainly from English and code. Running `draft_vocab.py --add cjk` adds Han/CJK tokens to `draft_vocab.bin` so Chinese text drafts well.

## 5. Optional: Native MTP Runtime (`mtp-rt-blk40/`)

The run profile also lists `mtp-rt-blk40` as a fallback MTP layer, **but pure DFlash2 runs do not load MTP** (server log: `DFlash2 drafter on ... no MTP layer is loaded`). `scripts/start.sh` automatically omits this section if `mtp-rt-blk40/` does not exist.

If you want to build it anyway from Qwen's official MTP sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`):

```bash
python3 "$STRATA_TOOLS/mtp_qwen4_rt.py" \
  --gguf /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --out  "$MODEL_DIR/mtp-rt-blk40" \
  --experts q8_0
```

## 6. Expert Routing Profile (`profiles/expert-profile-40x256.bin`)

We include our pre-built 81 KB frequency profile (`--expert-profile`), which tells the engine which of the 256 experts per layer (40 layers x 256 = 10,240 experts) are most frequently used so it can fill VRAM slots with them before the first request arrives.

You can also record a profile from **your own** usage with the engine's built-in flag:

```bash
# Add to your run config "args" to write a new profile after serving:
"--expert-profile-save", "/path/to/my-expert-profile.bin"
```

Our bundled profile works out of the box for general chat, code, and agent workloads.

## 7. Strata Component Check

The run profile uses `"exe": "component:strata-q4-lite"`. Verify your Strata installation has this component (or adjust `exe` in `config/strata-qwen4.example.json` to the component name on your machine):

```bash
strata --version
strata components
```
