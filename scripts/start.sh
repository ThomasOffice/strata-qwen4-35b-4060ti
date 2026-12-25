#!/usr/bin/env bash
# Start Qwen4-35B-A3B on Strata with DFlash2 speculative decoding + expert cache.
#
# Usage:
#   MODEL_DIR=/path/to/model MODEL_DIR_PLE=... ./start.sh [port]
#   ./start.sh /path/to/model 8080
#
# Optional environment variables:
#   MODEL_DIR      Directory containing pack/, trunk40.gguf, PLE shard, mmproj, mtp-rt-blk40/
#   DRAFT_DIR      Directory containing qwen4-35b-a3b-dflash2.q4_0.pack and draft_vocab.bin
#                  (default: sibling directory "dflash2" next to MODEL_DIR)
#   PLE_SHARD      Filename of the original GGUF shard holding the PLE table
#                  (default: auto-detect *-00002-of-00002.gguf in MODEL_DIR)
#   MMPROJ_FILE    Vision projector filename in MODEL_DIR (default: mmproj-BF16.gguf; auto-detects *mmproj*.gguf)
#   PROFILE_DIR    Directory containing expert-profile-40x256.bin
#                  (default: the profiles/ directory bundled in this repo)
#   PROFILE_JSON   Path to a custom JSON template (default: config/strata-qwen4.example.json in this repo)
#   PORT           Listening port (default: 8080; overridden by first CLI argument if numeric)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

if [[ $# -ge 1 ]]; then
  if [[ "$1" =~ ^[0-9]+$ ]]; then
    PORT="$1"
  else
    export MODEL_DIR="$1"
    PORT="${2:-${PORT:-8080}}"
  fi
else
  PORT="${PORT:-8080}"
fi

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "[error] Invalid port: $PORT" >&2
  exit 1
fi

MODEL_DIR="${MODEL_DIR:-}"
if [[ -z "$MODEL_DIR" || ! -d "$MODEL_DIR" ]]; then
  echo "[error] MODEL_DIR is required and must be an existing directory." >&2
  echo "Usage: MODEL_DIR=/path/to/model DRAFT_DIR=/path/to/dflash2 $0 [port]" >&2
  exit 1
fi
MODEL_DIR="$(cd -- "$MODEL_DIR" && pwd)"
DRAFT_DIR="${DRAFT_DIR:-$(dirname -- "$MODEL_DIR")/dflash2}"
if [[ -d "$DRAFT_DIR" ]]; then DRAFT_DIR="$(cd -- "$DRAFT_DIR" && pwd)"; fi
PROFILE_DIR="${PROFILE_DIR:-$REPO_DIR/profiles}"
PROFILE_JSON="${PROFILE_JSON:-$REPO_DIR/config/strata-qwen4.example.json}"

# Auto-detect PLE shard and vision mmproj filenames if not explicitly given
PLE_SHARD="${PLE_SHARD:-}"
if [[ -z "$PLE_SHARD" ]]; then
  PLE_SHARD="$(basename "$(ls "$MODEL_DIR"/*-00002-of-00002.gguf 2>/dev/null | head -n 1 || true)")"
fi
if [[ -z "$PLE_SHARD" ]]; then
  echo "[error] Could not find *-00002-of-00002.gguf in $MODEL_DIR (set PLE_SHARD=...)." >&2
  exit 1
fi

MMPROJ_FILE="${MMPROJ_FILE:-}"
if [[ -z "$MMPROJ_FILE" ]]; then
  MMPROJ_FILE="$(basename "$(ls "$MODEL_DIR"/*mmproj*.gguf 2>/dev/null | head -n 1 || true)")"
fi

for required in \
  "$MODEL_DIR/pack" \
  "$MODEL_DIR/trunk40.gguf" \
  "$MODEL_DIR/$PLE_SHARD" \
  "$DRAFT_DIR/qwen4-35b-a3b-dflash2.q4_0.pack" \
  "$DRAFT_DIR/draft_vocab.bin" \
  "$PROFILE_DIR/expert-profile-40x256.bin" \
  "$PROFILE_JSON"; do
  if [[ ! -e "$required" ]]; then
    echo "[error] Missing required file/directory: $required" >&2
    echo "See docs/model-preparation.md for how to build it." >&2
    exit 1
  fi
done

find_strata() {
  if [[ -n "${STRATA:-}" && -x "${STRATA:-}" ]]; then printf '%s\n' "$STRATA"; return 0; fi
  if command -v strata >/dev/null 2>&1; then command -v strata; return 0; fi
  if [[ -x "$HOME/.local/bin/strata" ]]; then printf '%s\n' "$HOME/.local/bin/strata"; return 0; fi
  return 1
}

if ! STRATA_BIN="$(find_strata)"; then
  echo "[error] Strata CLI not found. Install Strata or set STRATA=/path/to/strata." >&2
  exit 1
fi

python3 - "$PORT" <<'PY'
import socket, sys
port = int(sys.argv[1])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.bind(("127.0.0.1", port))
except OSError:
    print(f"[error] Port {port} is already in use - another server is listening.", file=sys.stderr)
    sys.exit(1)
finally:
    s.close()
PY

RUN_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/strata-qwen4-4060ti"
mkdir -p "$RUN_DIR"
RUN_CONFIG="$RUN_DIR/run-config.json"

python3 - "$PROFILE_JSON" "$RUN_CONFIG" "$MODEL_DIR" "$DRAFT_DIR" "$PROFILE_DIR" "$PLE_SHARD" "$MMPROJ_FILE" "$PORT" <<'PY'
import json, os, sys

src, dst, model_dir, draft_dir, profile_dir, ple_shard, mmproj, port = sys.argv[1:]
mapping = {
    "@MODEL_DIR@": model_dir,
    "@DRAFT_DIR@": draft_dir,
    "@PROFILE_DIR@": profile_dir,
    "@PLE_SHARD@": ple_shard,
    "@MMPROJ_FILE@": mmproj,
}

def replace(value):
    if isinstance(value, str):
        for k, v in mapping.items():
            value = value.replace(k, v)
        return value
    if isinstance(value, list):
        return [replace(x) for x in value]
    if isinstance(value, dict):
        return {k: replace(v) for k, v in value.items()}
    return value

with open(src, encoding="utf-8") as f:
    cfg = replace(json.load(f))

cfg["port"] = int(port)
# mtp-rt-blk40 is only an optional fallback drafter; pure DFlash2 does not load it.
if not os.path.isdir(f"{model_dir}/mtp-rt-blk40"):
    for key in ("qwen4_mtp", "qwen4_mtp_mode", "qwen4_mtp_spec"):
        cfg.pop(key, None)
vision = cfg.get("vision")
if isinstance(vision, dict):
    if not mmproj:
        cfg.pop("vision", None)
        if "--vision" in cfg.get("args", []):
            cfg["args"].remove("--vision")
    else:
        vision["mmproj"] = f"{model_dir}/{mmproj}"

with open(dst, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
    f.write("\n")
PY

echo
echo "  model    : Qwen4-35B-A3B (Strata q4_lite)"
echo "  dir      : $MODEL_DIR"
echo "  drafter  : DFlash2 (--spec 8 --draft-conf 0.4)"
echo "  profile  : $RUN_CONFIG"
echo "  context  : 262144 tokens max, K/V int8 (elastic)"
echo "  sessions : save/restore on ($MODEL_DIR/sessions; helper: $REPO_DIR/scripts/qwen4-session.sh)"
echo "  address  : http://127.0.0.1:${PORT}/v1  |  /v1/messages (Anthropic)"
echo
echo "  First start locks experts into RAM and can take 1-3 minutes."
echo "  Press Ctrl+C to stop."
echo

cd -- "$MODEL_DIR"
exec "$STRATA_BIN" serve --profile "$RUN_CONFIG" --port "$PORT"
