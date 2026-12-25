#!/usr/bin/env bash
# Manage disk sessions of a running Qwen4 Strata server (save / restore / list / delete).
#
# Usage:
#   ./qwen4-session.sh list
#   ./qwen4-session.sh save    <name> [port]
#   ./qwen4-session.sh restore <name> [port]
#   ./qwen4-session.sh delete  <name>
#
# Environment variables (optional):
#   PORT              Server port (default: 8080; a numeric 3rd argument overrides it)
#   STRATA_SESSION_DIR  Directory where session .bin files live on disk.
#                       For list/delete only; defaults to $MODEL_DIR/sessions when MODEL_DIR
#                       is set (matching start.sh), else ./sessions.
#                       save/restore work over HTTP and never need local file paths.
#
# Continuation notes (measured on engine 0.1.93):
# - Session files store ONE checkpoint: the end of the live sequence at SAVE time. Continue
#   from that exact conversation tail for maximum reuse.
# - With Anthropic /v1/messages clients that send thinking blocks back (or OpenAI clients that
#   include reasoning_content), the first request after a cross-restart RESTORE reuses nearly
#   all restored tokens (e.g. 31,859 of 31,880 reused, 21 read in ~0.3 s).
# - If a client strips reasoning/thinking blocks, Strata's in-memory reasoning map is empty
#   after a server restart, so the first post-restore prompt falls back to one full prefill;
#   subsequent turns use the prompt cache normally.
set -euo pipefail

ACTION="${1:-list}"
NAME="${2:-}"
PORT="${3:-${PORT:-8080}}"

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "[error] Invalid port: $PORT" >&2
  exit 1
fi

if [[ -n "${STRATA_SESSION_DIR:-}" ]]; then
  SESSION_DIR="$STRATA_SESSION_DIR"
elif [[ -n "${MODEL_DIR:-}" ]]; then
  SESSION_DIR="$MODEL_DIR/sessions"
else
  SESSION_DIR="./sessions"
fi

strip_ext() {
  local n="$1"
  [[ "$n" == *.bin ]] && n="${n%.bin}"
  printf '%s' "$n"
}

case "$ACTION" in
  save|restore)
    NAME="$(strip_ext "$NAME")"
    python3 - "$ACTION" "$NAME" "$PORT" <<'PY'
import json, sys, urllib.request, urllib.error
action, name, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
bad_chars = set('/\\:*?"<>|')
if (not name or len(name.encode("utf-8")) > 200 or name.startswith(".")
        or name.endswith((".", " ")) or any(ord(c) < 32 or ord(c) == 127 for c in name)
        or any(c in bad_chars for c in name)):
    print("[error] Invalid session name (plain UTF-8 file name; no / \\ : * ? \" < > |, no leading dot, no trailing dot/space).",
          file=sys.stderr)
    sys.exit(1)
url = f"http://127.0.0.1:{port}/slots/0?action={action}"
req = urllib.request.Request(url, data=json.dumps({"filename": name + ".bin"}).encode("utf-8"),
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode("utf-8"))
except urllib.error.HTTPError as e:
    print(f"[error] Server returned HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:300]}", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"[error] Cannot reach 127.0.0.1:{port} (is scripts/start.sh running?) : {e}", file=sys.stderr)
    sys.exit(1)
t = d.get("timings", {})
if action == "save":
    mib = d.get("n_written", 0) / 1048576
    print(f"Saved {d.get('n_saved', 0):,} tokens ({mib:.1f} MiB) in {t.get('save_ms', 0)/1000:.2f} s -> {name}.bin")
else:
    mib = d.get("n_read", 0) / 1048576
    print(f"Restored {d.get('n_restored', 0):,} tokens (read {mib:.1f} MiB) in {t.get('restore_ms', 0)/1000:.2f} s")
    print("Tip: continue from the end of the saved conversation. If your client drops reasoning_content,"
          " the first request after a server restart does one full prefill.")
PY
    ;;
  list)
    mkdir -p "$SESSION_DIR"
    echo "Session directory: $SESSION_DIR"
    python3 - "$SESSION_DIR" <<'PY'
import sys, time
from pathlib import Path
files = sorted(Path(sys.argv[1]).glob("*.bin"), key=lambda p: p.stat().st_mtime, reverse=True)
if not files:
    print("  (no saved sessions)")
for p in files:
    s = p.stat()
    print(f"  {p.stem:28s}  {s.st_size/1048576:8.1f} MiB   {time.strftime('%Y-%m-%d %H:%M', time.localtime(s.st_mtime))}")
PY
    ;;
  delete|rm)
    NAME="$(strip_ext "$NAME")"
    if [[ -z "$NAME" || "$NAME" == */* || "$NAME" == .* || "$NAME" == ".."* ]]; then
      echo "[error] Invalid session name" >&2
      exit 1
    fi
    f="$SESSION_DIR/$NAME.bin"
    if [[ -f "$f" ]]; then
      rm -f -- "$f"
      echo "Deleted $f"
    else
      echo "[error] File not found: $f" >&2
      exit 1
    fi
    ;;
  *)
    sed -n '2,11p' "$0"
    exit 2
    ;;
esac
