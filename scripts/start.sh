#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="$root/.venv/bin/python"

if [[ ! -x "$python" ]] || ! "$python" -c 'import inference_lab, uvicorn' 2>/dev/null; then
  echo 'Run ./scripts/setup.sh from the repository root before starting Inference Lab.' >&2
  exit 1
fi

# An explicit profile owns its device unless the operator also passes --device.
for argument in "$@"; do
  case "$argument" in
    --model-config|--model-config=*) exec "$python" -m inference_lab.server "$@" ;;
  esac
done

device=cpu
if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]]; then
  device=mps
fi
exec "$python" -m inference_lab.server \
  --model-config "$root/configs/smollm2-135m.toml" --device "$device" "$@"
