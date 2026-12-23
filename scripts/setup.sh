#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./scripts/setup.sh [--server-only]

Install the server, model runtime, benchmark client, and SDK into .venv.
Build the browser Performance Lab unless --server-only is supplied.
Set PYTHON to choose the Python executable (default: python3, requires 3.11+).
EOF
}

server_only=false
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --server-only) server_only=true; shift ;;
esac
if (( $# )); then
  usage >&2
  exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python="${PYTHON:-python3}"
venv_python="$root/.venv/bin/python"

if [[ -x "$venv_python" ]]; then
  python="$venv_python"
fi
if ! "$python" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))'; then
  echo 'Python 3.11 or newer is required. Install it and rerun setup. If .venv uses an older Python, move it aside first.' >&2
  exit 1
fi

if [[ "$server_only" == false ]]; then
  if ! command -v node >/dev/null || ! command -v npm >/dev/null; then
    echo 'Node.js with npm is required to build the Performance Lab. Install Node.js 22.12+ or run setup with --server-only.' >&2
    exit 1
  fi
  echo 'Installing frontend dependencies and building the Performance Lab...'
  npm --prefix frontend ci --engine-strict
  npm --prefix frontend run build
fi

if [[ ! -x "$venv_python" ]]; then
  "$python" -m venv .venv
fi
echo 'Installing Python dependencies into .venv...'
"$venv_python" -m pip install -e '.[api,api-test,benchmark]' -r requirements/runtime.txt

echo 'Setup complete. Run ./scripts/start.sh to start Inference Lab.'
