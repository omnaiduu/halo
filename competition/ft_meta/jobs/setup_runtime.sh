#!/usr/bin/env bash
# Installs what the browsing eval needs next to the vLLM image's own Python: Node 22 with agent-browser 0.45.0 and its
# browser, a Python 3.12 venv frozen from a working eval host, and the ft-meta Halo checkout. Logs to $1.
set -uo pipefail
LOG=$1
{
  echo "== node"
  curl -fsSL https://nodejs.org/dist/v22.23.5/node-v22.23.5-linux-x64.tar.xz | tar -xJ -C /opt
  export PATH=/opt/node-v22.23.5-linux-x64/bin:$PATH
  node --version
  npm install -g agent-browser@0.45.0 2>&1 | tail -2
  agent-browser install --with-deps 2>&1 | tail -5
  agent-browser --version
  echo "== halo"
  mkdir -p /tmp/halo && tar -xzf "${HALO_TAR:-/bucket/code/pretest/halo.tar.gz}" -C /tmp/halo
  echo "== venv"
  env -u PYTHONPATH uv venv -q -p 3.12 /tmp/hv
  env -u PYTHONPATH VIRTUAL_ENV=/tmp/hv uv pip install -q -r /bucket/code/pretest/freeze.txt 2>&1 | tail -5
  echo "== runtime ready"
} >> "$LOG" 2>&1
