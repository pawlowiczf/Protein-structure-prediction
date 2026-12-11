#!/usr/bin/env bash
# Usage: ./scripts/install_mmseqs.sh
# Downloads a static MMseqs2 build into tools/mmseqs. Safe to re-run.

set -euo pipefail

TOOLS_DIR="$(cd "$(dirname "$0")/.." && pwd)/tools"
mkdir -p "$TOOLS_DIR"
if [[ -x "$TOOLS_DIR/mmseqs/bin/mmseqs" ]]; then
    echo "MMseqs2 already installed: $TOOLS_DIR/mmseqs/bin/mmseqs"
    exit 0
fi

if grep -q avx2 /proc/cpuinfo; then ARCH=avx2; else ARCH=sse41; fi
curl -fsSL "https://mmseqs.com/latest/mmseqs-linux-$ARCH.tar.gz" | tar -xz -C "$TOOLS_DIR"
echo "Installed $TOOLS_DIR/mmseqs/bin/mmseqs"
