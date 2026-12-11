#!/usr/bin/env bash
# Usage: ./scripts/install_colabfold.sh
# Installs LocalColabFold (AlphaFold2) into tools/localcolabfold using pixi. Safe to re-run.
# Needs an NVIDIA GPU with CUDA >= 12.1 for reasonable speed; downloads several GB.

set -euo pipefail

TOOLS_DIR="$(cd "$(dirname "$0")/.." && pwd)/tools"
COLABFOLD_DIR="$TOOLS_DIR/localcolabfold"
BIN="$COLABFOLD_DIR/.pixi/envs/default/bin/colabfold_batch"
mkdir -p "$TOOLS_DIR"
if [[ -x "$BIN" ]]; then
    echo "LocalColabFold already installed: $BIN"
    exit 0
fi

if ! command -v pixi >/dev/null; then
    curl -fsSL https://pixi.sh/install.sh | sh
    export PATH="$HOME/.pixi/bin:$PATH"
fi

[[ -d "$COLABFOLD_DIR" ]] || git clone https://github.com/YoshitakaMo/localcolabfold.git "$COLABFOLD_DIR"
cd "$COLABFOLD_DIR"
pixi install
pixi run setup
echo "Installed $BIN"
