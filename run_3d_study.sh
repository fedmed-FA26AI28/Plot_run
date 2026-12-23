#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

CONFIG="configs/study_organamnist_128_mobilenet.yaml"
if [ -n "$1" ] && [ -f "$1" ]; then
    CONFIG="$1"
    shift
fi

if [ ! -f ".venv/bin/python" ]; then
    echo "[!] .venv not found. Running setup.sh first..."
    bash setup.sh
fi

echo "[*] Step 1/2: Running FedMedAI parallel simulation (${CONFIG})..."
.venv/bin/python -m experiments.run_simulation --config "${CONFIG}" "$@"

echo ""
echo "[*] Step 2/2: Computing 3D PCA, Ideal Goals, and rendering all 2D & 3D plots..."
.venv/bin/python scripts/analyze_3d_study.py --config "${CONFIG}"

echo ""
echo "[+] All simulations and 2D/3D plots completed!"
