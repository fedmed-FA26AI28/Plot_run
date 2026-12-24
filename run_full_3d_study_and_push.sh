#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CONFIG="${1:-configs/study_organamnist_128_mobilenet.yaml}"

if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
else
    PY="python"
fi

echo "======================================================================"
echo "[1/3] Running Full 5-Run 3D Study (FedAvg, FedBN, SCAFFOLD, FedBNS + Ideal IID)"
echo "      Config: ${CONFIG}"
echo "======================================================================"
"${PY}" -m experiments.run_simulation --config "${CONFIG}"

echo ""
echo "======================================================================"
echo "[2/3] Computing exact 3D PCA, saving pca_basis_r*.npz, rendering 2D/3D plots"
echo "======================================================================"
"${PY}" scripts/analyze_3d_study.py --config "${CONFIG}"

echo ""
echo "======================================================================"
echo "[3/3] Cleaning up any leftover *.dat caches and pushing to GitHub"
echo "======================================================================"
find results -type f -name "*.dat" -print -delete || true

git add .gitignore data/partitions/ results/
while IFS= read -r bigfile; do
    [ -n "${bigfile}" ] && git reset HEAD -- "${bigfile}" 2>/dev/null || true
done < <(find results data -type f -size +95M 2>/dev/null || true)

if git diff --cached --quiet; then
    echo "[*] Nothing new to commit."
else
    git commit -m "Update full 3D study results, pca_basis, and 2D/3D plots"
    git push
    echo "[+] Successfully pushed to GitHub!"
fi
