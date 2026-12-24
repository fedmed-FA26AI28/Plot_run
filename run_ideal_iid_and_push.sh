#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CONFIG="${1:-configs/study_organamnist_128_mobilenet.yaml}"
IDEAL_NAME="${2:-organamnist_128_mobilenet_3d_study_ideal_iid}"
IDEAL_DIR="results/simulation/${IDEAL_NAME}"

# Pick Python (.venv if available, else python3/python)
if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
else
    PY="python"
fi

echo "======================================================================"
echo "[1/4] Running Ideal IID (FedAvg on Stratified IID) — ${CONFIG}"
echo "      Output: ${IDEAL_DIR}"
echo "======================================================================"
"${PY}" -m experiments.run_simulation \
    --config "${CONFIG}" \
    --partitions ideal_iid \
    --strategies fedavg \
    --no-run_ideal_iid \
    --name "${IDEAL_NAME}"

echo ""
echo "======================================================================"
echo "[2/4] Merging Ideal IID metrics & projecting into saved 3D PCA basis"
echo "======================================================================"
if "${PY}" scripts/analyze_3d_study.py \
    --config "${CONFIG}" \
    --merge-ideal \
    --ideal-dir "${IDEAL_DIR}" \
    --no-ideal-panel; then
    echo "[+] Merge & plot update completed."
else
    echo "[!] Merge skipped (existing study plots_3d not found locally); Ideal IID run still saved."
fi

echo ""
echo "======================================================================"
echo "[3/4] Cleaning up >5 GB temporary *.dat weight caches (GitHub 100MB limit)"
echo "======================================================================"
find "${IDEAL_DIR}" -type f -name "*.dat" -print -delete || true

echo ""
echo "======================================================================"
echo "[4/4] Staging, committing, and pushing results to GitHub"
echo "======================================================================"
git add .gitignore data/partitions/ "${IDEAL_DIR}" results/simulation/organamnist_128_mobilenet_3d_study/organamnist/plots_3d/ 2>/dev/null || true
# Safety net: never stage any file >= 95 MB
while IFS= read -r bigfile; do
    [ -n "${bigfile}" ] && git reset HEAD -- "${bigfile}" 2>/dev/null || true
done < <(find results data -type f -size +95M 2>/dev/null || true)

if git diff --cached --quiet; then
    echo "[*] Nothing new to commit."
else
    git commit -m "Add Ideal IID run (${IDEAL_NAME}) & updated 3D study plots"
    git push
    echo "[+] Successfully pushed to GitHub!"
fi
