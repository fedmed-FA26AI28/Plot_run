# FedMedAI_3D_Study (Full Project Copy + 3D Mechanistic Metrics & Ideal IID)

A complete portable copy of `FedMedAI_Study` (excluding previous `results/`) using your **exact real Flower server (`server/server.py`), parallel `client.client` execution (`experiments/run_simulation.py`), algorithms, models, and datasets**, extended with:

1. **Native 3D Weight-Direction & BN-State Recording (`monitoring/trajectory_3d.py`)**:
   - Enabled via `record_3d_metrics: true` (or `--record_3d_metrics`).
   - Non-invasively wraps `aggregate_fit` / `aggregate_evaluate` inside `server/server.py` (zero changes to any FL algorithm's math).
   - Streams non-BN weights to low-RAM float32 `np.memmap`s (`srv_ws.dat`, `client_ws.dat`) and records BN stats (`pre`/`post`), **BN Reset Shock**, **SCAFFOLD Non-BN CV Volatility**, **BN-Affine CV Norm**, **Full-D Client Drift**, **Angle**, **Update Coherence**, and **Per-Stage Non-BN Drift**.

2. **Unbiased Ideal IID Baseline (`datasets/partition.py` + `experiments/run_simulation.py`)**:
   - Enabled via `run_ideal_iid: true` (or `--run_ideal_iid`).
   - Generates a balanced stratified IID partition (`ideal_iid`, `seed=123`) and runs vanilla **FedAvg** through the exact same `server.server` + parallel `client.client` pipeline (`results/simulation/<name>/<dataset>/ideal_iid/fedavg/`).

3. **Automated 3D PCA, Ideal Goals & Plotting Suite (`scripts/analyze_3d_study.py`)**:
   - Computes exact chunked Gram-matrix PCA (`< 1 GB` RAM), calibrates per-client BN `Ideal Goals` ($G_k^*$) from the `Ideal_IID` (FedAvg) final model, saves compact CSV/JSON summaries, cleans up temporary `.dat` weight memmaps (pass `--keep-cache` to retain), and renders all clean-titled 2D & 3D plots into `results/simulation/<name>/<dataset>/plots_3d/`:
     - `data_partition.png` & `data_partition_ideal_iid.png`
     - `2d_r{R}_convergence_summary.png` (Accuracy, Loss, Drift — incl. `Ideal IID`)
     - `2d_r{R}_mechanistic_proof.png` (BN Reset Shock, Non-BN CV Volatility, BN-Affine CV Norm, Per-Stage Drift)
     - `3d_client_weight_directions_r{T}.png` (2×3 layout with `5. Ideal IID (FedAvg)` + Summary Table + `angle_variants/`)
     - `3d_trajectories_bn_r{R}.png` (with green `Ideal IID (FedAvg) Path` + calibrated `Ideal Goals` + `angle_variants/`)

---

## Quick Start

### Linux / Cloud GPU
```bash
bash setup.sh
bash run_3d_study.sh
```

### Windows
```bat
setup.bat
run_3d_study.bat
```

### Custom Config or CLI Overrides
```bash
# Run with any custom config or override flags (e.g. fast 4-round test)
bash run_3d_study.sh configs/study_organamnist_128_mobilenet.yaml --rounds 4 --local_epochs 1

# Re-render plots only (zero retraining)
.venv/bin/python scripts/analyze_3d_study.py --sim-dir results/simulation/organamnist_128_mobilenet_3d_study
```
