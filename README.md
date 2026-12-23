# Federated Learning for Medical Image Classification

This is a Federated Learning (FL) framework and desktop orchestration platform for medical image classification under severe non-IID data distributions (Practical, Pathological, and Dirichlet clinical partitions). It supports four primary operational modes:

1. **Centralized Baseline Training on PC**: Train CNN models on the full dataset without federation to establish the empirical upper-bound benchmark.
2. **Distributed FL on Multiple Physical Devices (PC & Jetson Cluster)**: Run Federated Learning across real machines connected over local network (LAN) using TCP/gRPC sockets or by Virtual Private Network (VPN) such as Tailscale.
3. **Automated Multi-Strategy Simulation Benchmark**: Run automated multi-client FL simulations locally on a single machine across partition schemes and strategies.
4. **Post-Training Inference & Multi-BN Wrapper Demo**: Load standard checkpoints, single-client checkpoints, or combined Multi-BN Wrapper checkpoints (`FedBN` / `FedBNS`) in the unified CustomTkinter Desktop GUI or Python API.

## Table of Contents

- [1. Key Features](#1-key-features)
- [2. System Requirements & Tech Stack](#2-system-requirements--tech-stack)
- [3. Setup Guide](#3-setup-guide)
- [4. Directory Layout](#4-directory-layout)
- [5. Configuration Overview](#5-configuration-overview)
- [6. Execution & Usage Guide](#6-execution--usage-guide)
- [7. FedBN / FedBNS Evaluation & Multi-BN Wrapper Inference](#7-fedbn--fedbns-evaluation--multi-bn-wrapper-inference)
- [8. Output Artifacts](#8-output-artifacts)
- [9. Troubleshooting](#9-troubleshooting)

---

## 1. Key Features

### MedMNIST Benchmark Datasets

MedMNIST datasets are downloaded automatically on first run via `medmnist>=3.0.0`. Grayscale datasets (`organamnist`) are automatically replicated from 1 to 3 channels and normalized to `[-1, 1]`.

| Dataset | Modality | Classes | Channels | Resolution |
| :--- | :--- | :---: | :---: | :---: |
| `pathmnist` | Colon Pathology | 9 | 3 (RGB) | 28 / 64 / 128 / 224 (default 28×28) |
| `bloodmnist` | Peripheral Blood Cells | 8 | 3 (RGB) | 28 / 64 / 128 / 224 (default 28×28) |
| `organamnist` | Abdominal CT Organs | 11 | 1 → 3 | 28 / 64 / 128 / 224 (default 28×28) |

### FL Aggregation Strategies (`algorithms/`)

| Strategy | Local BN (FedBN) | Control Variates (SCAFFOLD) | Description & Reference |
| :--- | :---: | :---: | :--- |
| **`fedavg`** | No | No | Vanilla Federated Averaging baseline without heterogeneity compensation (McMahan et al., 2017). |
| **`fedprox`** | No | No | Proximal regularization restricts client drift for system heterogeneity (Li et al., 2020). |
| **`fedbn`** | Yes | No | Local Batch Normalization mitigates feature/domain shift across scanners and sites (Li et al., ICLR 2021). |
| **`scaffold`** | No | Yes | Control variates correct client drift from label non-IID distributions (Karimireddy et al., ICML 2020). |
| **`fedbns`** | Yes | Yes | **Proposed Strategy**: Dual-heterogeneity integration of FedBN and SCAFFOLD with Zero-Drift Masking on non-BN layers. |
| **`fedsld`** | No | No | **Shared Label Distribution**: Global marginal prior $\tilde{P}(y)$ estimation + dynamic mini-batch cross-entropy reweighting (Luo & Wu, IEEE ISBI 2022). |
| **`fedsol`** | No | No | **Stabilized Orthogonal Learning**: Self-centered optimization with ExpSAM adversarial proximal perturbations against frozen round-start global reference model (Lee et al., CVPR 2024). |
| **`fedswitch`** | No | No | **Stage-Switching FL**: Two-phase framework switching from balanced aggregation with client-level $\varepsilon$-DP Laplace label histogram estimation to standard aggregation at round $R^*$ (Cacace et al., MICCAI 2026). |

### Model Architectures (`models/`)

- **`baseline_bn`** *(default)*: Classic 4-layer CNN with Batch Normalization (~570K parameters; required for `fedbn` / `fedbns` local BN experiments).
- **`baseline`** *(aliases: `paper`, `classic_cnn`, `baseline_cnn`)*: Classic 4-layer CNN without Batch Normalization (~570K parameters, matching FedSLD ISBI 2022).
- **`mobilenet_v3_small`**: MobileNetV3-Small trained from scratch (~1.52M parameters / ~5.94 MB checkpoint, 34 `BatchNorm2d` layers for FedBN / FedBNS / Multi-BN inference).

### Non-IID Data Partitioning (`datasets/partition.py`)

- **`practical`**: Shards-per-class partitioning modeling clinical institution size disparity. Generalized for arbitrary $K \ge 1$ clients with exact FedSLD reproduction when $K = 12$.
- **`pathological`**: Class-subset assignment per client guaranteeing 100% class coverage without sample loss.
- **`dirichlet_X.X`**: Continuous label-distribution skew parameterized by $\alpha$ (e.g., `dirichlet_0.1`, `dirichlet_0.3`, `dirichlet_1.0`).

### Unified Desktop Dashboard

- **5 Workspaces**: `FL Server Control`, `FL Client Node`, `Visualization`, `Model Inference` (single-image prediction, full validation/test evaluation, and Multi-BN Min Entropy routing for FedBN/FedBNS), and `Settings & Hyperparams`.
- **Live Operations & Telemetry**: Auto-detected LAN/VPN IP with one-click copy, port conflict cleaner, pre-flight server ping tester, local partition/class inspector, hardware profile overrides (`pc`, `jetson_orin`, `jetson_nano`), and live CPU/RAM/GPU/VRAM telemetry.
  
---

## 2. System Requirements & Tech Stack

| Component | Specification |
| :--- | :--- |
| **Python** | Python 3.10 recommended (Python 3.8+ supported) |
| **FL & ML Stack** | `torch`, `torchvision`, `flwr>=1.15.0`, `medmnist>=3.0.0`, `numpy`, `scikit-learn>=1.0.0` |
| **Visualization & Config** | `matplotlib>=3.5.0`, `seaborn>=0.12.0`, `PyYAML>=6.0`, `psutil>=5.8.0`, `filelock>=3.0.0` |
| **Desktop GUI** | `customtkinter>=6.0.0`, `darkdetect>=0.8.0` |

---

## 3. Setup Guide

### 3.1. Clone the Repository

```bash
git clone https://github.com/fedmed-FA26AI28/FedMed_20K.git
cd FedMed_20K
```

### 3.2. Automated Setup (Recommended — `uv` + Auto PyTorch GPU)

The provided setup scripts automatically install [`uv`](https://docs.astral.sh/uv/) if missing, create a Python 3.10 virtual environment in `.venv`, and install [`requirements.txt`](requirements.txt) with CUDA auto-detection (`--torch-backend=auto`).

- **Windows (PowerShell or CMD)**:
  Double-click [`setup.bat`](setup.bat) or run:
  ```powershell
  .\setup.bat
  ```
  > **Tip:** Double-clicking [`run_dashboard.bat`](run_dashboard.bat) also checks for `.venv` and triggers `setup.bat` automatically if no virtual environment exists.

- **Linux / macOS**:
  ```bash
  chmod +x setup.sh
  ./setup.sh
  ```

### 3.3. Manual Setup (Alternative via `pip` + `venv`)

If you prefer setting up the virtual environment manually without `uv`:

1. **Create and activate `.venv`**:
   - **Windows PowerShell**:
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

2. **Install PyTorch (CUDA or CPU)** from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### 3.4. Verify Installation

Activate `.venv` and run the verification checks for dependencies and neural network architectures:

```bash
# Check Python packages and CUDA availability
python -c "import torch, flwr, medmnist, customtkinter; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Flower:', flwr.__version__, '| CustomTkinter:', customtkinter.__version__)"

# Verify Baseline CNN (~570K params, classic 4-layer CNN without BatchNorm matching FedSLD ISBI 2022)
python -m models.baseline

# Verify BaselineBN (~570K params, classic 4-layer CNN with BatchNorm for FedBN / FedBNS experiments)
python -m models.baseline_bn

# Verify MobileNetV3-Small (~1.52M params / ~5.94 MB checkpoint, 34 BatchNorm2d layers)
python -c "from models import get_model; m = get_model('mobilenet_v3_small', num_classes=8, input_size=(64, 64)); print(sum(p.numel() for p in m.parameters()))"
```

---

## 4. Directory Layout

```text
FedMedAI_Study/
├── algorithms/                 # FL Strategy implementations
│   ├── __init__.py             # Strategy factory & STRATEGY_REGISTRY
│   ├── base.py                 # Base FL strategy class & metrics aggregation
│   ├── fedavg.py               # Vanilla FedAvg
│   ├── fedprox.py              # FedProx (proximal regularization)
│   ├── fedbn.py                # FedBN (local BatchNorm)
│   ├── scaffold.py             # SCAFFOLD (control variates)
│   ├── fedbns.py               # FedBNS (FedBN + SCAFFOLD)
│   ├── proposed.py             # Alias exports for FedBNS
│   ├── fedsld.py               # FedSLD (Shared Label Distribution)
│   ├── fedsol.py               # FedSOL (Stabilized Orthogonal Learning)
│   └── fedswitch.py            # FedSwitch (DP histogram stage-switching)
├── client/                     # FL Client execution & checkpointing
│   ├── client.py               # Main Flower client, CLI, & auto-resume logic
│   ├── train.py                # Local training loops & optimizer handlers
│   ├── evaluate.py             # Local evaluation routines
│   └── system_monitor.py       # Hardware resource & latency telemetry
├── configs/                    # YAML configuration files
│   ├── experiment.yaml         # Physical multi-device LAN & centralized config
│   ├── simulation.yaml         # Automated local simulation matrix config
│   └── jetson.yaml             # Hardware profiles (PC, Orin, Nano) & client registry
├── datasets/                   # Data loaders and non-IID partitioning
│   ├── medmnist_code.py        # MedMNIST loading, mmap, & transforms
│   └── partition.py            # Practical, Pathological, & Dirichlet partitioners
├── experiments/                # Experiment CLI entry points
│   ├── run_partition.py        # Standalone dataset partitioning CLI
│   ├── train_centralized.py    # Centralized upper-bound benchmark training
│   ├── run_simulation.py       # Automated multi-client simulation harness
│   └── simulation_client.py    # Serialized GPU worker for local simulations
├── gui/                        # CustomTkinter desktop orchestrator
│   ├── app.py                  # Main FLOrchestratorDashboard window
│   ├── config_manager.py       # Config persistence, LAN IP, port & venv helpers
│   ├── telemetry.py            # Live hardware & server ping monitor
│   ├── theme.py                # Light/Dark palettes & High-DPI scaling helpers
│   ├── components/             # Tabs, plot canvas, telemetry tables, log console
│   └── runners/                # Subprocess runner & live MetricStreamParser
├── inference/                  # Post-training model inference & evaluation engine
│   └── engine.py               # Checkpoint loading, single-image/dataset eval, Multi-BN routing
├── models/                     # Deep learning architectures
│   ├── baseline.py             # Classic 4-layer CNN (~570K params, no BN)
│   ├── baseline_bn.py          # Classic 4-layer CNN (~570K params, with BN)
│   ├── mobilenet_v3.py         # MobileNetV3-Small (from scratch)
│   ├── multi_bn.py             # Multi-BN Wrapper & Min Entropy routing for FedBN/FedBNS
│   ├── factory.py              # Model factory (get_model) & seed utilities
│   └── utils.py                # Parameter & BatchNorm mask utilities
├── monitoring/                 # Metrics recording & telemetry utilities
│   ├── metrics.py              # FL metrics recorder & comparison plots
│   ├── dashboard.py            # Real-time monitoring utilities
│   ├── network.py              # LAN IPv4 detection & ping utilities
│   ├── power.py                # Edge power monitoring helpers
│   └── resource.py             # CPU/RAM/GPU usage sampling
├── scripts/                    # Cluster, inference, & figure helper scripts
│   ├── distribute_data.py      # SCP data partition distribution to Jetson nodes
│   ├── pack_multi_bn.py        # Pack legacy FedBN/FedBNS runs into Multi-BN .pth
│   ├── ping_clients.py         # Multi-client LAN latency sweep logger
│   └── generate_partition_figures.py # Partition distribution plots
├── server/                     # FL Server execution
│   └── server.py               # FedMedAIServer (grace/retry eval, LR decay, early stop)
├── utils/                      # Shared utilities
│   └── path_utils.py           # Run directory & path sanitization helpers
├── requirements.txt            # Python package requirements
├── setup.bat / setup.sh        # Automated uv + PyTorch GPU environment setup
├── run_dashboard.bat / .sh/.py # Desktop GUI launchers
└── LICENSE                     # MIT License
```

---

## 5. Configuration Overview

| Config File | Purpose | Key Settings |
| :--- | :--- | :--- |
| [`configs/experiment.yaml`](configs/experiment.yaml) | Physical LAN FL & Centralized defaults | `dataset`, `model`, `strategy`, `rounds`, `local_epochs`, `lr_mode`, `deployment_mode`, `centralized:` block |
| [`configs/simulation.yaml`](configs/simulation.yaml) | Local simulation benchmark grid | `datasets`, `partitions`, `strategies`, `num_clients`, `client_module`, `client_cpu_threads`, `auto_partition` |
| [`configs/jetson.yaml`](configs/jetson.yaml) | Hardware profiles & client ID mapping | `pc`, `jetson_orin`, `jetson_nano` (`batch_size`, `num_workers`, `pin_memory`) + `client_registry` (`0..11`) |

- **Learning Rate Modes (`lr_mode`)**: `fixed` (constant LR), `client_loss` (per-client `ReduceLROnPlateau`), or `server_decay` (step decay every `lr_decay_steps` rounds).
- **Evaluation Modes**: `local_test: true` tracks client-partitioned BTA/BMCTA; `server_eval: true` enables centralized global test evaluation on the server (uses Multi-BN `min_entropy` routing for `fedbn` / `fedbns`, and disabling `server_eval` disables both global eval and Multi-BN wrapping). Global eval accuracy and client BTA/BMCTA are recorded separately.

---

## 6. Execution & Usage Guide

Always activate `.venv` before running CLI modules (`.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on Linux/macOS).

### 6.1. Desktop Dashboard (GUI)

Launch the unified CustomTkinter orchestrator:

- **Windows (1-Click)**:
  Double-click [`run_dashboard.bat`](run_dashboard.bat)

- **Linux / macOS**:
  ```bash
  chmod +x run_dashboard.sh
  ./run_dashboard.sh
  ```

- **Direct Python**:
  ```bash
  python run_dashboard.py
  ```

From the dashboard you can configure and launch the **FL Server Control** or **FL Client Node**, monitor real-time BTA/BMCTA/TA/MCTA and loss curves in **Visualization**, run single-image prediction and validation/test evaluation (including Multi-BN Min Entropy routing) in **Model Inference**, inspect deep hyperparameters in **Settings & Hyperparams**, open the pop-out **Live Console**, toggle Light/Dark mode, and run **Test** on your `.venv` dependencies.

### 6.2. Data Partitioning (`experiments/run_partition.py`)

Generate non-IID partition JSONs with paired local test sets and distribution plots on the server or locally on each client (partitions are also auto-generated if missing when starting a simulation or client):

- **Dirichlet Non-IID** ($\alpha = 0.3$, 3 clients):
  ```bash
  python -m experiments.run_partition --num_clients 3 --dataset bloodmnist --partition_mode dirichlet_0.3 --seed 42 --local_test
  ```

- **Practical Non-IID** (Simulating institution size disparity, 12 clients):
  ```bash
  python -m experiments.run_partition --num_clients 12 --dataset pathmnist --partition_mode practical --seed 42 --local_test
  ```

- **Pathological Non-IID** (Random class assignment, 12 clients):
  ```bash
  python -m experiments.run_partition --num_clients 12 --dataset organamnist --partition_mode pathological --seed 42 --local_test
  ```

- **Higher-Resolution MedMNIST Partitioning** (`--img_size` / `--image_size`: `28`, `64`, `128`, `224`):
  ```bash
  python -m experiments.run_partition --num_clients 12 --dataset pathmnist --img_size 224 --partition_mode practical --seed 42 --local_test
  ```

> **Note:** In MedMNIST, sample counts and label ordering are identical across `28`, `64`, `128`, and `224` — only pixel resolution differs. Partition filenames remain resolution-agnostic (`partition_<dataset>_<mode>_...json`) so existing partitions work for any `--img_size`, while `--img_size` downloads/loads the chosen resolution `.npz` and records `"img_size"` in the JSON metadata.

Partition artifacts are saved to `data/partitions/`:
- `partition_<dataset>_<mode>_localtest_seed<seed>_clients<num>.json`: Contains `client_indices` for training and `test_indices` for local client evaluation.
- `data/partitions/plots/dist_<dataset>_<mode>_localtest_seed<seed>_clients<num>.png`: Visual distribution comparison chart.

### 6.3. Centralized Baseline Training (`experiments/train_centralized.py`)

Centralized training optimizes the model on the full training set without partitioning, establishing the empirical upper bound for comparison against federated strategies.

#### Execution Examples

- **Default Execution** (100 epochs, batch size 256, initial lr 0.01):
  ```bash
  python -m experiments.train_centralized --config configs/experiment.yaml
  ```

- **Custom Hyperparameters** (e.g. 50 epochs on PathMNIST with AdamW optimizer):
  ```bash
  python -m experiments.train_centralized --dataset pathmnist --model baseline_bn --optimizer adamw --epochs 50 --batch_size 64 --lr 0.001
  ```

- **MobileNetV3-Small at Higher Resolution** (e.g. `224x224` PathMNIST with `mobilenet_v3_small`):
  ```bash
  python -m experiments.train_centralized --dataset pathmnist --img_size 224 --model mobilenet_v3_small --optimizer sgd --epochs 100 --batch_size 256 --lr 0.01
  ```

- **Sequential Centralized Benchmark Runner (`test_centralized.sh`)** (runs 5 seeds `42..46` sequentially on Linux/VM):
  ```bash
  ./test_centralized.sh -m mobilenet_v3_small -d pathmnist --img_size 224
  ```

- **Linux Background Execution (`nohup`)**:
  ```bash
  nohup python3 -m experiments.train_centralized --dataset pathmnist --epochs 100 --batch_size 256 > centralized.log 2>&1 &
  tail -f centralized.log
  ```

#### CLI Options Reference (`experiments/train_centralized.py`)

| Option | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--config` | `str` | `configs/experiment.yaml` | Path to YAML configuration file containing centralized settings (`centralized:` block). |
| `--name`, `-n` | `str` | `None` | Designated run identifier for the output folder name (`results/centralized/<name>/`). |
| `--output_dir`, `--save_dir` | `str` | `None` | Custom output directory to store centralized training artifacts. |
| `--dataset` | `str` | `pathmnist` | Dataset name: `bloodmnist`, `pathmnist`, `organamnist`. |
| `--img_size` | `int` | `28` | MedMNIST image resolution: `28`, `64`, `128`, or `224`. |
| `--model` | `str` | `baseline_bn` | Architecture: `baseline_bn`, `baseline`, or `mobilenet_v3_small`. |
| `--optimizer` | `str` | `sgd` | Optimizer type: `adam`, `sgd`, or `adamw`. |
| `--momentum` | `float` | `0.9` | Momentum factor when using `--optimizer sgd`. |
| `--epochs` | `int` | `100` | Maximum training epochs (early stopping automatically halts when validation loss plateaus). |
| `--batch_size` | `int` | `256` | DataLoader mini-batch size. |
| `--lr`, `--learning_rate` | `float` | `0.01` | Initial learning rate. |
| `--lr_patience` | `int` | `0` *(YAML; fallback `3`)* | Epochs without validation loss improvement before `ReduceLROnPlateau` decays LR (`0` = disabled). |
| `--lr_factor` | `float` | `0.5` | Multiplicative factor of learning rate reduction (`new_lr = lr * factor`). |
| `--min_lr` | `float` | `1e-6` | Lower bound for learning rate. |
| `--early_stop_patience` | `int` | `0` *(YAML; fallback `8`)* | Epochs without validation loss improvement before stopping training early (`0` = disabled). |
| `--augment` / `--no-augment` | `bool` | `False` *(YAML; fallback `True`)* | Toggle training data augmentation (Random Crop and Horizontal Flip). |
| `--random_crop` / `--no-random_crop` | `bool` | `False` *(YAML; fallback `True`)* | Toggle RandomCrop (reflection mode) with dynamic `padding=max(2, img_size // 14)` scaling across image sizes. |
| `--random_flip` / `--no-random_flip` | `bool` | `False` *(YAML; fallback `True`)* | Toggle RandomHorizontalFlip on training images. |
| `--seed` | `int` | `42` | Global random seed for reproducible initialization and data shuffling. |

### 6.4. Distributed FL on Multiple Physical Devices over LAN (`server/server.py` & `client/client.py`)

This operational mode deploys Federated Learning across multiple physical devices communicating over local network (LAN) via TCP/gRPC sockets.

```text
       ┌────────────────────────────────────────────────────────┐
       │   FL Server (Central PC / Ubuntu Server)               │
       │   IP Address: 192.168.1.100 : 8080                     │
       └───────────┬────────────────────────────────┬───────────┘
                   │                                │
                   ▼ (LAN TCP/gRPC)                 ▼
      ┌─────────────────────────┐      ┌─────────────────────────┐
      │   Client 0 (PC Node)    │      │   Client 1 (Jetson Orin)│
      │   IP: 192.168.1.101     │      │   IP: 192.168.1.102     │
      └─────────────────────────┘      └─────────────────────────┘
```

#### Server Execution (`server/server.py`)

1. Verify server IP address (e.g. `192.168.1.100` via `ipconfig` on Windows or `hostname -I` on Linux or `tailscale ip` for Tailscale VPN (when using Tailscale the server and clients must share device with each other)).
2. Launch FL Server using `configs/experiment.yaml`:

   ```bash
   python -m server.server --config configs/experiment.yaml
   ```

   Or override parameters directly via CLI:

   ```bash
   # Launch Proposed Strategy (FedBNS = FedBN + SCAFFOLD) for 12 clients over 40 rounds:
   python -m server.server --strategy fedbns --model baseline_bn --rounds 40 --min_clients 12 --local_test --host 0.0.0.0 --port 8080

   # Launch FedBNS with MobileNetV3-Small at 64x64 resolution:
   python -m server.server --strategy fedbns --model mobilenet_v3_small --dataset pathmnist --img_size 64 --rounds 40 --min_clients 12 --local_test --host 0.0.0.0 --port 8080

   # Launch FedSOL Server (Self-Centered Optimization, rho=0.05, loss_type=kl):
   python -m server.server --strategy fedsol --model baseline_bn --fedsol_rho 0.05 --fedsol_loss_type kl --fedsol_temperature 3.0 --rounds 40 --min_clients 12 --local_test

   # Launch FedSwitch Server (Private Histogram Estimation, coverage=0.9, epsilon=1.0):
   python -m server.server --strategy fedswitch --model baseline_bn --fedswitch_coverage 0.9 --fedswitch_epsilon 1.0 --rounds 40 --min_clients 12 --local_test
   ```

#### Client Execution (`client/client.py`)

Run client instances on each physical machine pointing to the server address (replace `192.168.1.100:8080` with your server's IP and Port):

- **Client 0 (PC Node)**:
  ```bash
  python -m client.client --config configs/experiment.yaml --client_id 0 --server_address 192.168.1.100:8080 --device_type pc
  ```

- **Client 1 (NVIDIA Jetson Orin)**:
  ```bash
  python3 -m client.client --config configs/experiment.yaml --client_id 1 --server_address 192.168.1.100:8080 --device_type jetson_orin
  ```

- **Client 2 (NVIDIA Jetson Nano)**:
  ```bash
  python3 -m client.client --config configs/experiment.yaml --client_id 2 --server_address 192.168.1.100:8080 --device_type jetson_nano
  ```

> **Note:** `--auto_resume` is enabled by default so a disconnected client automatically resumes local state at Round $> 1$. Pass `--no-auto_resume` (or set a new `--name`) when starting a clean experiment on the same `client_id`.

#### Server Options (`server/server.py`)

| Option | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--config` | `str` | `configs/experiment.yaml` | Path to YAML experiment configuration file. |
| `--strategy` | `str` | `fedbns` | Aggregation strategy: `fedavg`, `fedprox`, `fedbn`, `scaffold`, `fedbns`, `proposed`, `fedsld`, `fedsol`, `fedswitch`. |
| `--dataset` | `str` | `pathmnist` | Dataset name: `bloodmnist`, `pathmnist`, `organamnist`. |
| `--img_size` | `int` | `28` | MedMNIST image resolution: `28`, `64`, `128`, or `224`. |
| `--model` | `str` | `baseline_bn` | Model architecture: `baseline_bn`, `baseline`, or `mobilenet_v3_small`. |
| `--partition_mode` | `str` | `practical` | Partition mode (`practical`, `pathological`, `dirichlet_0.3`, etc.). |
| `--partition_path` | `str` | `None` | Path to training partition JSON. If omitted, auto-resolved from dataset and partition mode. |
| `--rounds` | `int` | `40` | Total communication rounds. |
| `--min_clients` | `int` | `12` | Minimum connected clients required before each round starts. |
| `--local_epochs` | `int` | `5` | Local training epochs per client per round. |
| `--lr_mode` | `str` | `fixed` | Learning rate mode: `fixed`, `client_loss`, or `server_decay`. |
| `--learning_rate` | `float` | `0.01` | Initial base learning rate. |
| `--local_test` | `bool` | `True` | Track BMCTA and BTA on client-specific local test sets (required for FedBN and FedBNS). |
| `--server_eval` | `bool` | `False` | Evaluate global model on server test set each round (uses Multi-BN `min_entropy` for FedBN/FedBNS; `--no-server_eval` disables global eval & Multi-BN). |
| `--proximal_mu` | `float` | `0.01` | FedProx proximal penalty coefficient. |
| `--fedsld_epsilon` | `float` | `1e-6` | FedSLD smoothing epsilon for batch loss reweighting. |
| `--fedsld_reduction` | `str` | `mean` | FedSLD batch loss reduction mode (`mean` or `sum`). |
| `--fedsol_rho` | `float` | `2.0` | FedSOL SAM perturbation radius $\rho$. |
| `--fedsol_loss_type` | `str` | `kl` | FedSOL proximal discrepancy loss metric (`kl` or `l2`). |
| `--fedsol_temperature` | `float` | `3.0` | FedSOL softmax temperature $T$ for KL divergence. |
| `--fedsol_adaptive` / `--no-fedsol_adaptive` | `bool` | `False` | FedSOL adaptive perturbation radius. |
| `--switch_round` | `int` | `None` | FedSwitch fixed switching round $R^*$ (`None` to auto-compute via closed-form). |
| `--fedswitch_coverage` | `float` | `0.9` | FedSwitch target client coverage probability $\rho$ for closed-form $R^*$. |
| `--fedswitch_epsilon` | `float` | `1.0` | FedSwitch DP privacy budget $\epsilon$ for label histogram. |
| `--fedswitch_c_bound` | `int` | `50` | FedSwitch sensitivity clipping bound $C$ for DP Laplace noise. |
| `--clip_grad_norm` | `float` | `None` | Max gradient L2 norm for clipping (`None` disables clipping). |
| `--early_stop_patience` | `int` | `0` | Rounds without metric improvement before stopping (0 = disabled). |
| `--host` | `str` | `0.0.0.0` | Socket bind address. |
| `--port` | `int` | `8080` | Socket TCP port. |

#### Client Options (`client/client.py`)

| Option | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--client_id` | `int` | *(Required)* | Unique client identifier integer (0, 1, 2, ...). |
| `--server_address` | `str` | `127.0.0.1:8080` | Server LAN address in `<IP>:<PORT>` format (inherited from `server_address` in YAML). |
| `--config` | `str` | `configs/experiment.yaml` | Path to YAML experiment configuration file. |
| `--dataset` | `str` | `pathmnist` | Dataset name: `bloodmnist`, `pathmnist`, `organamnist`. |
| `--img_size` | `int` | `28` | MedMNIST image resolution: `28`, `64`, `128`, or `224`. |
| `--model` | `str` | `baseline_bn` | Model architecture: `baseline_bn`, `baseline`, or `mobilenet_v3_small`. |
| `--partition_mode` | `str` | `practical` | Partition mode (`practical`, `pathological`, `dirichlet_0.3`, etc.). |
| `--partition_path` | `str` | `None` | Path to partition JSON. If omitted, auto-detected from `data/partitions/`. |
| `--num_clients` | `int` | `12` | Total number of clients in partition split. |
| `--strategy` | `str` | `fedbns` | Client FL strategy (`fedavg`, `fedprox`, `fedbn`, `scaffold`, `fedbns`, `fedsld`, `fedsol`, `fedswitch`). |
| `--optimizer` | `str` | `sgd` | Client local optimizer: `adam`, `sgd`, or `adamw`. |
| `--fedsol_rho` | `float` | `2.0` | FedSOL SAM perturbation radius $\rho$. |
| `--fedsol_loss_type` | `str` | `kl` | FedSOL proximal discrepancy loss metric (`kl` or `l2`). |
| `--fedsol_temperature` | `float` | `3.0` | FedSOL softmax temperature $T$ for KL divergence. |
| `--fedsol_adaptive` / `--no-fedsol_adaptive` | `bool` | `False` | FedSOL adaptive perturbation radius. |
| `--clip_grad_norm` | `float` | `None` | Max gradient L2 norm for clipping (`None` disables clipping). |
| `--device_type` | `str` | `pc` | Hardware profile identifier: `pc`, `jetson_orin`, `jetson_nano`. Auto-detected from `configs/jetson.yaml`. |
| `--local_test` | `bool` | `True` | Load paired local test split for client evaluation. |
| `--batch_size` | `int` | `256` | DataLoader mini-batch size (set integer or null to inherit per-device profile). |
| `--num_workers` | `int` | `0` | DataLoader worker threads (0 is recommended for network clients). |
| `--no_save_metrics` | `flag` | `False` | Disable saving local CSV metrics and latency logs (saving is enabled by default). |

### 6.5. Automated Multi-Strategy Simulation Benchmark (`experiments/run_simulation.py`)

The simulation harness ([`experiments/run_simulation.py`](experiments/run_simulation.py)) enables automated, multi-run benchmarking locally on a single machine across multiple datasets, non-IID partitions, and FL strategies using [`configs/simulation.yaml`](configs/simulation.yaml).

#### Execution Examples

- **Execute Default Simulation Grid**:
  ```bash
  python -m experiments.run_simulation --config configs/simulation.yaml
  ```

- **Single Fast Verification Run** (1 round, 2 clients, FedAvg):
  ```bash
  python -m experiments.run_simulation --rounds 1 --local_epochs 1 --num_clients 2 --strategies fedavg --partitions dirichlet_1.0
  ```

- **Paper Baseline Replication** (FedSLD Table 2: 12 clients, Practical partition, SGD lr=0.01, batch 256, 80 rounds):
  ```bash
  python -m experiments.run_simulation --datasets pathmnist --partitions practical --strategies fedavg --model baseline --optimizer sgd --learning_rate 0.01 --lr_mode fixed --batch_size 256 --rounds 80 --local_test
  ```

- **FedSOL Benchmark Run with AdamW** (40 rounds, PathMNIST, `baseline_bn`, ExpSAM rho=0.05, `loss_type=kl`):
  ```bash
  python -m experiments.run_simulation --datasets pathmnist --partitions practical --strategies fedsol --model baseline_bn --optimizer adamw --learning_rate 0.001 --fedsol_rho 0.05 --fedsol_loss_type kl --fedsol_temperature 3.0 --rounds 40 --num_clients 12 --local_test
  ```

- **FedSwitch Benchmark Run with DP Histogram** (40 rounds, PathMNIST, coverage=0.9, epsilon=1.0, C=50):
  ```bash
  python -m experiments.run_simulation --datasets pathmnist --partitions practical --strategies fedswitch --model baseline_bn --optimizer sgd --learning_rate 0.01 --fedswitch_coverage 0.9 --fedswitch_epsilon 1.0 --fedswitch_c_bound 50 --rounds 40 --num_clients 12 --local_test
  ```

- **FedBNS + MobileNetV3-Small at 64x64** (accumulated CM server eval + Multi-BN Wrapper checkpoint output):
  ```bash
  python -m experiments.run_simulation --datasets pathmnist --img_size 64 --partitions practical --strategies fedbns --model mobilenet_v3_small --optimizer sgd --learning_rate 0.01 --lr_mode fixed --batch_size 256 --rounds 40 --num_clients 12 --local_test
  ```

- **Sequential Benchmark Script (`test.sh`)** (runs 3 seeds `42..44` sequentially on Linux/VM):
  ```bash
  ./test.sh fedbns mobilenet_v3_small pathmnist practical --img_size 64
  ```

- **Benchmark Run with Optional Gradient Clipping** (e.g. clipping L2 norm to 1.0):
  ```bash
  python -m experiments.run_simulation --datasets pathmnist --partitions practical --strategies fedsol --model baseline_bn --optimizer adamw --clip_grad_norm 1.0 --rounds 40 --local_test
  ```

#### CLI Options Reference (`experiments/run_simulation.py`)

| CLI Option | Config Key (`configs/simulation.yaml`) | Default | Description |
| :--- | :--- | :---: | :--- |
| `--config` | *(file path)* | `configs/simulation.yaml` | Path to YAML simulation config. |
| `--name`, `-n` | `name` | `None` | Custom output directory name (`results/simulation/<name>/`). |
| `--datasets` | `datasets` | `[pathmnist]` | List of datasets: `bloodmnist`, `pathmnist`, `organamnist`. |
| `--img_size` | `img_size` | `28` | MedMNIST image resolution: `28`, `64`, `128`, or `224`. |
| `--partitions` | `partitions` | `[practical]` | List of partitions: `practical`, `pathological`, `dirichlet_0.3`, `dirichlet_0.1`, `dirichlet_1.0`. |
| `--strategies` | `strategies` | `[fedbns]` | List of strategies: `fedavg`, `fedprox`, `fedbn`, `scaffold`, `fedbns` (`proposed`), `fedsld`, `fedsol`, `fedswitch`. |
| `--num_clients` | `num_clients` | `12` | Number of simulated clients participating in the federation. |
| `--rounds` | `rounds` | `80` | Total communication rounds per run. |
| `--local_epochs` | `local_epochs` | `5` | Local epochs per client per round. |
| `--batch_size` | `batch_size` | `256` | DataLoader mini-batch size. |
| `--model` | `model` | `baseline_bn` | Architecture: `baseline_bn`, `baseline`, or `mobilenet_v3_small`. |
| `--optimizer` | `optimizer` | `sgd` | Optimizer type: `adam`, `sgd`, or `adamw`. |
| `--learning_rate`, `--lr` | `learning_rate` | `0.01` | Base initial learning rate. |
| `--lr_mode` | `lr_mode` | `fixed` | LR scheduling mode: `fixed`, `client_loss`, `server_decay`. |
| `--local_test` | `local_test` | `True` | Partition test set across clients and record BMCTA / BTA. |
| `--server_eval` | `server_eval` | `False` | Evaluate global test set at server (uses Multi-BN `min_entropy` for FedBN/FedBNS; disables Multi-BN when false). |
| `--proximal_mu` | `proximal_mu` | `0.01` | Proximal penalty $\mu$ for FedProx. |
| `--fedsol_rho` | `fedsol_rho` | `2.0` | FedSOL SAM perturbation radius $\rho$. |
| `--fedsol_loss_type` | `fedsol_loss_type` | `kl` | FedSOL proximal discrepancy loss metric (`kl` or `l2`). |
| `--fedsol_temperature` | `fedsol_temperature` | `3.0` | FedSOL softmax temperature $T$. |
| `--fedsol_adaptive` / `--no-fedsol_adaptive` | `fedsol_adaptive` | `False` | FedSOL adaptive perturbation radius. |
| `--switch_round` | `switch_round` | `None` | FedSwitch fixed switching round $R^*$ (`None` to auto-compute). |
| `--fedswitch_coverage` | `fedswitch_coverage` | `0.9` | FedSwitch target client coverage probability $\rho$. |
| `--fedswitch_epsilon` | `fedswitch_epsilon` | `1.0` | FedSwitch DP privacy budget $\epsilon$ for label histogram. |
| `--fedswitch_c_bound` | `fedswitch_c_bound` | `50` | FedSwitch DP sensitivity clipping bound $C$. |
| `--clip_grad_norm` | `clip_grad_norm` | `None` | Max gradient L2 norm for clipping (`None` disables clipping). |
| `--client_module` | `client_module` | `client.client` | Subprocess client engine (`client.client` for parallel; `experiments.simulation_client` for GPU lock). |
| `--client_cpu_threads` | `client_cpu_threads` | `1` | PyTorch CPU threads per subprocess (prevents CPU thread thrashing). |
| `--timeout_per_run` | `timeout_per_run` | `0` | Maximum timeout seconds per run (<=0 disables timeout). |

---

## 7. FedBN / FedBNS Evaluation & Multi-BN Wrapper Inference

Because `fedbn` and `fedbns` (`proposed`) do not aggregate Batch Normalization (BN) layers on the server, FedMedAI handles evaluation and post-training inference specially:

### 7.1. Server Evaluation via Accumulated Client Confusion Matrices

- During federated evaluation, each `fedbn`/`fedbns` client evaluates on its local test partition (keeping its local BN statistics) and sends a `(C, C)` local confusion matrix (`confusion_matrix_json`) back to the server.
- The server sums all client confusion matrices element-by-element to reconstruct the full-test confusion matrix and computes **Accuracy**, macro-averaged **Precision**, **Recall**, **F1**, **Balanced Accuracy**, and per-class metrics.
- Per-round `eval_precision`, `eval_recall`, and `eval_f1_score` are written to `round_metrics.csv`, BTA and final reports are saved in `fl_results.json` (`classification_evaluation`), and BTA-round `confusion_matrix.png` + `per_class_metrics.png` are generated automatically.

### 7.2. Single-File Multi-BN Wrapper Packaging & Inference

- When `--server_eval` is enabled on `fedbn` / `fedbns`, the server caches each client's local BN parameters (`weight`, `bias`, `running_mean`, `running_var`, `num_batches_tracked`) from `fit()` updates, evaluates global test accuracy per round via Multi-BN `min_entropy` routing (recorded separately from client BTA/BMCTA), snapshots BN states at the best round, and saves `best_model.pth` and `final_model.pth` as a **single combined Multi-BN Wrapper checkpoint** (`wrapper_type="multi_bn"`). When `--no-server_eval` is set, Multi-BN caching, per-round Multi-BN global eval, and Multi-BN checkpoint wrapping are all disabled and plain `state_dict` checkpoints are saved.
- Individual client checkpoints (`clients/client_*/best_model.pth`) remain standard single-client models and can still be loaded independently for single-client inference.
- In the **Desktop Dashboard** (`python run_dashboard.py` -> **Model Inference** tab) or `inference.engine.ModelInferenceEngine`, loading a Multi-BN checkpoint automatically enables **Multi-BN Min Entropy Routing** for both **Single Image Prediction** and **Validation/Test Set Evaluation**:
  - **Min Entropy (`min_entropy`, default)**: Minimum Entropy / Confidence Routing — selects the client BN branch with the lowest Shannon entropy $H(p_k)$ (best suited for rare disease classes under Non-IID splits).

---

## 8. Output Artifacts

| Mode | Output Directory | Key Files Generated |
| :--- | :--- | :--- |
| **Centralized** | `results/centralized/<run>/` | `best_model.pth`, `training_curves.png`, `confusion_matrix.png`, `per_class_metrics.png`, `centralized_results.json`, `summary_card.png` |
| **Federated (Server)** | `results/federated/<strategy>/<run>/` | `best_model.pth`, `final_model.pth` (single-file Multi-BN checkpoints for FedBN/FedBNS), `fl_results.json`, round CSV metrics, comparison plots, and FedBN/FedBNS `confusion_matrix.png` & `per_class_metrics.png` |
| **Federated (Client)** | `results/clients/client_<id>/` | `latest_state.pt`, `latest_model.pth`, `best_model.pth`, local epoch/round & ping CSVs |
| **Simulation** | `results/simulation/<run>/` | Per-run logs, aggregated summary CSVs, cross-strategy comparison curves & heatmaps |
| **Partitions** | `data/partitions/` | `partition_*.json` splits and `plots/dist_*.png` distribution figures |

### Detailed Output Breakdowns

- **Centralized (`results/centralized/<timestamp_or_name>/`)**:
  - `best_model.pth`: Model weights achieving the highest validation accuracy.
  - `training_curves.png`: Loss and accuracy curves across training and validation epochs.
  - `confusion_matrix.png`: Test set confusion matrix.
  - `per_class_metrics.png`: Per-class precision, recall, and F1-score chart.
  - `centralized_results.json`: Complete metrics report and hyperparameters.
  - `summary_card.png`: Visual executive summary card of the experiment.

- **Simulation (`results/simulation/<name_or_timestamp>/`)**:
  - `simulation_summary.csv`: Aggregated accuracy, BMCTA, BTA, loss, and runtime metrics for all runs.
  - `simulation_rounds_history.csv`: Round-by-round trajectory across all benchmarked configurations.
  - `simulation_results.json`: Complete machine-readable metadata and results.
  - `simulation_report.md`: Markdown summary report with leaderboard rankings.
  - `<dataset>_compare_accuracy_curves.png`: Cross-strategy accuracy convergence curves.
  - `<dataset>_compare_loss_curves.png`: Cross-strategy loss convergence curves.
  - `<dataset>_compare_accuracy_barchart.png`: Comparison bar chart of final and peak test accuracy.
  - `<dataset>_compare_runtime_barchart.png`: Runtime comparison bar chart.
  - `<dataset>/<partition>/<strategy>/`: Individual run artifacts (models, CSVs, parameter dynamics; for `fedbn`/`fedbns`, also includes `confusion_matrix.png`, `per_class_metrics.png`, `classification_evaluation` in `fl_results.json`, and single-file Multi-BN `best_model.pth`/`final_model.pth`).

---

## 9. Troubleshooting

- **PyTorch installed without CUDA (`CUDA: False`)**:
  Verify GPU drivers (`nvidia-smi`), then re-run `setup.bat` / `setup.sh` so `uv` reinstalls GPU PyTorch wheels (`--torch-backend=auto`). On Jetson, install NVIDIA's JetPack wheel instead of PyPI `torch`.
- **Port `8080` already in use**:
  Use the port conflict auto-cleaner in the Dashboard (`FL Server Control`), or pass `--port <PORT>` to `server.server` and update `--server_address`.
- **Client cannot connect to Server over LAN**:
  Ensure both machines are on the same LAN/VPN, allow inbound TCP traffic on port `8080` in the server firewall, and verify reachability via the Dashboard's pre-flight ping button or `python -m scripts.ping_clients --ips <SERVER_IP>`.
- **Client resumes an old run instead of starting fresh**:
  Pass `--no-auto_resume` or specify a unique `--name <run_name>` when launching `client.client`.
