# FedMedAI Simulation Benchmark Report

**Generated At:** 2026-12-23 22:04:18  
**Run Name:** `organamnist_128_mobilenet_3d_study` | **Model:** `mobilenet_v3_small` | **Image Size:** `128x128` | **Seed:** `42` | **Rounds:** 80 | **Clients:** 12 | **Local Epochs:** 5 | **LR Mode:** `fixed` | **Local Test:** `Enabled`  

---

## 1. Executive Summary

### Dataset: **ORGANAMNIST**
- **Partition = dirichlet_0.1:** **Client BTA:** **FEDBNS** = **97.02%** (R66 / R75) | **Server Global:** **FEDBNS** = **90.25%** (R73 / R75)

---
## 2. Full Simulation Results Matrix

| Dataset | Model | Params | Weight | Opt | Aug | Strategy | Partition | BTA (%) | BTA Round (Conv/Best) | BTA P / R / F1 | BMCTA (%) | BMCTA Round (Conv/Best) | BTA Loss | Global Acc (%) | Global Round (Conv/Best) | Global P / R / F1 | Global Loss | Total Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **organamnist** | `mobilenet_v3_small` | 1,529,131 | 5973.2 KB | `sgd` | No | **FEDAVG** | `dirichlet_0.1` | **89.14%** | R77 / R71 | 0.8970 / 0.8641 / 0.8687 | **85.00%** | R79 / R71 | 0.3534 | **89.13%** | R77 / R71 | 0.8970 / 0.8641 / 0.8688 | 0.3534 | 2718.4s |
| **organamnist** | `mobilenet_v3_small` | 1,529,131 | 5973.2 KB | `sgd` | No | **FEDBN** | `dirichlet_0.1` | **96.74%** | R59 / R74 | 0.9676 / 0.9578 / 0.9623 | **95.67%** | R59 / R74 | 0.1380 | **87.46%** | R41 / R43 | 0.8855 / 0.8412 / 0.8482 | 1.0756 | 3120.2s |
| **organamnist** | `mobilenet_v3_small` | 1,529,131 | 5973.2 KB | `sgd` | No | **SCAFFOLD** | `dirichlet_0.1` | **89.67%** | R56 / R72 | 0.9007 / 0.8765 / 0.8838 | **87.17%** | R72 / R72 | 0.3286 | **89.68%** | R56 / R72 | 0.9010 / 0.8766 / 0.8840 | 0.3285 | 2815.5s |
| **organamnist** | `mobilenet_v3_small` | 1,529,131 | 5973.2 KB | `sgd` | No | **FEDBNS** | `dirichlet_0.1` | **97.02%** | R66 / R75 | 0.9706 / 0.9600 / 0.9647 | **96.48%** | R67 / R74 | 0.1319 | **90.25%** | R73 / R75 | 0.9024 / 0.8813 / 0.8878 | 1.1461 | 3216.2s |