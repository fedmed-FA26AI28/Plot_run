# FedMedAI Simulation Benchmark Report

**Generated At:** 2026-12-24 17:04:27  
**Run Name:** `organamnist_128_mobilenet_3d_study_ideal_iid` | **Model:** `mobilenet_v3_small` | **Image Size:** `128x128` | **Seed:** `42` | **Rounds:** 80 | **Clients:** 12 | **Local Epochs:** 5 | **LR Mode:** `fixed` | **Local Test:** `Enabled`  

---

## 1. Executive Summary

### Dataset: **ORGANAMNIST**
- **Partition = ideal_iid:** **Client BTA:** **FEDAVG** = **94.89%** (R17 / R80) | **Server Global:** **FEDAVG** = **94.89%** (R17 / R80)

---
## 2. Full Simulation Results Matrix

| Dataset | Model | Params | Weight | Opt | Aug | Strategy | Partition | BTA (%) | BTA Round (Conv/Best) | BTA P / R / F1 | BMCTA (%) | BMCTA Round (Conv/Best) | BTA Loss | Global Acc (%) | Global Round (Conv/Best) | Global P / R / F1 | Global Loss | Total Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **organamnist** | `mobilenet_v3_small` | 1,529,131 | 5973.2 KB | `sgd` | No | **FEDAVG** | `ideal_iid` | **94.89%** | R17 / R80 | 0.9512 / 0.9396 / 0.9447 | **94.89%** | R17 / R80 | 0.2269 | **94.89%** | R17 / R80 | 0.9512 / 0.9397 / 0.9448 | 0.2269 | 2416.6s |