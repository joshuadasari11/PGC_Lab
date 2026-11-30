# Mixed Precision Training & Batch Size Scaling Benchmark

A PyTorch laboratory benchmark evaluating standard **FP32** training against **Automatic Mixed Precision (`torch.autocast` + `torch.amp.GradScaler`)** across batch sizes `32`, `64`, `128`, and `256` on an **NVIDIA RTX 4500 Ada Generation** GPU.

Completed as part of the Deep Learning Lab coursework at **KLE Technological University**.

---

## Overview

This experiment examines how mixed precision and mini-batch sizing influence training speed, peak GPU memory consumption, and classification accuracy on a custom 4-layer Convolutional Neural Network.

### Core Objectives
- Establish baseline epoch duration, peak VRAM usage, and test accuracy under full **FP32** precision.
- Verify mixed-precision tensor behavior (`torch.float32` master weights vs. `torch.float16` forward activations) with `torch.autocast` and `GradScaler`.
- Sweep batch sizes (`32`, `64`, `128`, `256`) to evaluate speedup factors, memory savings, and accuracy differences.
- Generate consolidated metrics (`results.csv`) and summary plots (`comparison.png`).

---

## Prerequisites & Setup

- **Python:** `3.9+`
- **Frameworks & Libraries:** PyTorch (`2.15.0+cu132`), `torchvision`, `matplotlib`
- **Target GPU:** NVIDIA RTX 4500 Ada Generation (`24.0 GB` VRAM, Compute Capability `8.9`, Tensor Cores enabled)

Install dependencies:

```bash
pip install torch torchvision matplotlib
```

---

## Repository Structure

```text
├── step0_check.py          # Checks CUDA availability, GPU specs, and Tensor Core support
├── lab_common.py           # GPU-resident dataset loader, 4-layer CNN model, and train/eval loop
├── step2_fp32.py           # Baseline training in standard FP32 (batch size 128)
├── step3_see_autocast.py   # Demonstrates FP32 weight storage vs. FP16 autocast forward tensors
├── step3_amp.py            # Training with Automatic Mixed Precision (batch size 128)
├── step4_batch_sweep.py    # Automated sweep across batch sizes 32, 64, 128, and 256
├── step5_compare.py        # Aggregates results.csv, calculates speedups, plots comparison.png
├── results.csv             # Logged benchmark metrics across completed runs
├── comparison.png          # Side-by-side bar chart of epoch time and peak GPU memory
└── screenshots/            # 9 execution and monitoring screenshots
```

---

## Execution Guide

Run the scripts sequentially from the repository root.

**1. Verify GPU & CUDA environment**

```bash
python3 step0_check.py
```

**2. Initialize dataset & shared module**

```bash
python3 lab_common.py
```

**3. Run standalone FP32 baseline (batch size = 128)**

```bash
python3 step2_fp32.py
```

**4. Verify autocast precision & run standalone AMP (batch size = 128)**

```bash
python3 step3_see_autocast.py
python3 step3_amp.py
```

**5. Execute the batch size sweep**

```bash
python3 step4_batch_sweep.py
```

**6. Generate comparison summary & chart**

```bash
python3 step5_compare.py
```

---

Screenshots:

Screenshot 1 


<img width="1599" height="899" alt="WhatsApp Image 2026-11-30 at 19 57 46 (1)" src="https://github.com/user-attachments/assets/ce4c30c1-122b-4bfb-8716-d8f8d1a54b11" />

Screenshot 2 


<img width="1599" height="899" alt="WhatsApp Image 2026-11-30 at 19 57 47 (1)" src="https://github.com/user-attachments/assets/73fa0b05-366b-4efb-ab62-8671189da3b9" />

Screenshot 3


<img width="1303" height="803" alt="WhatsApp Image 2026-11-30 at 19 57 47 (2)" src="https://github.com/user-attachments/assets/2cfe27bf-71ed-45e7-8415-85e2fb03638a" />

Screenshot 4


<img width="1599" height="899" alt="WhatsApp Image 2026-11-30 at 19 57 46" src="https://github.com/user-attachments/assets/46b74279-05fc-49b3-9791-7cb7a7f7db1b" />

Screenshot 5


<img width="1599" height="899" alt="WhatsApp Image 2026-11-30 at 19 57 45" src="https://github.com/user-attachments/assets/a9523ca8-8737-4f0d-9e43-a6e92f368ef7" />

Screenshot 6 


<img width="1599" height="899" alt="WhatsApp Image 2026-11-30 at 19 57 45 (3)" src="https://github.com/user-attachments/assets/fd0f6850-8ea5-44a6-9ff5-cd2a1ff0ebad" />

Screenshot 7


<img width="1600" height="899" alt="WhatsApp Image 2026-11-30 at 19 57 45 (2)" src="https://github.com/user-attachments/assets/86082282-5c8d-47c8-9bf8-ef34c65c1f61" />

Screenshot 8


<img width="1599" height="899" alt="WhatsApp Image 2026-11-30 at 19 57 45 (1)" src="https://github.com/user-attachments/assets/8129eca1-5a2d-4551-944b-cb9f2e536333" />

Screenshot 9


<img width="570" height="257" alt="Screenshot 2026-11-30 234952" src="https://github.com/user-attachments/assets/d9d855d5-f7e3-49fa-b4ed-ac26cc1f36ec" />



---

## Benchmark Results

### Hardware & Environment

| Parameter | Specification |
|---|---|
| GPU Name | NVIDIA RTX 4500 Ada Generation |
| GPU Memory | 24.0 GB |
| Compute Capability | 8.9 |
| Tensor Cores Available | Yes |
| PyTorch Version | 2.15.0+cu132 |
| Epochs per Run | 5 |

### Standalone FP32 vs. AMP (Batch Size = 128)

| Metric | FP32 (Baseline) | AMP (autocast + GradScaler) | Change / Improvement |
|---|---|---|---|
| Avg. Time per Epoch | 3.51 s | 1.66 s | −1.85 s (**2.11x faster**) |
| Total Training Time | 18.27 s | 9.10 s | −9.17 s (−50.2%) |
| Final Test Accuracy | 96.41% | 98.20% | +1.79 percentage points |
| Peak GPU Memory | 2609 MB | 879 MB | −1730 MB (−66.3%) |

### Batch Size Sweep (`step4_batch_sweep.py` & `step5_compare.py`)

| Batch Size | FP32 Time | FP32 Mem | FP32 Acc | AMP Time | AMP Mem | AMP Acc | Speedup | Mem Saved | Acc Diff |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32  | 3.40 s | 2609 MB | 98.28% | 4.21 s | 880 MB  | 98.48% | 0.81x | 66% | +0.20 pts |
| 64  | 3.03 s | 784 MB  | 95.84% | 2.31 s | 449 MB  | 97.70% | 1.31x | 43% | +1.86 pts |
| 128 | 3.50 s | 832 MB  | 98.11% | 1.73 s | 490 MB  | 98.40% | 2.02x | 41% | +0.29 pts |
| 256 | 4.00 s | 1381 MB | 97.56% | 1.72 s | 1142 MB | 98.60% | 2.33x | 17% | +1.04 pts |

> Times are average seconds per epoch. Speedup = FP32 time ÷ AMP time.

### Maximum Tested Batch Size Capacity

All tested batch sizes up to 256 completed within the 24.0 GB VRAM limit with **no Out-Of-Memory (OOM) errors**:

| Mode | Peak Allocated Memory at Batch Size 256 |
|---|---|
| FP32 | 1381 MB |
| AMP | 1142 MB |

### Comparison Visualization

![Comparison of epoch time and peak GPU memory](comparison.png)

---

## Key Observations

- **Speedup at larger batches:** On the RTX 4500 Ada (SM 8.9), AMP achieves a **2.02x** speedup at batch size 128 (1.73 s vs. 3.50 s) and **2.33x** at batch size 256 (1.72 s vs. 4.00 s).
- **Small-batch overhead:** At batch size 32, AMP is slightly slower (**0.81x**, 4.21 s vs. 3.40 s) because kernel launch and precision-casting overhead outweigh Tensor Core gains at low batch concurrency.
- **Lower VRAM footprint:** AMP cuts peak GPU memory by **41% to 66%** across batch sizes 32–128 by keeping `torch.float32` master weights while running eligible forward operations in `torch.float16`.
- **Accuracy preservation:** Across all tested batch sizes, AMP matches or exceeds FP32 test accuracy (97.70%–98.60% vs. 95.84%–98.28%), aided by `GradScaler` dynamic loss scaling.

## Conclusion

This benchmark confirms that **Automatic Mixed Precision (`torch.autocast` + `GradScaler`)** significantly improves training throughput and memory efficiency on Ada Lovelace Tensor Core hardware (`NVIDIA RTX 4500 Ada`, SM `8.9`) without sacrificing model accuracy. While very small mini-batches (`batch_size = 32`) incur minor precision-casting and kernel-launch overhead (`0.81x`), scaling up to `batch_size = 128` and `256` unlocks substantial Tensor Core acceleration (`2.02x` to `2.33x` speedup) alongside up to `66%` lower peak VRAM allocation. Across every tested configuration, dynamic loss scaling preserved numerical stability and yielded equal or slightly higher test accuracy (`97.70%–98.60%`) than full `FP32` training (`95.84%–98.28%`), making AMP with moderate-to-large batch sizes the optimal default for GPU-accelerated deep learning workflows.
