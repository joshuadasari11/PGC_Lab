# Experiment 6: Memory Optimization in CUDA
## Coalesced vs Uncoalesced Access, Naive Matrix Multiplication and Execution-Time Comparison

**Memory Systems and Synchronization Lab Coursework — KLE Technological University**

This experiment studies how the global-memory access pattern of a CUDA kernel affects performance. It compares an uncoalesced and a coalesced (shared-memory) matrix transpose, and times a naive matrix multiplication.

This README documents one run on a local NVIDIA GPU under Windows.

---

## 1. Aim

To compare the execution time of uncoalesced and coalesced matrix transpose kernels, run a naive matrix multiplication, and verify all GPU results against a CPU reference.

## 2. Objectives

- Verify the NVIDIA driver, CUDA compiler and C++ compiler.
- Compile `exp6.cu` for the installed GPU architecture.
- Time kernels with CUDA events and compute bandwidth (GB/s) and GFLOPS.
- Calculate the speedup of the coalesced transpose.
- Confirm that every kernel result passes verification.

## 3. Environment and Tools

| Component | Observed details |
|---|---|
| Operating system | Windows (PowerShell and Developer Command Prompt) |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16311 MiB |
| Compute capability | 12.0 |
| Driver | NVIDIA-SMI / KMD 616.92, driver model WDDM |
| CUDA (driver) | 13.4 |
| CUDA compiler | nvcc release 13.4, V13.4.92 |
| nvcc location | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe` |
| Host C++ compiler | MSVC 19.52.37029 (Visual Studio 2026 Community, Developer Command Prompt v18.12.0) |
| Compile flags | `-O2 -arch=sm_120` |
| Project folder | `C:\Users\PowerX\Documents\Experiment6_CUDA` |

**Configuration note:** `cl` was not found from plain PowerShell (`where.exe cl` returned no match), so compilation was done from the Visual Studio Developer Command Prompt. The GPU also drives the Windows display, so desktop applications were using it during the run.

## 4. Commands Used

### 4.1 Check the GPU and CUDA compiler (PowerShell)

```powershell
nvidia-smi
nvcc --version
where.exe nvcc
where.exe cl
```

Shows the GPU, driver and CUDA version, and whether the compilers are on the PATH.

### 4.2 Open the Developer Command Prompt

```powershell
cmd.exe /k '"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -arch=x64'
where cl
cl
```

Adds the MSVC compiler to the PATH. `cl` printed its version, which confirms it is available.

### 4.3 Choose the GPU architecture

```bat
nvcc --list-gpu-arch
```

The list includes `compute_120`, matching compute capability 12.0, so `sm_120` was used.

### 4.4 Create the project and compile

```bat
cd /d "%USERPROFILE%\Documents"
mkdir Experiment6_CUDA
cd Experiment6_CUDA
notepad exp6.cu
nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe
```

`exp6.cu` contains the three kernels from the lab manual: `transposeNaive`, `transposeCoalesced` and `matMulNaive`.

### 4.5 Run

```bat
exp6.exe
```

Default sizes are N = 4096 for the transpose and N = 1024 for the matrix multiplication.

## 5. Execution Screenshots

### Screenshot 1 — GPU, driver and nvcc version (PowerShell)

<img width="1879" height="954" alt="01_powershell_nvidia_smi_nvcc_version" src="https://github.com/user-attachments/assets/fc47f00e-aab0-4926-8e57-f40b46111cc1" />


### Screenshot 2 — Developer prompt, `cl` check and `nvidia-smi`

<img width="1907" height="956" alt="02_dev_prompt_cl_check_and_nvidia_smi" src="https://github.com/user-attachments/assets/165169b7-0a64-413d-8f48-4ed2fb188d3e" />


### Screenshot 3 — Architecture list, project folder and compile

<img width="1796" height="809" alt="03_nvcc_arch_list_project_folder_and_compile" src="https://github.com/user-attachments/assets/ef748252-f9ee-475e-9a44-01c2b82ad99a" />


### Screenshot 4 — Program output

<img width="855" height="483" alt="04_exp6_output_transpose_and_matmul" src="https://github.com/user-attachments/assets/3b4bc6c3-edfd-4fb9-91de-a0713637d66f" />


## 6. Performance Graphs

The graphs are drawn from the values printed in Screenshot 4.

### Figure 1 — Transpose execution time

<img width="1400" height="1000" alt="fig1_transpose_time" src="https://github.com/user-attachments/assets/859c8759-6cdd-41cf-b1f1-55e2c1d8f716" />


### Figure 2 — Transpose effective bandwidth

<img width="1400" height="1000" alt="fig2_transpose_bandwidth" src="https://github.com/user-attachments/assets/d3df7c88-4067-41d5-92ce-70df62cf028e" />


### Figure 3 — Kernel execution time summary

<img width="1600" height="1000" alt="fig3_kernel_time_summary" src="https://github.com/user-attachments/assets/93c48e57-6eed-45ba-8037-e41dca98b1a9" />


## 7. Observed Results

| Kernel | Matrix size N | Time (ms) | Speedup | Bandwidth / GFLOPS | Result |
|---|---:|---:|---:|---:|:---:|
| Transpose: uncoalesced | 4096 | 0.791 | 1.00x (baseline) | 169.6 GB/s | PASS |
| Transpose: coalesced | 4096 | 0.418 | 1.89x | 320.9 GB/s | PASS |
| Naive matrix multiplication | 1024 | 1.362 | — | 1576.8 GFLOPS | PASS |

**GPU model:** NVIDIA GeForce RTX 5060 Ti  **Compute capability:** 12.0

### Calculated comparison (coalesced vs uncoalesced)

| Metric | Formula | Result |
|---|---|---:|
| Speedup | t_uncoalesced / t_coalesced | 1.89x |
| Time reduction | (t_un − t_co) / t_un × 100 | 47.16% |
| Bandwidth increase | (BW_co − BW_un) / BW_un × 100 | 89.21% |

### Meaning of the results

- **Effective bandwidth:** 2 × N × N × 4 bytes divided by time (one read and one write of every float).
- **GFLOPS:** 2 × N³ operations divided by time.
- **Speedup:** How many times faster the coalesced kernel is.

## 8. Analysis

- **Transpose:** The uncoalesced kernel writes with a stride of N elements, while the coalesced kernel stages a 32 × 32 tile in shared memory so both the read and the write are contiguous. This gave 1.89x speedup in this run.
- **Naive matmul:** Each thread performs about one global load per floating-point operation, with no data reuse through shared memory. Tiling is the next optimisation.

## 9. Important Notes

1. Only one run was captured. The manual asks for at least three, so the graphs show a single measurement.
2. The transpose and matmul use different sizes and workloads, so their times should not be compared directly.
3. The matmul has no optimised version in this experiment, so no speedup is reported for it.
4. Background desktop applications were using the GPU and may affect timings slightly.
5. The sample output in the manual is from a different GPU and is illustrative only.

## 10. Conclusion

The coalesced transpose ran in **0.418 ms** against **0.791 ms** for the uncoalesced version, a **1.89x speedup** that raised effective bandwidth from **169.6 GB/s** to **320.9 GB/s**. The naive matrix multiplication reached **1576.8 GFLOPS** in 1.362 ms, and all three kernels passed verification.

---

**End of Experiment 6**
