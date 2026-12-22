# Experiment 7: GPU Profiling and Memory Transfer Optimization

## Baseline vs Optimized GPU Execution Using Pinned Memory and CUDA Streams

**Memory Systems and Synchronization Lab Coursework — KLE Technological University**

This experiment studies GPU performance using CUDA profiling. It compares a baseline GPU workload using pageable memory and a single CUDA stream with an optimized workload using pinned memory and two CUDA streams.

The experiment measures execution time, GPU utilization, memory transfer time, kernel execution time, and copy-compute overlap to understand how memory optimization improves GPU performance.

This README documents one experimental run on an NVIDIA GeForce RTX 5060 Ti under Windows.

---

## 1. Aim

To analyze GPU workload performance using CUDA profiling and improve execution efficiency by using pinned memory and multiple CUDA streams.

## 2. Objectives

- Execute a baseline GPU workload using pageable memory and one CUDA stream.
- Execute an optimized workload using pinned memory and two CUDA streams.
- Measure total execution time and throughput.
- Analyze GPU utilization and idle time using CUDA profiler traces.
- Compare memory transfer time and kernel execution time.
- Understand how overlapping memory transfers and computation improves GPU performance.
- Calculate the speedup achieved by the optimized implementation.

## 3. Environment and Tools

| Component | Observed details |
|---|---|
| Operating System | Windows 11 |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB |
| Programming Language | Python |
| GPU Computing Platform | CUDA |
| GPU Profiling | PyTorch CUDA Profiler / Kineto |
| GPU Monitoring | NVIDIA-SMI |
| Baseline Memory | Pageable Memory |
| Optimized Memory | Pinned Memory |
| CUDA Streams | 1 (Baseline), 2 (Optimized) |
| Batch Size | 67 MB |
| Number of Batches | 200 |
| Project Folder | Experiment7_GPU_Profiling |

**Configuration note:** Both implementations were executed on the same NVIDIA GPU with the same batch size and number of batches to make the performance comparison meaningful.

---

## 4. Commands Used

### 4.1 Navigate to the project folder

```bat
cd /d "%USERPROFILE%\Documents\Experiment7_GPU_Profiling"
```

This opens the directory containing the Python scripts and profiling files.

### 4.2 Execute the baseline workload

```bat
python gpu_workload.py --mode baseline --profile
```

The baseline implementation uses pageable host memory and a single CUDA stream.

The program performs 200 batches of 67 MB and records the execution time and GPU profiling trace.

Output file:

`trace_baseline.json`

### 4.3 Execute the optimized workload

```bat
python gpu_workload.py --mode optimized --profile
```

The optimized implementation uses pinned host memory and two CUDA streams.

Pinned memory allows faster and asynchronous data transfers between CPU and GPU. Two CUDA streams allow memory transfers and GPU computation to overlap.

Output file:

`trace_optimized.json`

### 4.4 Analyze the baseline and optimized traces

```bat
python analyze_trace.py trace_baseline.json trace_optimized.json
```

This script analyzes the profiler traces and compares:

- Total profiled window time.
- GPU kernel busy time.
- GPU utilization.
- Memory copy time.
- Copy and kernel overlap.
- GPU idle gaps.
- Kernel execution details.

### 4.5 Analyze the baseline trace separately

```bat
python analyze_trace.py trace_baseline.json
```

This displays the profiling information for the baseline implementation.

### 4.6 Monitor GPU utilization using NVIDIA-SMI

```bat
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
```

For the optimized implementation:

```bat
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
```

These commands record GPU utilization and GPU memory usage at regular intervals.

---

## 5. Execution Screenshots

The following screenshots show the actual execution of the baseline and optimized GPU workloads and their profiling results.

### Screenshot 1 — Baseline GPU workload execution

![Baseline GPU execution](screenshots/01_baseline_execution.png)

### Screenshot 2 — Optimized GPU workload execution

![Optimized GPU execution](screenshots/02_optimized_execution.png)

### Screenshot 3 — Baseline profiler analysis

![Baseline profiler output](screenshots/03_baseline_profiler_output.png)

### Screenshot 4 — Optimized profiler analysis

![Optimized profiler output](screenshots/04_optimized_profiler_output.png)

### Screenshot 5 — Baseline and optimized comparison summary

![Comparison summary](screenshots/05_comparison_summary.png)

### Screenshot 6 — GPU monitoring using NVIDIA-SMI

![GPU monitoring commands](screenshots/06_gpu_monitoring_commands.png)

---

## 6. Performance Graphs

The following graphs compare the performance of the baseline and optimized implementations using the measured experimental results.

### Figure 1 — Total execution time comparison

![Total execution time](graphs/fig1_total_execution_time.png)

The baseline implementation takes 3.934 seconds, whereas the optimized implementation takes 1.949 seconds to process 200 batches.

The optimized implementation achieves approximately 2.02x speedup.

### Figure 2 — GPU utilization and idle time comparison

![GPU utilization and idle time](graphs/fig2_gpu_utilization_idle_time.png)

The optimized implementation increases GPU utilization from 47.1% to 87.3%.

The total idle gap time decreases from 88.11 ms to 0 ms in the captured profiler window.

This indicates better GPU utilization and reduced idle periods.

### Figure 3 — Profiler timeline breakdown

![Profiler timeline](graphs/fig3_profiler_timeline.png)

This graph compares the time spent in GPU kernel execution, memory copying, and copy-compute overlap.

The optimized implementation achieves 39.45 ms of copy and kernel overlap, compared with 0 ms in the baseline implementation.

---

## 7. Observed Results

### 7.1 Overall execution comparison

| Metric | Baseline | Optimized |
|---|---:|---:|
| GPU | RTX 5060 Ti | RTX 5060 Ti |
| Memory type | Pageable | Pinned |
| CUDA streams | 1 | 2 |
| Batch size | 67 MB | 67 MB |
| Number of batches | 200 | 200 |
| Total execution time | 3.934 s | 1.949 s |
| Time per batch | 19.67 ms | 9.74 ms |
| Throughput | 50.8 batches/s | 102.6 batches/s |
| Checksum | 4.198830e+09 | 4.198830e+09 |

### 7.2 GPU profiling comparison

| Metric | Baseline | Optimized |
|---|---:|---:|
| Profiled window | 192.53 ms | 105.07 ms |
| Kernel busy time | 90.77 ms | 91.68 ms |
| GPU utilization | 47.1% | 87.3% |
| Copy busy time | 96.47 ms | 49.88 ms |
| Copy/kernel overlap | 0 ms | 39.45 ms |
| Idle gaps | 9 | 0 |
| Total idle gap time | 88.11 ms | 0 ms |

**Note:** Profiled window measurements are from the CUDA profiler traces and are different from the total workload execution times.

### 7.3 Calculated performance comparison

| Metric | Formula | Result |
|---|---|---:|
| Speedup | Baseline time / Optimized time | 2.02x |
| Execution time reduction | (3.934 - 1.949) / 3.934 × 100 | 50.46% |
| Throughput improvement | (102.6 - 50.8) / 50.8 × 100 | 101.97% |
| GPU utilization improvement | 87.3 - 47.1 | 40.2 percentage points |

### Meaning of the results

- **Speedup:** The optimized workload completes approximately 2.02 times faster than the baseline.
- **Pinned memory:** Allows more efficient asynchronous data transfer between the CPU and GPU.
- **CUDA streams:** Allow multiple GPU operations to execute with possible overlap.
- **GPU utilization:** Measures how effectively the GPU is being used.
- **Copy-compute overlap:** Indicates that memory transfer and GPU computation are happening simultaneously.
- **Idle gaps:** Represent periods when the GPU has no recorded active work in the profiled timeline.

---

## 8. Analysis

### 8.1 Baseline implementation

The baseline implementation uses pageable host memory and a single CUDA stream.

In this implementation, memory transfers and GPU computation have limited opportunity to overlap.

The profiler recorded:

- GPU utilization of 47.1%.
- Memory copy time of 96.47 ms.
- 9 idle gaps.
- 0 ms copy-compute overlap.

### 8.2 Optimized implementation

The optimized implementation uses pinned host memory and two CUDA streams.

Pinned memory improves the ability to perform asynchronous memory transfers. Multiple CUDA streams allow memory transfers and computation to overlap when dependencies and hardware resources permit.

The profiler recorded:

- GPU utilization of 87.3%.
- Memory copy time of 49.88 ms.
- 0 idle gaps.
- 39.45 ms copy-compute overlap.

### 8.3 Overall comparison

The optimized implementation reduced the total execution time from 3.934 seconds to 1.949 seconds.

It also increased GPU utilization and reduced memory copy time.

The experiment demonstrates that using pinned memory and multiple CUDA streams can improve GPU workload performance by reducing unnecessary waiting between memory transfers and computation.

---

## 9. Important Notes

1. The experiment was performed on an NVIDIA GeForce RTX 5060 Ti.
2. Both implementations processed 200 batches of 67 MB.
3. The baseline used pageable memory and one CUDA stream.
4. The optimized implementation used pinned memory and two CUDA streams.
5. The checksum was identical in both executions, indicating that the calculated workload results matched.
6. The profiler measurements and total workload execution times represent different measurement windows and should not be directly mixed.
7. GPU utilization and execution time can vary depending on background GPU activity.
8. The results represent the captured experimental run and may vary on other GPU hardware.

---

## 10. Conclusion

The experiment successfully compared baseline and optimized GPU execution using CUDA profiling.

The baseline implementation completed 200 batches in **3.934 seconds**, while the optimized implementation completed the same workload in **1.949 seconds**.

This achieved approximately **2.02x speedup** and reduced total execution time by **50.46%**.

GPU utilization also increased from **47.1% to 87.3%**, while copy-compute overlap increased from **0 ms to 39.45 ms**.

Therefore, the experiment demonstrates that pinned memory and multiple CUDA streams can improve GPU utilization and reduce execution time through more efficient memory transfers and overlapping computation.

---

**End of Experiment 7**
