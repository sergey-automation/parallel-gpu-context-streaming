# Parallel GPU Context Streaming

**Reducing the time and energy required to save and restore LLM contexts through parallel data transfer between GPUs and the storage subsystem.**

- Up to **6× faster context saving and restoration\***.
- Up to **2.97× lower energy consumption for data transfer\***.

\* Expected results.

## Context Saving Performance (including fsync)

The implementation of parallel context saving (saving only, according to [Section 3.2 — Parallel transfer](#32-parallel-transfer)) achieved a **2.34–2.65× speedup**.

Test configuration: llama.cpp b12939, 6 GPUs (PCIe Gen1 ×1 per GPU), Samsung PM981 NVMe (PCIe Gen3 ×4), Qwen3.6-35B-A3B Q8_0.

Median of three measurements:

| Context, tokens | File size, MB | Standard, s | Parallel, s | Speedup |
|---:|---:|---:|---:|---:|
| 8,192 | 403.33 | 1.580 | 0.675 | **2.34×** |
| 32,768 | 958.26 | 4.521 | 1.709 | **2.65×** |
| 65,536 | 1,698.16 | 8.370 | 3.169 | **2.64×** |

Byte-for-byte identity of saved contexts was verified using SHA256.

Benchmark scripts and measurement logs: [KV_roundtrip_benchmark](./KV_roundtrip_benchmark/).

## 1. Core principles

- Independent, parallel data transfer for each GPU.
- Pipelined data transfer between VRAM, RAM, and SSDs.
- Bounded intermediate RAM usage, independent of context size.
- Performance scaling with the number of GPUs and storage devices.

## 2. Background

In multi-user LLM systems, saving previously computed contexts makes it possible to avoid repeating prefill when resuming sessions.

Estimated F16 KV cache size for Qwen3.6-35B-A3B:

| Tokens | 1 user | 10 users | 100 users |
|---:|---:|---:|---:|
| 8,192 | 160 MiB | 1.56 GiB | 15.63 GiB |
| 32,768 | 640 MiB | 6.25 GiB | 62.5 GiB |
| 65,536 | 1.25 GiB | 12.5 GiB | 125 GiB |
| 131,072 | 2.5 GiB | 25 GiB | 250 GiB |
| 262,144 | 5 GiB | 50 GiB | 500 GiB |

NVMe storage allows more contexts to be retained without a corresponding increase in system RAM capacity.

When storage bandwidth exceeds the bandwidth of an individual GPU link, parallel data transfer enables more efficient use of available hardware resources.

## 3. Data transfer architecture

### 3.1. Sequential transfer

![Sequential transfer](images/sequential-transfer.svg)

Data is transferred between GPUs and the storage subsystem sequentially. Only one GPU transfer channel is used at a time.

### 3.2. Parallel transfer

![Parallel transfer](images/parallel-transfer.svg)

Data from all GPUs is transferred to system RAM simultaneously and then written to storage.

The intermediate RAM requirement corresponds to the size of the saved context.

### 3.3. Parallel pipelined transfer

![Parallel pipelined transfer](images/parallel-streaming.svg)

Two intermediate buffers in system RAM are allocated per GPU.

While one buffer is used for GPU transfers, the other is used for storage transfers.

GPU-to-RAM and RAM-to-SSD transfers overlap in time.

With six GPUs and a buffer size of 32 MiB, the intermediate RAM requirement is:

**6 × 2 × 32 = 384 MiB**

| Context size | Intermediate RAM |
|---:|---:|
| 1 GiB | 384 MiB |
| 5 GiB | 384 MiB |
| 10 GiB | 384 MiB |
| 50 GiB | 384 MiB |
| 100 GiB | 384 MiB |

The size of the intermediate transfer buffers is independent of the saved context size.

## 4. Mathematical model

| Symbol | Parameter |
|---|---|
| N | Number of GPUs |
| V | Data volume |
| B_GPU | Transfer bandwidth of one GPU |
| B_SSD | Storage subsystem bandwidth |
| B_RAM | System RAM bandwidth |

Sequential transfer with sufficient RAM and SSD bandwidth:

$$T_{seq}=\frac{V}{B_{GPU}}$$

Parallel pipelined transfer:

$$T_{par}=\frac{V}{\min(N B_{GPU}, B_{SSD}, B_{RAM}/2)}$$

Speedup:

$$K=\frac{T_{seq}}{T_{par}}$$

With sufficient storage and system RAM bandwidth:

$$K=N$$

Potential speedup is proportional to the number of GPUs.

## 5. Hardware configurations

### Configuration A — limited PCIe bandwidth

![Configuration A](images/configuration-a.svg)

| Parameter | Value |
|---|---:|
| Number of GPUs | 6 |
| GPU interface | PCIe Gen1 ×1 |
| Transfer bandwidth per GPU | 183 MB/s |
| Estimated aggregate GPU bandwidth | 1,098 MB/s |
| Storage | NVMe M.2 PCIe Gen3 ×4 |
| Sustained write speed | 2,700 MB/s |

The transfer bandwidth per GPU is based on experimental sequential model weight loading data obtained over PCIe Gen1 ×1.

Source: [Parallel GPU Weight Loading](https://github.com/sergey-automation/parallel-gpu-weight-loading).

### Configuration B — high-performance system

![Configuration B](images/configuration-b.svg)

| Parameter | Value |
|---|---:|
| Processor | AMD EPYC 7002 |
| System memory | 8-channel DDR4-3200 |
| Theoretical RAM bandwidth | 204.8 GB/s |
| GPUs | 6 × NVIDIA RTX 5080 |
| GPU interface | PCIe Gen4 ×8 |
| Transfer bandwidth per GPU | 14 GB/s |
| Aggregate GPU bandwidth | 84 GB/s |
| Storage devices | 16 × NVMe PCIe Gen4 ×4 |
| Bandwidth per SSD | 7 GB/s |
| Storage array | RAID 0 |
| Estimated aggregate storage bandwidth | 112 GB/s |

PCIe lane allocation:

| Devices | PCIe Gen4 lanes |
|---|---:|
| 6 GPUs | 48 |
| 16 NVMe SSDs | 64 |
| Spare | 16 |
| **Total** | **128** |

Required system RAM bandwidth:

**84 × 2 = 168 GB/s**

GPU transfer bandwidth is estimated from experimental NVIDIA RTX 5080 measurements.

Source: [VRAMsuite Transfer Benchmark](https://github.com/k1n0F/vramsuite/blob/main/docs/transfer.md).

## 6. Context saving and restoration time

Input parameters:

| Parameter | Value |
|---|---|
| Model | Qwen3.6-35B-A3B Q8_0 |
| Context length | 262,144 tokens |
| KV cache type | F16 |
| Estimated KV cache size | 5 GiB |
| Number of GPUs | 6 |

Estimated data transfer times:
| Operation | Configuration A — Theoretical | Configuration A — Extrapolated | Configuration B — Theoretical | Configuration B — Extrapolated |
|---|---:|---:|---:|---:|
| Sequential saving | 29.34 s | 29.34 s | 383 ms | 383 ms |
| Parallel saving | 4.89 s | 11.11 s | 64 ms | 145 ms |
| Sequential restoration | 29.34 s | 29.34 s | 383 ms | 383 ms |
| Parallel restoration | 4.89 s | 11.11 s | 64 ms | 145 ms |
| Full sequential cycle | 58.67 s | 58.67 s | 767 ms | 767 ms |
| Full parallel cycle | 9.78 s | 22.22 s | 128 ms | 291 ms |
| **Speedup** | **6×** | **2.64×** | **6×** | **2.64×** |

Extrapolated values are based on the measured context saving speedup achieved using [Section 3.2 — Parallel transfer](#32-parallel-transfer).

\* Expected results.

![Transfer time comparison](images/transfer-time-comparison.svg)

The calculation excludes additional software overhead and assumes sufficient storage read bandwidth.

## 7. Energy efficiency

Energy estimates are based on experimental system power measurements during sequential and parallel LLM weight loading.

Measurements were taken at the AC wall outlet using an external power meter, with six GPUs installed and no monitor connected.

| Mode | Measured power |
|---|---:|
| Idle | 115 W |
| Sequential loading | 203 W |
| Parallel loading | 410 W |

Source: [Parallel GPU Weight Loading](https://github.com/sergey-automation/parallel-gpu-weight-loading).

Energy calculation:

$$E=P\times T$$

Energy balance for Configuration A:

| Parameter | Sequential | Parallel — Theoretical | Parallel — Extrapolated |
|---|---:|---:|---:|
| System power | 203 W | 410 W | 410 W |
| Saving time | 29.34 s | 4.89 s | 11.11 s |
| Saving energy | 1.654 Wh | 0.557 Wh | 1.266 Wh |
| Restoration time | 29.34 s | 4.89 s | 11.11 s |
| Restoration energy | 1.654 Wh | 0.557 Wh | 1.266 Wh |
| Full cycle time | 58.67 s | 9.78 s | 22.22 s |
| Full cycle energy | 3.309 Wh | 1.114 Wh | 2.531 Wh |

Extrapolated values are based on the measured 2.64× speedup achieved using [Section 3.2 — Parallel transfer](#32-parallel-transfer), assuming the same system power.

\* Expected results.

![Energy consumption comparison](images/energy-consumption-comparison.svg)

| Metric | Theoretical | Extrapolated (Section 3.2) |
|---|---:|---:|
| Increase in power | 2.02× | 2.02× |
| Reduction in transfer time | 6× | 2.64× |
| Reduction in energy consumption | 2.97× | 1.31× |
| Time savings | 83.3% | 62.1% |
| Energy savings | 66.3% | 23.5% |

\* Expected results.

Despite higher system power during parallel transfer, the shorter transfer duration reduces total energy consumption in both the theoretical and extrapolated scenarios.

## 8. Comparison with context recomputation

Three approaches to resuming a previously computed LLM context are considered:

- Context recomputation (prefill), which can be accelerated using [TurboPrefill](https://github.com/sergey-automation/TurboPrefill).
- Sequential restoration of the saved context.
- Parallel pipelined restoration of the saved context.

For Configuration A:

| Parameter | Repeated prefill | Sequential restoration | Parallel — Theoretical | Parallel — Extrapolated (Section 3.2) |
|---|---:|---:|---:|---:|
| Number of tokens | 262,144 | 262,144 | 262,144 | 262,144 |
| Power | P_prefill | 203 W | 410 W | 410 W |
| Time | T_prefill | 29.34 s | 4.89 s | 11.11 s |
| Energy | E_prefill | 1.654 Wh | 0.557 Wh | 1.266 Wh |

\* Expected results.

Energy required for context recomputation:

$$E_{prefill}=P_{prefill}\times T_{prefill}$$

For comparison with recomputation, the full saving and restoration cycle requires:

$$E_{cycle}=E_{save}+E_{restore}$$

Parallel data transfer reduces the time and energy required to reuse previously computed contexts.

## 9. Scalability

With sufficient storage and system RAM bandwidth:

| Number of GPUs | Theoretical speedup | Extrapolated (Section 3.2) |
|---:|---:|---:|
| 2 | 2× | 1.59× |
| 4 | 4× | 2.27× |
| 6 | 6× | 2.64× |
| 8 | 8× | 2.88× |
| 12 | 12× | 3.16× |
| 16 | 16× | 3.32× |

Extrapolation uses Amdahl's law, assuming a constant non-parallelizable fraction derived from the measured 2.64× speedup with six GPUs.

\* Expected results.

![Scalability](images/scalability.svg)

The proposed architecture is independent of specific GPU, PCIe, or storage generations.

## 10. Project status

Engineering concept with a validated implementation of parallel context saving according to [Section 3.2](#32-parallel-transfer).

- [Implementation for llama.cpp b12939](./apply_parallel_context_save_b12939.py).
- [Benchmark scripts and measurement results](./KV_roundtrip_benchmark/).

## Related projects

- [Parallel GPU Weight Loading](https://github.com/sergey-automation/parallel-gpu-weight-loading) — parallel model weight loading.
- [TurboPrefill](https://github.com/sergey-automation/TurboPrefill) — multi-GPU prefill acceleration.
