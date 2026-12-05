# HPC Data Structure Optimization: AoS vs. SoA in Python

**Course:** MSCS-532-B01: Algorithms and Data Structures (University of the Cumberlands)  
**Author:** Samrat Kafle  
**Reference Study:** Azad, M. A. K., Iqbal, N., Hassan, F., & Roy, P. (2023). *An Empirical Study of High Performance Computing (HPC) Performance Bugs* (IEEE/ACM MSR 2023).

## Overview

This repository demonstrates **memory layout transformation from Array of Structures (AoS) to Structure of Arrays (SoA)** combined with **branchless in-place buffer reuse** on a 3D particle kinematics workload in Python.

Four data-layout implementations are benchmarked across $N = 10{,}000$ to $1{,}000{,}000$ particles:

1. `ParticleAoSList`: Standard Python object list (heap pointer chasing + scalar loop baseline).
2. `ParticleAoSStructured`: Contiguous NumPy structured array (64-byte aligned records, strided field access).
3. `ParticleSoA`: Contiguous NumPy column arrays (unit-stride reads, naive boolean-mask expressions).
4. `ParticleSoAInPlace`: Contiguous NumPy column arrays with pre-allocated scratch buffers and `out=` ufuncs (zero per-step heap allocations).

## Key Results ($N = 1{,}000{,}000$ Particles)

| Layout | Memory (MB) | Kinematics Step (ms) | Kinetic Energy (ms) | Height Scan (ms) | Random Read 20k (ms) |
|---|---:|---:|---:|---:|---:|
| AoS (Python Objects) | 370.45 | 315.82 | 208.95 | 112.05 | 13.46 |
| AoS (NumPy Structured) | 61.04 | 164.16 | 47.54 | 9.37 | 3.96 |
| SoA (NumPy Naive) | 54.36 | 77.24 | 23.33 | 1.27 | 2.55 |
| **SoA (NumPy In-Place)** | **77.25** | **18.10** | **8.14** | **1.30** | **2.72** |

- **100.1x** peak kinematics speedup at $N = 50{,}000$ inside L3 cache (`0.188 ms` vs. `18.802 ms`, `266.2M particles/s`), and **17.45x** at $N = 1{,}000{,}000$ (`18.10 ms` vs. `315.82 ms`).
- Against NumPy AoS Structured at $N = 1{,}000{,}000$, `SoA_NumPy_InPlace` achieves **9.07x** faster kinematics and **7.20x** faster height scanning (`SoA_NumPy_Naive` reaches **7.40x** on height scanning).
- **6.8x** lower base memory footprint for SoA vs. Python object AoS (`54.36 MB` vs. `370.45 MB`).

## Running Tests and Benchmarks

```bash
# Run numerical equivalence and memory footprint tests
pytest -v

# Run full benchmark suite (writes results/benchmark_results.csv and results/summary.json)
python benchmark.py

# Regenerate diagrams and charts in figures/
python generate_figures.py
```

## Repository Structure

```text
hpc-soa-optimization/
├── pytest.ini                # Configures pythonpath = . for direct pytest runs
├── src/
│   ├── __init__.py
│   └── particle_layouts.py   # All 4 layout implementations + data generator
├── tests/
│   └── test_particle_layouts.py  # Pytest equivalence & memory tests
├── benchmark.py              # Reproducible multi-scale benchmark suite
├── generate_figures.py       # Architectural diagram + benchmark charts
├── make_screenshots.py       # Code & terminal screenshot generator
├── results/                  # Raw CSV + JSON benchmark data
├── figures/                  # High-resolution PNG diagrams and charts
└── screenshots/              # Code, pytest, and benchmark execution screenshots
```
