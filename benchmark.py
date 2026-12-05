"""
Reproducible Benchmark Suite: AoS vs. SoA Memory Layout Optimization in Python.

Measures median wall-clock latency (ms), throughput (particles/sec), and memory
footprint across four data layouts and four HPC-inspired kernels:
  1. step_kinematics      (3D velocity + position integration)
  2. total_kinetic_energy (4-field reduction over active particles)
  3. count_above_height   (field-selective scan over y and active)
  4. random_particle_read (random-access read of all fields per particle)
"""

from __future__ import annotations

import csv
import gc
import json
import os
import platform
import statistics
import time
from typing import Callable, Dict, List

import numpy as np

from src.particle_layouts import (
    ParticleAoSList,
    ParticleAoSStructured,
    ParticleSoA,
    ParticleSoAInPlace,
    generate_particle_data,
)

SIZES = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
# Keep AoS Python list reasonable at 1M by using fewer repeats there
REPEATS_NUMPY = 9
REPEATS_PYTHON_SMALL = 5
REPEATS_PYTHON_LARGE = 3


def time_callable(fn: Callable[[], object], repeats: int, warmup: int = 1) -> float:
    """Return median elapsed time in milliseconds."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1000.0)
    return statistics.median(samples)


def run_benchmarks() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    rng = np.random.default_rng(2026)

    for n in SIZES:
        print(f"Benchmarking N = {n:,} ...")
        data = generate_particle_data(n=n, seed=42, active_ratio=0.85)
        rand_indices = rng.integers(0, n, size=min(20_000, n))

        builders = [
            ("AoS_Python_List", ParticleAoSList.from_arrays, True),
            ("AoS_NumPy_Structured", ParticleAoSStructured.from_arrays, False),
            ("SoA_NumPy_Naive", ParticleSoA.from_arrays, False),
            ("SoA_NumPy_InPlace", ParticleSoAInPlace.from_arrays, False),
        ]

        for layout_name, builder, is_python in builders:
            gc.collect()
            model = builder(*data)
            mem_mb = model.estimated_bytes() / (1024.0 * 1024.0)
            reps = (
                (REPEATS_PYTHON_LARGE if n >= 250_000 else REPEATS_PYTHON_SMALL)
                if is_python
                else REPEATS_NUMPY
            )

            t_step = time_callable(lambda: model.step_kinematics(0.016), repeats=reps, warmup=1)
            t_ke = time_callable(lambda: model.total_kinetic_energy(), repeats=reps, warmup=1)
            t_height = time_callable(lambda: model.count_above_height(100.0), repeats=reps, warmup=1)
            t_rand = time_callable(lambda: model.random_particle_read(rand_indices), repeats=reps, warmup=1)

            throughput_m_per_s = (n / (t_step / 1000.0)) / 1e6

            row = {
                "n": n,
                "layout": layout_name,
                "memory_mb": round(mem_mb, 3),
                "step_ms": round(t_step, 4),
                "ke_ms": round(t_ke, 4),
                "height_scan_ms": round(t_height, 4),
                "random_read_ms": round(t_rand, 4),
                "step_throughput_m_per_s": round(throughput_m_per_s, 3),
            }
            rows.append(row)
            print(
                f"  {layout_name:<22} | mem={mem_mb:7.2f} MB | "
                f"step={t_step:8.3f} ms | ke={t_ke:8.3f} ms | "
                f"scan={t_height:8.3f} ms | rand={t_rand:7.3f} ms"
            )
            del model
            gc.collect()

    return rows


def main() -> None:
    os.makedirs("results", exist_ok=True)
    rows = run_benchmarks()

    csv_path = os.path.join("results", "benchmark_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "rows": rows,
    }
    json_path = os.path.join("results", "summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
