"""
Generate publication-quality diagrams and benchmark charts for the
MSCS-532 Final Project Report and PowerPoint Presentation.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

os.makedirs("figures", exist_ok=True)

COLORS = {
    "AoS_Python_List": "#C0392B",       # red
    "AoS_NumPy_Structured": "#E67E22",  # orange
    "SoA_NumPy_Naive": "#2980B9",       # blue
    "SoA_NumPy_InPlace": "#1E8449",     # green
}

LABELS = {
    "AoS_Python_List": "AoS (Python Objects)",
    "AoS_NumPy_Structured": "AoS (NumPy Structured)",
    "SoA_NumPy_Naive": "SoA (NumPy Naive)",
    "SoA_NumPy_InPlace": "SoA (NumPy In-Place)",
}


def make_memory_layout_diagram() -> None:
    """Figure 1: Architectural diagram comparing AoS vs SoA cache-line layout."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=200)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(
        5.25, 6.5,
        "Memory Layout Comparison: AoS (Python & Structured) vs. SoA (Contiguous)",
        ha="center", va="center", fontsize=13, fontweight="bold", color="#1B2631",
    )

    # --- Panel 1: AoS Python Objects ---
    ax.text(0.2, 5.85, "1. AoS — Python Object List (Pointer Chasing, ~360+ bytes/particle)", fontsize=10.5, fontweight="bold", color="#C0392B")
    ptr_x = [0.4, 1.5, 2.6, 3.7]
    for i, px in enumerate(ptr_x):
        ax.add_patch(patches.FancyBboxPatch((px, 5.2), 0.9, 0.42, boxstyle="round,pad=0.04", fc="#FADBD8", ec="#C0392B", lw=1.2))
        ax.text(px + 0.45, 5.41, f"ptr[{i}]", ha="center", va="center", fontsize=8.5, family="monospace")
    # Scattered heap objects
    heap_coords = [(5.3, 5.3), (7.6, 5.4), (6.1, 4.55), (8.4, 4.65)]
    for i, (hx, hy) in enumerate(heap_coords):
        ax.add_patch(patches.FancyBboxPatch((hx, hy), 1.9, 0.48, boxstyle="round,pad=0.04", fc="#FDEDEC", ec="#922B21", lw=1.1))
        ax.text(hx + 0.95, hy + 0.24, f"P[{i}]: __dict__\nx,y,z,vx,vy,vz,m", ha="center", va="center", fontsize=7.3, family="monospace")
        ax.annotate("", xy=(hx, hy + 0.24), xytext=(ptr_x[i] + 0.9, 5.38),
                    arrowprops=dict(arrowstyle="->", color="#922B21", lw=0.9, ls="--", connectionstyle="arc3,rad=0.08"))
    ax.text(0.4, 4.78, "Scattered heap allocations -> frequent L1/L2 cache misses + Python loop overhead", fontsize=8.5, color="#641E16", style="italic")

    # --- Panel 2: AoS NumPy Structured Array ---
    ax.text(0.2, 3.95, "2. AoS — NumPy Structured Array (Contiguous, 64-byte Stride per Particle)", fontsize=10.5, fontweight="bold", color="#D35400")
    fields = [("x", "#FDEBD0"), ("y", "#F5B041"), ("z", "#FDEBD0"), ("vx", "#FDEBD0"), ("vy", "#FDEBD0"), ("vz", "#FDEBD0"), ("m", "#FDEBD0"), ("act", "#F9E79F")]
    start_x = 0.4
    for p_idx in range(2):
        # Cache line bracket
        cl_x = start_x + p_idx * 4.85
        ax.add_patch(patches.Rectangle((cl_x - 0.04, 3.08), 4.68, 0.68, fc="none", ec="#D35400", lw=1.4, ls="--"))
        ax.text(cl_x + 2.3, 2.88, f"64-byte Cache Line {p_idx} (only ONE 'y' value loaded!)", ha="center", va="center", fontsize=8, color="#A04000")
        for f_idx, (fname, col) in enumerate(fields):
            bx = cl_x + f_idx * 0.58
            ax.add_patch(patches.Rectangle((bx, 3.16), 0.54, 0.52, fc=col, ec="#BA4A00", lw=1.0))
            ax.text(bx + 0.27, 3.42, f"{fname}{p_idx}", ha="center", va="center", fontsize=7.8, fontweight="bold" if fname == "y" else "normal", family="monospace")

    # --- Panel 3: SoA Contiguous Column Arrays ---
    ax.text(0.2, 2.25, "3. SoA — Contiguous Column Arrays (Unit Stride, 8 float64 Values per 64-byte Cache Line)", fontsize=10.5, fontweight="bold", color="#1E8449")
    # y array row
    ax.text(0.4, 1.66, "y[]:", ha="left", va="center", fontsize=9.5, fontweight="bold", family="monospace", color="#1E8449")
    ax.add_patch(patches.Rectangle((0.96, 1.32), 7.68, 0.68, fc="none", ec="#1E8449", lw=1.6, ls="--"))
    for i in range(8):
        bx = 1.02 + i * 0.95
        ax.add_patch(patches.Rectangle((bx, 1.40), 0.90, 0.52, fc="#D4EFDF", ec="#1E8449", lw=1.1))
        ax.text(bx + 0.45, 1.66, f"y[{i}]", ha="center", va="center", fontsize=8.5, fontweight="bold", family="monospace")
    ax.text(8.85, 1.66, "100% cache line\nuseful for y-scan\n+ SIMD vector load", ha="left", va="center", fontsize=8.3, color="#145A32", fontweight="bold")

    # vx array row
    ax.text(0.4, 0.72, "vx[]:", ha="left", va="center", fontsize=9.5, fontweight="bold", family="monospace", color="#2980B9")
    ax.add_patch(patches.Rectangle((0.96, 0.38), 7.68, 0.68, fc="none", ec="#2980B9", lw=1.4, ls="--"))
    for i in range(8):
        bx = 1.02 + i * 0.95
        ax.add_patch(patches.Rectangle((bx, 0.46), 0.90, 0.52, fc="#D6EAF8", ec="#2980B9", lw=1.0))
        ax.text(bx + 0.45, 0.72, f"vx[{i}]", ha="center", va="center", fontsize=8.5, family="monospace")
    ax.text(8.85, 0.72, "Other fields untouched\nwhen not needed\n(zero cache pollution)", ha="left", va="center", fontsize=8.3, color="#1B4F72")

    plt.tight_layout()
    plt.savefig("figures/fig1_memory_layout_diagram.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def make_scaling_chart(rows: List[Dict[str, object]]) -> None:
    """Figure 2: step_kinematics runtime (log scale) and speedup vs N."""
    sizes = sorted(list({int(r["n"]) for r in rows}))
    by_layout: Dict[str, Dict[int, Dict[str, object]]] = {}
    for r in rows:
        by_layout.setdefault(str(r["layout"]), {})[int(r["n"])] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)

    # Panel A: Runtime (ms) log scale
    for layout in ["AoS_Python_List", "AoS_NumPy_Structured", "SoA_NumPy_Naive", "SoA_NumPy_InPlace"]:
        ys = [float(by_layout[layout][n]["step_ms"]) for n in sizes]
        ax1.plot([n / 1000 for n in sizes], ys, marker="o", lw=2.2, color=COLORS[layout], label=LABELS[layout])
    ax1.set_yscale("log")
    ax1.set_title("A. Kinematics Step Latency (Log Scale)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Particle Count (Thousands)", fontsize=10)
    ax1.set_ylabel("Median Time per Step (ms, log)", fontsize=10)
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Panel B: Speedup of SoA In-Place over AoS Python List and AoS NumPy Structured
    sp_vs_py = [float(by_layout["AoS_Python_List"][n]["step_ms"]) / float(by_layout["SoA_NumPy_InPlace"][n]["step_ms"]) for n in sizes]
    sp_vs_struct = [float(by_layout["AoS_NumPy_Structured"][n]["step_ms"]) / float(by_layout["SoA_NumPy_InPlace"][n]["step_ms"]) for n in sizes]

    ax2.plot([n / 1000 for n in sizes], sp_vs_py, marker="s", lw=2.2, color="#1E8449", label="SoA In-Place vs. AoS Python List")
    ax2_r = ax2.twinx()
    ax2_r.plot([n / 1000 for n in sizes], sp_vs_struct, marker="^", lw=2.2, ls="--", color="#E67E22", label="SoA In-Place vs. AoS NumPy Struct")

    ax2.set_title("B. Speedup of Optimized SoA In-Place", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Particle Count (Thousands)", fontsize=10)
    ax2.set_ylabel("Speedup vs. Python AoS (x)", fontsize=10, color="#1E8449")
    ax2_r.set_ylabel("Speedup vs. NumPy AoS Struct (x)", fontsize=10, color="#D35400")
    ax2.grid(True, ls=":", alpha=0.5)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8.3, loc="lower right")

    plt.tight_layout()
    plt.savefig("figures/fig2_kinematics_scaling.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def make_workload_comparison(rows: List[Dict[str, object]]) -> None:
    """Figure 3: NumPy AoS Structured vs SoA Naive vs SoA In-Place across all 4 workloads at N=1,000,000."""
    target_n = 1_000_000
    subset = {str(r["layout"]): r for r in rows if int(r["n"]) == target_n}

    workloads = [
        ("Kinematics Step\n(6 fields)", "step_ms"),
        ("Kinetic Energy\n(4 fields)", "ke_ms"),
        ("Height Scan\n(y & active only)", "height_scan_ms"),
        ("Random Read\n(20k idx, 7 fields)", "random_read_ms"),
    ]
    layouts = ["AoS_NumPy_Structured", "SoA_NumPy_Naive", "SoA_NumPy_InPlace"]

    x = np.arange(len(workloads))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=200)
    for i, layout in enumerate(layouts):
        vals = [float(subset[layout][col]) for _, col in workloads]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=LABELS[layout], color=COLORS[layout], edgecolor="#2C3E50", lw=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_title(f"NumPy Layout Comparison Across Four Workloads (N = {target_n:,}, Lower is Better)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([w[0] for w in workloads], fontsize=9.5)
    ax.set_ylabel("Median Execution Time (ms)", fontsize=10)
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    plt.savefig("figures/fig3_workload_comparison.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def make_memory_and_throughput(rows: List[Dict[str, object]]) -> None:
    """Figure 4: Memory footprint at N=1M and Throughput scaling."""
    sizes = sorted(list({int(r["n"]) for r in rows}))
    by_layout: Dict[str, Dict[int, Dict[str, object]]] = {}
    for r in rows:
        by_layout.setdefault(str(r["layout"]), {})[int(r["n"])] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)

    # Panel A: Memory Footprint at N=1,000,000
    layouts = ["AoS_Python_List", "AoS_NumPy_Structured", "SoA_NumPy_Naive", "SoA_NumPy_InPlace"]
    mems = [float(by_layout[l][1_000_000]["memory_mb"]) for l in layouts]
    bars = ax1.bar([LABELS[l].replace(" (", "\n(") for l in layouts], mems, color=[COLORS[l] for l in layouts], edgecolor="#2C3E50", lw=0.7)
    for b, v in zip(bars, mems):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, f"{v:.1f} MB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. Memory Footprint at N = 1,000,000 Particles", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Estimated Memory (MB)", fontsize=10)
    ax1.grid(True, axis="y", ls=":", alpha=0.5)
    ax1.tick_params(axis="x", labelsize=8.5)

    # Panel B: Kinematics Throughput (Millions of particles / sec) for NumPy layouts
    for layout in ["AoS_NumPy_Structured", "SoA_NumPy_Naive", "SoA_NumPy_InPlace"]:
        tps = [float(by_layout[layout][n]["step_throughput_m_per_s"]) for n in sizes]
        ax2.plot([n / 1000 for n in sizes], tps, marker="o", lw=2.2, color=COLORS[layout], label=LABELS[layout])
    ax2.set_title("B. Kinematics Throughput (NumPy Layouts)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Particle Count (Thousands)", fontsize=10)
    ax2.set_ylabel("Throughput (Million Particles / sec)", fontsize=10)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(fontsize=8.8, loc="best")

    plt.tight_layout()
    plt.savefig("figures/fig4_memory_and_throughput.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def main() -> None:
    with open("results/summary.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    rows = meta["rows"]
    make_memory_layout_diagram()
    make_scaling_chart(rows)
    make_workload_comparison(rows)
    make_memory_and_throughput(rows)
    print("Generated all 4 figures in figures/")


if __name__ == "__main__":
    main()
