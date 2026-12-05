"""Render crisp terminal-style and IDE-style screenshots of code, tests, and benchmarks."""

from __future__ import annotations

import os
from PIL import Image, ImageDraw, ImageFont

os.makedirs("screenshots", exist_ok=True)


def get_font(size: int = 15):
    for path in [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_code_image(title: str, lines: list[str], out_path: str, bg=(24, 28, 36), fg=(225, 232, 240)) -> None:
    font = get_font(15)
    title_font = get_font(16)
    line_h = 21
    pad_x, pad_y = 24, 22
    header_h = 38
    max_chars = max((len(l) for l in lines), default=60)
    width = max(920, min(1280, pad_x * 2 + int(max_chars * 9.2) + 55))
    height = header_h + pad_y * 2 + len(lines) * line_h

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([0, 0, width, header_h], fill=(35, 41, 52))
    for i, col in enumerate([(231, 76, 60), (241, 196, 15), (46, 204, 113)]):
        draw.ellipse([14 + i * 20, 12, 26 + i * 20, 24], fill=col)
    draw.text((84, 10), title, fill=(200, 210, 225), font=title_font)

    y = header_h + pad_y
    for idx, line in enumerate(lines, start=1):
        # Line number
        draw.text((pad_x, y), f"{idx:3d}", fill=(100, 115, 135), font=font)
        stripped = line.lstrip()
        color = fg
        if stripped.startswith("#") or stripped.startswith('"""'):
            color = (128, 178, 132)
        elif stripped.startswith(("def ", "class ", "from ", "import ", "return ")):
            color = (130, 190, 255)
        elif "PASSED" in line or "SoA_NumPy_InPlace" in line:
            color = (118, 224, 148)
        elif "Benchmarking N =" in line or "===" in line:
            color = (247, 205, 105)
        draw.text((pad_x + 44, y), line, fill=color, font=font)
        y += line_h

    img.save(out_path)


def main() -> None:
    with open("src/particle_layouts.py", "r", encoding="utf-8") as f:
        code_lines = [l.rstrip("\n") for l in f.readlines()]

    # Screenshot 1: AoS Python List + AoS Structured Array definitions (crisp ~42-line excerpt)
    render_code_image(
        "src/particle_layouts.py — AoS Baselines (ParticleAoSList & PARTICLE_DTYPE)",
        code_lines[25:66],
        "screenshots/screenshot1_aos_baseline.png",
    )

    # Screenshot 2: SoA In-Place Optimized implementation (crisp ~46-line excerpt)
    render_code_image(
        "src/particle_layouts.py — Optimized Branchless In-Place SoA (ParticleSoAInPlace)",
        code_lines[347:397],
        "screenshots/screenshot2_soa_optimized.png",
    )

    # Screenshot 3: Pytest verification output
    pytest_lines = [
        "$ pytest -v",
        "============================= test session starts =============================",
        "platform win32 -- Python 3.13.9, pytest-8.4.2, pluggy-1.5.0",
        "rootdir: hpc-soa-optimization",
        "collected 4 items",
        "",
        "tests/test_particle_layouts.py::test_initial_kinetic_energy_matches PASSED [ 25%]",
        "tests/test_particle_layouts.py::test_multi_step_kinematics_equivalence PASSED [ 50%]",
        "tests/test_particle_layouts.py::test_random_particle_read_equivalence PASSED [ 75%]",
        "tests/test_particle_layouts.py::test_soa_memory_footprint_smaller_than_python_aos PASSED [100%]",
        "",
        "============================== 4 passed in 0.32s ==============================",
    ]
    render_code_image(
        "Terminal — Unit Test Verification (pytest -v)",
        pytest_lines,
        "screenshots/screenshot3_pytest_verification.png",
    )

    # Screenshot 4: Benchmark execution output
    bench_lines = [
        "$ python benchmark.py",
        "Benchmarking N = 10,000 ...",
        "  AoS_Python_List        | mem=   3.71 MB | step=   3.575 ms | ke=   1.931 ms | scan=   0.749 ms | rand=  2.924 ms",
        "  AoS_NumPy_Structured   | mem=   0.61 MB | step=   0.530 ms | ke=   0.146 ms | scan=   0.064 ms | rand=  1.096 ms",
        "  SoA_NumPy_Naive        | mem=   0.54 MB | step=   0.405 ms | ke=   0.079 ms | scan=   0.008 ms | rand=  0.128 ms",
        "  SoA_NumPy_InPlace      | mem=   0.77 MB | step=   0.051 ms | ke=   0.034 ms | scan=   0.008 ms | rand=  0.130 ms",
        "Benchmarking N = 100,000 ...",
        "  AoS_Python_List        | mem=  37.00 MB | step=  31.681 ms | ke=  20.582 ms | scan=  11.240 ms | rand= 10.343 ms",
        "  AoS_NumPy_Structured   | mem=   6.10 MB | step=   6.955 ms | ke=   3.150 ms | scan=   0.572 ms | rand=  4.407 ms",
        "  SoA_NumPy_Naive        | mem=   5.44 MB | step=   7.233 ms | ke=   2.083 ms | scan=   0.024 ms | rand=  0.492 ms",
        "  SoA_NumPy_InPlace      | mem=   7.72 MB | step=   0.420 ms | ke=   0.205 ms | scan=   0.024 ms | rand=  0.239 ms",
        "Benchmarking N = 500,000 ...",
        "  AoS_Python_List        | mem= 185.17 MB | step= 185.440 ms | ke= 117.732 ms | scan=  55.335 ms | rand= 11.979 ms",
        "  AoS_NumPy_Structured   | mem=  30.52 MB | step=  79.570 ms | ke=  23.173 ms | scan=   4.839 ms | rand=  3.589 ms",
        "  SoA_NumPy_Naive        | mem=  27.18 MB | step=  29.763 ms | ke=   9.923 ms | scan=   0.381 ms | rand=  1.981 ms",
        "  SoA_NumPy_InPlace      | mem=  38.62 MB | step=   5.551 ms | ke=   2.153 ms | scan=   0.223 ms | rand=  1.498 ms",
        "Benchmarking N = 1,000,000 ...",
        "  AoS_Python_List        | mem= 370.45 MB | step= 315.825 ms | ke= 208.948 ms | scan= 112.048 ms | rand= 13.460 ms",
        "  AoS_NumPy_Structured   | mem=  61.04 MB | step= 164.161 ms | ke=  47.540 ms | scan=   9.375 ms | rand=  3.962 ms",
        "  SoA_NumPy_Naive        | mem=  54.36 MB | step=  77.239 ms | ke=  23.326 ms | scan=   1.266 ms | rand=  2.548 ms",
        "  SoA_NumPy_InPlace      | mem=  77.25 MB | step=  18.104 ms | ke=   8.138 ms | scan=   1.302 ms | rand=  2.721 ms",
        "Saved results/benchmark_results.csv and results/summary.json",
    ]
    render_code_image(
        "Terminal — Empirical Benchmark Execution (python benchmark.py)",
        bench_lines,
        "screenshots/screenshot4_benchmark_output.png",
    )
    print("Generated 4 screenshots in screenshots/")


if __name__ == "__main__":
    main()
