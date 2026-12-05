"""
HPC Data Structure Optimization Prototype: AoS vs. SoA Memory Layouts.

Demonstrates memory-layout transformation from Array of Structures (AoS) to
Structure of Arrays (SoA) with in-place buffer reuse for a 3D particle
kinematics workload, grounded in the HPC performance bug taxonomy of
Azad et al. (2023).

Four implementations are provided for controlled benchmarking:
  1. ParticleAoSList       - Standard Python objects (pointer-chasing baseline)
  2. ParticleAoSStructured - Contiguous NumPy structured array (interleaved fields)
  3. ParticleSoA           - Contiguous NumPy column arrays (naive expressions)
  4. ParticleSoAInPlace    - Contiguous NumPy column arrays with pre-allocated
                             scratch buffers (eliminates per-step allocations)
"""

from __future__ import annotations

import sys
from typing import List, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# 1. Baseline: Array of Structures (AoS) using Python objects
# ---------------------------------------------------------------------------

class Particle:
    """Single 3D particle stored as an individual heap-allocated Python object."""

    def __init__(
        self,
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        vz: float,
        mass: float,
        active: bool = True,
    ) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.vx = vx
        self.vy = vy
        self.vz = vz
        self.mass = mass
        self.active = active


class ParticleAoSList:
    """Array of Structures backed by a Python list of heap-allocated objects."""

    def __init__(self, particles: List[Particle]) -> None:
        self.particles = particles

    @classmethod
    def from_arrays(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        vz: np.ndarray,
        mass: np.ndarray,
        active: np.ndarray,
    ) -> "ParticleAoSList":
        particles = [
            Particle(
                float(x[i]),
                float(y[i]),
                float(z[i]),
                float(vx[i]),
                float(vy[i]),
                float(vz[i]),
                float(mass[i]),
                bool(active[i]),
            )
            for i in range(len(x))
        ]
        return cls(particles)

    def __len__(self) -> int:
        return len(self.particles)

    def step_kinematics(self, dt: float, gravity: float = -9.81, damping: float = 0.999) -> None:
        """Advance particle velocities and positions by one time step."""
        g_dt = gravity * dt
        for p in self.particles:
            if p.active:
                p.vx *= damping
                p.vy = (p.vy + g_dt) * damping
                p.vz *= damping
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.z += p.vz * dt

    def total_kinetic_energy(self) -> float:
        """Compute total kinetic energy 0.5 * m * (vx^2 + vy^2 + vz^2) of active particles."""
        total = 0.0
        for p in self.particles:
            if p.active:
                v2 = p.vx * p.vx + p.vy * p.vy + p.vz * p.vz
                total += 0.5 * p.mass * v2
        return total

    def count_above_height(self, y_threshold: float) -> int:
        """Field-selective scan: count active particles with y > y_threshold."""
        count = 0
        for p in self.particles:
            if p.active and p.y > y_threshold:
                count += 1
        return count

    def random_particle_read(self, indices: np.ndarray) -> float:
        """Random-access workload: read all fields of selected particles."""
        checksum = 0.0
        pts = self.particles
        for idx in indices:
            p = pts[int(idx)]
            checksum += p.x + p.y + p.z + p.vx + p.vy + p.vz + p.mass
        return checksum

    def estimated_bytes(self) -> int:
        """Estimate total memory footprint in bytes (list + objects + __dict__s)."""
        if not self.particles:
            return sys.getsizeof(self.particles)
        sample = self.particles[0]
        per_obj = (
            sys.getsizeof(sample)
            + sys.getsizeof(sample.__dict__)
            + sum(sys.getsizeof(v) for v in sample.__dict__.values())
        )
        return sys.getsizeof(self.particles) + len(self.particles) * per_obj


# ---------------------------------------------------------------------------
# 2. Intermediate: Array of Structures (AoS) using NumPy Structured Array
# ---------------------------------------------------------------------------

PARTICLE_DTYPE = np.dtype(
    [
        ("x", np.float64),
        ("y", np.float64),
        ("z", np.float64),
        ("vx", np.float64),
        ("vy", np.float64),
        ("vz", np.float64),
        ("mass", np.float64),
        ("active", np.bool_),
    ],
    align=True,
)


class ParticleAoSStructured:
    """Contiguous Array of Structures using a NumPy structured dtype (64-byte records)."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = data

    @classmethod
    def from_arrays(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        vz: np.ndarray,
        mass: np.ndarray,
        active: np.ndarray,
    ) -> "ParticleAoSStructured":
        arr = np.empty(len(x), dtype=PARTICLE_DTYPE)
        arr["x"] = x
        arr["y"] = y
        arr["z"] = z
        arr["vx"] = vx
        arr["vy"] = vy
        arr["vz"] = vz
        arr["mass"] = mass
        arr["active"] = active
        return cls(arr)

    def __len__(self) -> int:
        return len(self.data)

    def step_kinematics(self, dt: float, gravity: float = -9.81, damping: float = 0.999) -> None:
        """Advance active particles using strided field views into the AoS buffer."""
        d = self.data
        mask = d["active"]
        g_dt = gravity * dt
        d["vx"][mask] = d["vx"][mask] * damping
        d["vy"][mask] = (d["vy"][mask] + g_dt) * damping
        d["vz"][mask] = d["vz"][mask] * damping
        d["x"][mask] = d["x"][mask] + d["vx"][mask] * dt
        d["y"][mask] = d["y"][mask] + d["vy"][mask] * dt
        d["z"][mask] = d["z"][mask] + d["vz"][mask] * dt

    def total_kinetic_energy(self) -> float:
        """Compute total kinetic energy of active particles from strided AoS fields."""
        d = self.data
        mask = d["active"]
        vx = d["vx"][mask]
        vy = d["vy"][mask]
        vz = d["vz"][mask]
        m = d["mass"][mask]
        return float(0.5 * np.sum(m * (vx * vx + vy * vy + vz * vz)))

    def count_above_height(self, y_threshold: float) -> int:
        """Field-selective scan over strided y and active fields."""
        d = self.data
        return int(np.count_nonzero(d["active"] & (d["y"] > y_threshold)))

    def random_particle_read(self, indices: np.ndarray) -> float:
        """Random-access read across all fields of selected records (single cache line each)."""
        sub = self.data[indices]
        return float(
            np.sum(
                sub["x"]
                + sub["y"]
                + sub["z"]
                + sub["vx"]
                + sub["vy"]
                + sub["vz"]
                + sub["mass"]
            )
        )

    def estimated_bytes(self) -> int:
        """Exact byte size of the contiguous structured array."""
        return int(self.data.nbytes)


# ---------------------------------------------------------------------------
# 3. Optimized: Structure of Arrays (SoA) using Contiguous NumPy Column Arrays
# ---------------------------------------------------------------------------

class ParticleSoA:
    """Structure of Arrays: each attribute is a contiguous unit-stride NumPy array."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        vz: np.ndarray,
        mass: np.ndarray,
        active: np.ndarray,
    ) -> None:
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.z = np.ascontiguousarray(z, dtype=np.float64)
        self.vx = np.ascontiguousarray(vx, dtype=np.float64)
        self.vy = np.ascontiguousarray(vy, dtype=np.float64)
        self.vz = np.ascontiguousarray(vz, dtype=np.float64)
        self.mass = np.ascontiguousarray(mass, dtype=np.float64)
        self.active = np.ascontiguousarray(active, dtype=np.bool_)

    @classmethod
    def from_arrays(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        vz: np.ndarray,
        mass: np.ndarray,
        active: np.ndarray,
    ) -> "ParticleSoA":
        return cls(x.copy(), y.copy(), z.copy(), vx.copy(), vy.copy(), vz.copy(), mass.copy(), active.copy())

    def __len__(self) -> int:
        return len(self.x)

    def step_kinematics(self, dt: float, gravity: float = -9.81, damping: float = 0.999) -> None:
        """Vectorized SoA update using boolean-mask expressions (allocates temporaries)."""
        mask = self.active
        g_dt = gravity * dt
        self.vx[mask] = self.vx[mask] * damping
        self.vy[mask] = (self.vy[mask] + g_dt) * damping
        self.vz[mask] = self.vz[mask] * damping
        self.x[mask] = self.x[mask] + self.vx[mask] * dt
        self.y[mask] = self.y[mask] + self.vy[mask] * dt
        self.z[mask] = self.z[mask] + self.vz[mask] * dt

    def total_kinetic_energy(self) -> float:
        """Compute total kinetic energy using contiguous unit-stride column arrays."""
        mask = self.active
        v2 = self.vx * self.vx + self.vy * self.vy + self.vz * self.vz
        return float(0.5 * np.sum(self.mass[mask] * v2[mask]))

    def count_above_height(self, y_threshold: float) -> int:
        """Field-selective scan touching ONLY the y and active arrays."""
        return int(np.count_nonzero(self.active & (self.y > y_threshold)))

    def random_particle_read(self, indices: np.ndarray) -> float:
        """Random-access read across 7 separate arrays (illustrates SoA trade-off)."""
        return float(
            np.sum(
                self.x[indices]
                + self.y[indices]
                + self.z[indices]
                + self.vx[indices]
                + self.vy[indices]
                + self.vz[indices]
                + self.mass[indices]
            )
        )

    def estimated_bytes(self) -> int:
        """Exact byte size across all contiguous attribute arrays."""
        return int(
            self.x.nbytes
            + self.y.nbytes
            + self.z.nbytes
            + self.vx.nbytes
            + self.vy.nbytes
            + self.vz.nbytes
            + self.mass.nbytes
            + self.active.nbytes
        )


# ---------------------------------------------------------------------------
# 4. Fully Optimized: SoA + In-Place Ufuncs with Pre-Allocated Scratch Buffer
# ---------------------------------------------------------------------------

class ParticleSoAInPlace(ParticleSoA):
    """
    Structure of Arrays enhanced with branchless/in-place ufunc operations and
    pre-allocated scratch buffers to avoid per-step heap allocations.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        vz: np.ndarray,
        mass: np.ndarray,
        active: np.ndarray,
    ) -> None:
        super().__init__(x, y, z, vx, vy, vz, mass, active)
        # Pre-allocate reusable float64 scratch buffers and float64 active mask
        self._scratch = np.empty(len(self.x), dtype=np.float64)
        self._scratch2 = np.empty(len(self.x), dtype=np.float64)
        self._active_f = self.active.astype(np.float64)

    def step_kinematics(self, dt: float, gravity: float = -9.81, damping: float = 0.999) -> None:
        """
        Branchless, zero-allocation kinematics step using contiguous SIMD-friendly
        ufuncs with explicit `out=` targets.
        """
        af = self._active_f
        buf = self._scratch
        buf2 = self._scratch2
        g_dt = gravity * dt

        # Per-particle effective damping: damping if active else 1.0
        scale_delta = damping - 1.0
        np.multiply(af, scale_delta, out=buf)
        buf += 1.0

        # Velocity updates without boolean-index scatter/gather
        self.vx *= buf
        self.vz *= buf
        np.multiply(af, g_dt, out=buf2)
        self.vy += buf2
        self.vy *= buf

        # Position updates: pos += (active * dt) * vel with zero temp allocations
        np.multiply(af, dt, out=buf)
        np.multiply(self.vx, buf, out=buf2)
        self.x += buf2
        np.multiply(self.vy, buf, out=buf2)
        self.y += buf2
        np.multiply(self.vz, buf, out=buf2)
        self.z += buf2

    def total_kinetic_energy(self) -> float:
        """Zero-temporary kinetic energy reduction using reusable scratch buffers."""
        buf = self._scratch
        buf2 = self._scratch2
        np.multiply(self.vx, self.vx, out=buf)
        np.multiply(self.vy, self.vy, out=buf2)
        buf += buf2
        np.multiply(self.vz, self.vz, out=buf2)
        buf += buf2
        buf *= self.mass
        return float(0.5 * np.dot(buf, self._active_f))

    def estimated_bytes(self) -> int:
        """Total bytes including pre-allocated scratch and float mask buffers."""
        return super().estimated_bytes() + int(
            self._scratch.nbytes + self._scratch2.nbytes + self._active_f.nbytes
        )


# ---------------------------------------------------------------------------
# Synthetic Dataset Generator
# ---------------------------------------------------------------------------

def generate_particle_data(
    n: int, seed: int = 42, active_ratio: float = 0.85
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic 3D particle arrays for reproducible benchmarking."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-100.0, 100.0, size=n)
    y = rng.uniform(0.0, 200.0, size=n)
    z = rng.uniform(-100.0, 100.0, size=n)
    vx = rng.normal(0.0, 10.0, size=n)
    vy = rng.normal(0.0, 10.0, size=n)
    vz = rng.normal(0.0, 10.0, size=n)
    mass = rng.uniform(0.5, 5.0, size=n)
    active = rng.random(size=n) < active_ratio
    return x, y, z, vx, vy, vz, mass, active
