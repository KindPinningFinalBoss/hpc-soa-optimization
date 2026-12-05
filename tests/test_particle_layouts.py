"""Unit tests verifying numerical equivalence and memory properties across all layouts."""

import math
import numpy as np
import pytest

from src.particle_layouts import (
    ParticleAoSList,
    ParticleAoSStructured,
    ParticleSoA,
    ParticleSoAInPlace,
    generate_particle_data,
)


@pytest.fixture
def sample_models():
    data = generate_particle_data(n=5_000, seed=123, active_ratio=0.8)
    return {
        "aos_list": ParticleAoSList.from_arrays(*data),
        "aos_struct": ParticleAoSStructured.from_arrays(*data),
        "soa": ParticleSoA.from_arrays(*data),
        "soa_inplace": ParticleSoAInPlace.from_arrays(*data),
    }


def test_initial_kinetic_energy_matches(sample_models):
    baseline = sample_models["aos_list"].total_kinetic_energy()
    for name, model in sample_models.items():
        ke = model.total_kinetic_energy()
        assert math.isclose(ke, baseline, rel_tol=1e-11), f"{name} mismatch: {ke} vs {baseline}"


def test_multi_step_kinematics_equivalence(sample_models):
    for _ in range(5):
        for model in sample_models.values():
            model.step_kinematics(dt=0.016, gravity=-9.81, damping=0.998)

    baseline_ke = sample_models["aos_list"].total_kinetic_energy()
    baseline_count = sample_models["aos_list"].count_above_height(100.0)

    for name, model in sample_models.items():
        assert math.isclose(model.total_kinetic_energy(), baseline_ke, rel_tol=1e-11), name
        assert model.count_above_height(100.0) == baseline_count, name

    # Verify individual coordinates match for both active and inactive particles
    aos_pts = sample_models["aos_list"].particles
    soa_ip = sample_models["soa_inplace"]
    for i in range(0, len(aos_pts), 97):
        assert math.isclose(soa_ip.x[i], aos_pts[i].x, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(soa_ip.y[i], aos_pts[i].y, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(soa_ip.z[i], aos_pts[i].z, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(soa_ip.vx[i], aos_pts[i].vx, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(soa_ip.vy[i], aos_pts[i].vy, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(soa_ip.vz[i], aos_pts[i].vz, rel_tol=1e-12, abs_tol=1e-12)


def test_random_particle_read_equivalence(sample_models):
    rng = np.random.default_rng(7)
    indices = rng.integers(0, 5_000, size=500)
    baseline = sample_models["aos_list"].random_particle_read(indices)
    for name, model in sample_models.items():
        val = model.random_particle_read(indices)
        assert math.isclose(val, baseline, rel_tol=1e-11), f"{name} mismatch: {val} vs {baseline}"


def test_soa_memory_footprint_smaller_than_python_aos(sample_models):
    aos_bytes = sample_models["aos_list"].estimated_bytes()
    soa_bytes = sample_models["soa"].estimated_bytes()
    soa_ip_bytes = sample_models["soa_inplace"].estimated_bytes()
    # Python objects carry dict + PyObject header overhead (~4-6x larger than contiguous arrays)
    assert soa_bytes < aos_bytes * 0.25
    assert soa_ip_bytes < aos_bytes * 0.35
