# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.
"""Tests for the Omega16D demo (from claude/test-coverage-analysis).

Omega16D_Quantum_System uses the global, unseeded np.random, so these tests
seed it around each call. Reproducibility is a property of the caller's
seeding, not of the class.
"""
import numpy as np
import pytest

from omega_16d_quantum import Omega16D_Quantum_System


@pytest.fixture
def system():
    np.random.seed(42)
    return Omega16D_Quantum_System()


def test_evolve_produces_expected_shape(system):
    system.evolve(steps=50)
    assert system.history.shape == (50, system.dims)


def test_evolve_is_reproducible_when_globally_seeded():
    runs = []
    for _ in range(2):
        np.random.seed(7)
        s = Omega16D_Quantum_System()
        s.evolve(steps=50)
        runs.append(s.history)
    np.testing.assert_array_equal(*runs)


def test_save_snapshot_noop_without_history(system, tmp_path):
    target = tmp_path / "no_history.ksdz"
    system.save_snapshot(str(target))
    assert not target.exists()


def test_save_snapshot_writes_fixed_size_sketch(system, tmp_path):
    system.evolve(steps=50)
    target = tmp_path / "trajectory.ksdz"
    system.save_snapshot(str(target))
    # compress(top_k=100) on 50*16*4 = 3200 bytes keeps min(100, 1600) genes.
    assert target.stat().st_size == 23 + 12 * 100  # v2 header + 100 genes
