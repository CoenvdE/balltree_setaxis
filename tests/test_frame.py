"""The PCA frame and the trees built in it (3D).

Run from the repository root after `python setup.py build_ext --inplace`: pytest tests
"""
import itertools

import numpy as np
import pytest
import torch

from balltree_setaxis import build_balltree_with_rotations

STRIDES, BALL_SIZES = [2], [16, 8]  # main tree + rotated trees on two levels


def build(points):
    """(tree indices, rotated tree indices per level, alignment rotation) for one sample."""
    batch_idx = torch.zeros(len(points), dtype=torch.long)
    tree_idx, _, rot_idx, rotations = build_balltree_with_rotations(points, batch_idx, STRIDES, BALL_SIZES, 45)
    return tree_idx, rot_idx, rotations[0].double()


def anisotropic_cloud(seed, n=512):
    """Distinct variances along random axes (a well-defined frame), skewed so the signs are too."""
    g = torch.Generator().manual_seed(seed)
    points = torch.randn(n, 3, generator=g, dtype=torch.float64) * torch.tensor([3.0, 1.5, 0.5], dtype=torch.float64)
    points = points + 0.3 * points.pow(2)  # skew every axis
    axes = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))[0]
    return points @ axes.T + 5.0 * torch.randn(3, generator=g, dtype=torch.float64)


def random_rotation(seed):
    g = torch.Generator().manual_seed(1000 + seed)
    q = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))[0]
    return q * torch.sign(torch.linalg.det(q))


def tetrahedral_rotations():
    """The 12 rotations of the tetrahedral group: even axis permutations x an even number of sign flips."""
    rotations = []
    for perm in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        for signs in itertools.product([1.0, -1.0], repeat=3):
            if np.prod(signs) > 0:
                rotations.append(torch.diag(torch.tensor(signs, dtype=torch.float64))[list(perm)])
    return rotations


@pytest.mark.parametrize("seed", range(5))
def test_frame_is_the_exact_eigenbasis(seed):
    """e1, e2 = eigenvectors of the largest and second covariance eigenvalue; R is a rotation."""
    points = anisotropic_cloud(seed)
    _, _, frame = build(points)
    centred = (points - points.mean(0)).numpy()
    _, eigenvectors = np.linalg.eigh(centred.T @ centred)
    for row, column in [(0, 2), (1, 1)]:
        assert abs(abs(frame[row].numpy() @ eigenvectors[:, column]) - 1) < 1e-12
    assert torch.allclose(frame @ frame.T, torch.eye(3, dtype=torch.float64), atol=1e-12)
    assert abs(torch.linalg.det(frame) - 1) < 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_frame_follows_any_rotation_and_translation(seed):
    """R(Qx + t) Q = R(x) to fp64 precision, for a random rotation Q (0.1.0: only to ~1e-5)."""
    points = anisotropic_cloud(seed)
    rotation = random_rotation(seed)
    _, _, frame = build(points)
    _, _, frame_moved = build(points @ rotation.T + torch.tensor([3.0, -7.0, 11.0], dtype=torch.float64))
    assert torch.allclose(frame_moved @ rotation, frame, atol=1e-12)


@pytest.mark.parametrize("seed", range(3))
def test_trees_unchanged_under_group_rotations_and_translation(seed):
    """Signed-permutation rotations and a translation (fp64) give identical main and rotated trees."""
    points = anisotropic_cloud(seed)
    tree_idx, rot_idx, _ = build(points)
    for rotation in tetrahedral_rotations():
        moved_idx, moved_rot_idx, _ = build(points @ rotation.T + torch.tensor([3.0, -7.0, 11.0], dtype=torch.float64))
        assert torch.equal(moved_idx, tree_idx)
        for level, (moved, original) in enumerate(zip(moved_rot_idx, rot_idx)):
            assert torch.equal(moved, original), f"rotated tree, level {level}"
