"""Tests for strict rotatable-bond counts and consecutive-chain warnings."""

from __future__ import annotations

import math
import numpy as np

from hitpicking.molsys import (MolSystem, HYB_SP, HYB_SP2, HYB_SP3,
                               PART_LIGAND, PART_RECEPTOR)
from hitpicking.perceive.conjugation import mark_conjugated
from hitpicking.strain.rotatable import (
    ROTATABLE_TOTAL_WARN, ROTATABLE_CONSECUTIVE_WARN,
    analyze_rotatable_bonds,
)
from hitpicking.analysis import PoseResult


def _chain_mol(n_carbons):
    """Linear sp3 alkane C0-C1-...-C(n-1) with realistic 1.54 A bonds."""
    xyz = [[i * 1.54, 0.0, 0.0] for i in range(n_carbons)]
    bonds = [[i, i + 1] for i in range(n_carbons - 1)]
    return MolSystem(
        xyz, ["C"] * n_carbons, bonds=bonds,
        hyb=[HYB_SP3] * n_carbons,
        part=[PART_LIGAND] * n_carbons,
    )


def _ring_mol(n_atoms):
    """Cyclic sp3 ring of size `n_atoms` (including macrocycles > 8)."""
    r = n_atoms * 1.54 / (2.0 * math.pi)
    xyz = [[r * math.cos(2 * math.pi * i / n_atoms),
            r * math.sin(2 * math.pi * i / n_atoms), 0.0]
           for i in range(n_atoms)]
    bonds = [[i, (i + 1) % n_atoms] for i in range(n_atoms)]
    return MolSystem(
        xyz, ["C"] * n_atoms, bonds=bonds,
        hyb=[HYB_SP3] * n_atoms,
        part=[PART_LIGAND] * n_atoms,
    )


def test_consecutive_threshold_boundary():
    # Octane (8 C): 5 rotatable bonds, 5 consecutive -> right at limit, no warning
    rep8 = analyze_rotatable_bonds(_chain_mol(8))
    assert rep8.total == 5
    assert rep8.max_consecutive == 5
    assert rep8.warn_consecutive is False
    assert rep8.warn_total is False
    assert rep8.warn is False

    # Nonane (9 C): 6 rotatable bonds, 6 consecutive -> consecutive warning (>5)
    rep9 = analyze_rotatable_bonds(_chain_mol(9))
    assert rep9.total == 6
    assert rep9.max_consecutive == 6
    assert rep9.warn_consecutive is True
    assert rep9.warn_total is False
    assert rep9.warn is True
    assert len(rep9.longest_chain) == 7

    # Tridecane (13 C): 10 rotatable bonds, 10 consecutive -> consecutive warn only
    rep13 = analyze_rotatable_bonds(_chain_mol(13))
    assert rep13.total == 10
    assert rep13.warn_total is False
    assert rep13.warn_consecutive is True

    # Tetradecane (14 C): 11 rotatable bonds (>10), 11 consecutive (>5) -> both warn
    rep14 = analyze_rotatable_bonds(_chain_mol(14))
    assert rep14.total == 11
    assert rep14.max_consecutive == 11
    assert rep14.warn_total is True
    assert rep14.warn_consecutive is True
    assert rep14.warn is True


def test_total_warning_without_consecutive_warning():
    # Central cyclohexane ring with 4 butyl branches:
    # Each butyl branch gives 3 rotatable bonds (ring-C1, C1-C2, C2-C3; C3-C4 is terminal).
    # Total = 12 (>10 -> warn_total), longest consecutive chain = 3 (<=5 -> not warn_consecutive).
    r = 1.54
    xyz = [[r * math.cos(2 * math.pi * i / 6), r * math.sin(2 * math.pi * i / 6), 0.0]
           for i in range(6)]
    bonds = [[i, (i + 1) % 6] for i in range(6)]
    for b_idx, ring_a in enumerate((0, 1, 3, 4)):
        ang = 2 * math.pi * ring_a / 6
        prev = ring_a
        for step in range(1, 5):
            idx = len(xyz)
            xyz.append([(r + step * 1.54) * math.cos(ang),
                        (r + step * 1.54) * math.sin(ang), 0.0])
            bonds.append([prev, idx])
            prev = idx
    n = len(xyz)
    ms = MolSystem(xyz, ["C"] * n, bonds=bonds,
                   hyb=[HYB_SP3] * n, part=[PART_LIGAND] * n)
    rep = analyze_rotatable_bonds(ms)
    assert rep.total == 12
    assert rep.max_consecutive == 3
    assert rep.warn_total is True
    assert rep.warn_consecutive is False
    assert rep.warn is True


def test_double_bond_breaks_consecutive_chain():
    # C0-C1-C2-C3-C4=C5-C6-C7-C8-C9 (C4=C5 alkene at 1.34 A)
    # Rotatable bonds: (1,2),(2,3),(3,4) on left [3]; (5,6),(6,7),(7,8) on right [3]
    xs = [0.0, 1.54, 3.08, 4.62, 6.16, 7.50, 9.04, 10.58, 12.12, 13.66]
    xyz = [[x, 0.0, 0.0] for x in xs]
    bonds = [[i, i + 1] for i in range(9)]
    hyb = [HYB_SP3] * 4 + [HYB_SP2, HYB_SP2] + [HYB_SP3] * 4
    ms = MolSystem(xyz, ["C"] * 10, bonds=bonds, hyb=hyb, part=[PART_LIGAND] * 10)
    rep = analyze_rotatable_bonds(ms)
    assert rep.total == 6
    assert rep.max_consecutive == 3
    assert rep.warn is False


def test_amide_ester_urea_and_imine_break_consecutive_chain():
    # Amide: C0-C1-C2-C3(=O4)-N5-C6-C7-C8 (with H on N5)
    # Rotatable: (1,2),(2,3) [2] and (5,6),(6,7) [2]; C3-N5 is amide -> excluded!
    xyz = [
        [0.0, 0.0, 0.0],   # 0 C
        [1.54, 0.0, 0.0],  # 1 C
        [3.08, 0.0, 0.0],  # 2 C
        [4.60, 0.0, 0.0],  # 3 C(=O)
        [4.60, 1.23, 0.0], # 4 O (=O)
        [5.94, 0.0, 0.0],  # 5 N(amide)
        [7.40, 0.0, 0.0],  # 6 C
        [8.94, 0.0, 0.0],  # 7 C
        [10.48, 0.0, 0.0], # 8 C
        [5.94, -1.0, 0.0], # 9 H on N5
    ]
    els = ["C", "C", "C", "C", "O", "N", "C", "C", "C", "H"]
    hyb = [HYB_SP3, HYB_SP3, HYB_SP3, HYB_SP2, HYB_SP2,
           HYB_SP2, HYB_SP3, HYB_SP3, HYB_SP3, HYB_SP3]
    bonds = [[0, 1], [1, 2], [2, 3], [3, 4], [3, 5], [5, 6], [6, 7], [7, 8], [5, 9]]
    ms = MolSystem(xyz, els, bonds=bonds, hyb=hyb, part=[PART_LIGAND] * len(els))
    mark_conjugated(ms, set_hyb=True, own_multiple_bond=[
        False, False, False, True, True, False, False, False, False, False])
    rep = analyze_rotatable_bonds(ms)
    assert (3, 5) not in rep.bonds and (5, 3) not in rep.bonds
    assert rep.total == 4
    assert rep.max_consecutive == 2

    # Ester: replace N5 with O (drop H9) -> C3-O5 excluded!
    els_e = ["C", "C", "C", "C", "O", "O", "C", "C", "C"]
    hyb_e = [HYB_SP3, HYB_SP3, HYB_SP3, HYB_SP2, HYB_SP2,
             HYB_SP2, HYB_SP3, HYB_SP3, HYB_SP3]
    ms_e = MolSystem(xyz[:9], els_e, bonds=bonds[:-1], hyb=hyb_e, part=[PART_LIGAND] * 9)
    rep_e = analyze_rotatable_bonds(ms_e)
    assert (3, 5) not in rep_e.bonds and (5, 3) not in rep_e.bonds
    assert rep_e.total == 4
    assert rep_e.max_consecutive == 2

    # Imine: C0-C1-C2-C3=N4-C5-C6-C7 (C3=N4 at 1.28 A, N4 degree 2)
    xyz_i = [
        [0.0, 0.0, 0.0], [1.54, 0.0, 0.0], [3.08, 0.0, 0.0], [4.60, 0.0, 0.0],
        [5.88, 0.0, 0.0], [7.34, 0.0, 0.0], [8.88, 0.0, 0.0], [10.42, 0.0, 0.0],
    ]
    els_i = ["C", "C", "C", "C", "N", "C", "C", "C"]
    hyb_i = [HYB_SP3, HYB_SP3, HYB_SP3, HYB_SP2, HYB_SP2, HYB_SP3, HYB_SP3, HYB_SP3]
    bonds_i = [[i, i + 1] for i in range(7)]
    ms_i = MolSystem(xyz_i, els_i, bonds=bonds_i, hyb=hyb_i, part=[PART_LIGAND] * 8)
    rep_i = analyze_rotatable_bonds(ms_i)
    assert (3, 4) not in rep_i.bonds and (4, 3) not in rep_i.bonds
    assert rep_i.total == 4
    assert rep_i.max_consecutive == 2


def test_macrocycle_alkyne_and_symmetric_rotors_excluded():
    # 14-membered macrocycle (> 8 ring size limit of ms.rings()) has 0 rotatable bonds
    assert analyze_rotatable_bonds(_ring_mol(14)).total == 0

    # Alkyne C0-C1-C2#C3-C4-C5 -> C1-C2, C2#C3, C3-C4 all touch sp atoms -> 0 rotatable
    xyz = [[i * 1.4, 0.0, 0.0] for i in range(6)]
    ms_alk = MolSystem(
        xyz, ["C"] * 6, bonds=[[i, i + 1] for i in range(5)],
        hyb=[HYB_SP3, HYB_SP3, HYB_SP, HYB_SP, HYB_SP3, HYB_SP3],
        part=[PART_LIGAND] * 6,
    )
    assert analyze_rotatable_bonds(ms_alk).total == 0

    # R-CF3 (C0-C1-C2(F3)(F4)(F5)): C1-C2 is symmetric 3-fold rotor -> 0 rotatable
    ms_cf3 = MolSystem(
        [[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0],
         [3.5, 1.0, 0], [3.5, -0.5, 0.9], [3.5, -0.5, -0.9]],
        ["C", "C", "C", "F", "F", "F"],
        bonds=[[0, 1], [1, 2], [2, 3], [2, 4], [2, 5]],
        hyb=[HYB_SP3] * 6,
        part=[PART_LIGAND] * 6,
    )
    assert analyze_rotatable_bonds(ms_cf3).total == 0


def test_pose_result_populates_rotatable_for_ligand_only():
    # Receptor chain (9 C) should NOT be counted; ligand chain (6 C -> 3 rot) should
    rec = _chain_mol(9)
    rec.part[:] = PART_RECEPTOR
    lig = _chain_mol(6)
    lig_xyz = lig.xyz + np.array([20.0, 0.0, 0.0])
    bonds = np.vstack([rec.bonds, lig.bonds + rec.n_atoms])
    ms = MolSystem(
        np.vstack([rec.xyz, lig_xyz]),
        np.concatenate([rec.element, lig.element]),
        bonds=bonds,
        hyb=np.concatenate([rec.hyb, lig.hyb]),
        part=np.concatenate([rec.part, lig.part]),
    )
    pr = PoseResult("pose1", [], [], {}, combined=ms, n_receptor=rec.n_atoms)
    assert pr.rotatable is not None
    assert pr.rotatable.total == 3
    assert pr.rotatable.max_consecutive == 3
    assert pr.rotatable.warn is False
    d = pr.to_dict()
    assert d["rotatable"]["total"] == 3
    assert d["rotatable"]["total_limit"] == ROTATABLE_TOTAL_WARN
    assert d["rotatable"]["consecutive_limit"] == ROTATABLE_CONSECUTIVE_WARN
