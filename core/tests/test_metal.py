"""Metal ions: coordination is an interaction, not a clash.

Reported from the field: a ligand carbonyl 2.4 A from a Ca(II) in the site
was called a severe clash, because the pair was judged with van der Waals
radii (Bondi gives calcium 2.31 A) and nothing detected coordination at
all. A metal ION is not a van der Waals sphere.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hitpicking.elements import IONIC_RADII, vdw_radius      # noqa: E402
from hitpicking.molsys import MolSystem, PART_LIGAND, PART_RECEPTOR  # noqa: E402
from hitpicking.nci import criteria as C                     # noqa: E402
from hitpicking.nci.detect import detect_interactions        # noqa: E402
from hitpicking.strain import find_clashes                   # noqa: E402


def carbonyl_and_metal(metal="Ca", distance=2.38):
    """A ligand C=O pointing at a receptor metal ion."""
    xyz = [
        [0.0, 0.0, 0.0],                 # carbonyl C
        [1.23, 0.0, 0.0],                # carbonyl O
        [-1.50, 0.0, 0.0],               # the rest of the ligand
        [1.23 + distance, 0.0, 0.0],     # the ion
    ]
    return MolSystem(
        xyz, ["C", "O", "C", metal],
        bonds=[[0, 1], [0, 2]],
        part=[PART_LIGAND, PART_LIGAND, PART_LIGAND, PART_RECEPTOR],
        res_name=["LIG", "LIG", "LIG", metal.upper()],
        name=["C1", "O1", "C2", metal.upper()],
        formal_charge=[0, 0, 0, 2],
    )


def test_metal_ions_use_an_ionic_radius():
    # ChimeraX's own value for calcium, so both front ends agree
    assert vdw_radius("Ca") == pytest.approx(1.00)
    assert vdw_radius("Zn") == pytest.approx(0.60)
    # and an explicit table still wins outright
    assert vdw_radius("Ca", {"Ca": 2.31}) == pytest.approx(2.31)
    assert "C" not in IONIC_RADII


def test_coordination_is_not_a_clash():
    assert find_clashes(carbonyl_and_metal()) == []


def test_coordination_is_detected():
    res = detect_interactions(carbonyl_and_metal())
    assert res.counts.get("metal_coordination") == 1
    it = res.by_kind("metal_coordination")[0]
    assert it.distance == pytest.approx(2.38, abs=0.01)
    assert 0.0 < it.quality <= 1.0


@pytest.mark.parametrize("metal,good", [("Ca", 2.40), ("Zn", 2.07),
                                        ("Mg", 2.09), ("Na", 2.41)])
def test_each_metal_is_judged_against_its_own_ideal(metal, good):
    """2.4 A is ideal for calcium and much too long for zinc."""
    res = detect_interactions(carbonyl_and_metal(metal, good))
    it = res.by_kind("metal_coordination")[0]
    assert it.quality == pytest.approx(1.0, abs=0.02)


def test_a_distance_outside_the_envelope_is_not_coordination():
    res = detect_interactions(carbonyl_and_metal("Zn", 3.2))
    assert res.counts.get("metal_coordination") is None


def test_an_impossibly_short_contact_is_still_a_clash():
    """Coordination is an excuse for 2.4 A, not for 1.2 A."""
    clashes = find_clashes(carbonyl_and_metal("Ca", 1.2))
    assert len(clashes) == 1
    assert clashes[0].severe


def test_a_metal_carried_by_the_ligand_counts_too():
    ms = carbonyl_and_metal()
    # flip which side is which: metal in the ligand, carbonyl in the site
    ms.part[:3] = PART_RECEPTOR
    ms.part[3] = PART_LIGAND
    ms.is_ligand[:] = ms.part == PART_LIGAND
    res = detect_interactions(ms)
    assert res.counts.get("metal_coordination") == 1


def test_carbon_near_a_metal_is_not_coordination():
    """Only N, O, S and the halogens coordinate; carbon does not."""
    ms = carbonyl_and_metal()
    ms.element[1] = "C"
    res = detect_interactions(ms)
    assert res.counts.get("metal_coordination") is None
