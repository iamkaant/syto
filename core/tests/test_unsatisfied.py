"""Buried polar atoms with no hydrogen-bond partner."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "tools"))

from hitpicking.molsys import MolSystem, PART_LIGAND, PART_RECEPTOR  # noqa: E402
from hitpicking.nci import unsatisfied as U  # noqa: E402
from samples import RECEPTOR, POSES  # noqa: E402

needs_data = pytest.mark.skipif(not os.path.exists(RECEPTOR),
                                reason="no sample data")


def lone(el="O"):
    return MolSystem([[0.0, 0.0, 0.0]], [el], part=[PART_LIGAND],
                     res_name=["LIG"], name=["X1"])


def caged(el="O", shell=3.2):
    """One atom at the centre of a closed shell of carbons."""
    pts = U._sphere(60) * shell
    xyz = np.vstack([[0.0, 0.0, 0.0], pts])
    n = len(pts)
    return MolSystem(xyz, [el] + ["C"] * n,
                     part=[PART_LIGAND] + [PART_RECEPTOR] * n,
                     res_name=["LIG"] + ["ALA"] * n,
                     name=["X1"] + ["C%d" % i for i in range(n)])


def test_an_atom_alone_is_fully_exposed():
    r = 1.52 + U.PROBE
    assert U.accessible_area(lone(), [0]) == pytest.approx(
        4 * np.pi * r * r, rel=1e-6)


def test_an_atom_in_a_closed_cage_has_no_accessible_surface():
    assert U.accessible_area(caged(), [0]) == 0.0


def test_taking_the_cage_away_exposes_it_again():
    ms = caged()
    present = np.zeros(ms.n_atoms, bool)
    present[0] = True
    assert U.accessible_area(ms, [0], present=present) > 100.0


def test_no_polar_atoms_means_nothing_to_flag():
    assert U.find_unsatisfied(lone("C"), {"donors": [], "acceptors": []},
                              []) == []


@needs_data
def test_on_real_poses_the_flags_are_buried_unpaired_n_or_o():
    from hitpicking.analysis import ReceptorContext, Options
    from hitpicking.io.pdb import read_pdb
    from hitpicking.io.mol2 import read_mol2_iter
    ctx = ReceptorContext(read_pdb(RECEPTOR),
                          Options(stranded_acceptors=True))
    seen = flagged = 0
    for lig in read_mol2_iter(POSES):
        seen += 1
        if seen > 40:
            break
        res = ctx.analyze(lig)
        ms = res.combined
        paired = set()
        for it in res.interactions:
            if it.kind in U.PAIRING_KINDS:
                paired.update(it.lig_atoms)
                paired.update(it.rec_atoms)
        for u in res.unsatisfied:
            flagged += 1
            assert str(ms.element[u.atom]) in ("N", "O")
            assert u.atom not in paired, "flagged an atom that is H-bonded"
            # the verdict is directional now: accessible surface is
            # reported but does not decide anything
            role = u.role
            assert U.water_sites(ms, u.atom, role) == 0, (
                "flagged an atom a water could still bond to")
            assert u.side == ("ligand" if ms.is_ligand[u.atom] else "receptor")
    assert flagged > 0, "nothing flagged on 40 poses: the check is not running"


def wall_of_carbon(ms_builder_angle=None):
    """An N-H pointing at a flat wall of carbon, with open space behind.

    This is the case that went unflagged: Shrake-Rupley finds plenty of
    accessible surface on the far side of the nitrogen, so the atom
    looked solvent-exposed - but every water that fits there is sideways
    to the N-H and accepts nothing from it.
    """
    # N at the origin, H along +x, a 7x7 sheet of carbons at x = +3.3
    xyz = [[0.0, 0.0, 0.0], [1.01, 0.0, 0.0], [-1.47, 0.0, 0.0]]
    el = ["N", "H", "C"]
    part = [PART_LIGAND, PART_LIGAND, PART_LIGAND]
    names = ["N1", "H1", "C1"]
    res = ["LIG", "LIG", "LIG"]
    for a in range(-3, 4):
        for b in range(-3, 4):
            xyz.append([3.30, a * 1.9, b * 1.9])
            el.append("C")
            part.append(PART_RECEPTOR)
            names.append("CW")
            res.append("ALA")
    return MolSystem(xyz, el, bonds=[[0, 1], [0, 2]], part=part,
                     res_name=res, name=names)


def test_a_donor_facing_a_wall_has_nowhere_to_put_a_water():
    ms = wall_of_carbon()
    # there IS accessible surface: the back of the nitrogen is wide open
    assert U.accessible_area(ms, [0]) > U.BURIED_SASA
    # but nowhere a water could sit and accept from the N-H
    assert U.water_sites(ms, 0, "donor") == 0


def test_the_same_nitrogen_as_an_acceptor_is_fine():
    """The open side is useless to the N-H and useful to a lone pair."""
    assert U.water_sites(wall_of_carbon(), 0, "acceptor") > 0


def test_an_unobstructed_donor_has_somewhere_to_put_a_water():
    ms = MolSystem([[0.0, 0.0, 0.0], [1.01, 0.0, 0.0], [-1.47, 0.0, 0.0]],
                   ["N", "H", "C"], bonds=[[0, 1], [0, 2]],
                   part=[PART_LIGAND] * 3, res_name=["LIG"] * 3,
                   name=["N1", "H1", "C1"])
    assert U.water_sites(ms, 0, "donor") > 0


@needs_data
def test_it_can_be_switched_off():
    from hitpicking.analysis import ReceptorContext, Options
    from hitpicking.io.pdb import read_pdb
    from hitpicking.io.mol2 import read_mol2_iter
    ctx = ReceptorContext(read_pdb(RECEPTOR),
                          Options(detect_unsatisfied=False))
    res = ctx.analyze(next(iter(read_mol2_iter(POSES))))
    assert res.unsatisfied is None
    assert "unsatisfied" not in res.to_dict()


@needs_data
def test_donors_are_reported_by_default_and_acceptors_are_not():
    from hitpicking.analysis import ReceptorContext, Options
    from hitpicking.io.pdb import read_pdb
    from hitpicking.io.mol2 import read_mol2_iter
    rec = read_pdb(RECEPTOR)
    default = ReceptorContext(rec, Options())
    both = ReceptorContext(rec, Options(stranded_acceptors=True))
    only_acc = ReceptorContext(rec, Options(stranded_donors=False,
                                            stranded_acceptors=True))
    n = roles_default = acc_seen = 0
    for lig in read_mol2_iter(POSES):
        n += 1
        if n > 40:
            break
        a = default.analyze(lig).unsatisfied
        b = both.analyze(lig).unsatisfied
        c = only_acc.analyze(lig).unsatisfied
        assert all("donor" in u.role for u in a)
        assert all("acceptor" in u.role for u in c)
        assert {u.atom for u in a} | {u.atom for u in c} == {u.atom for u in b}
        roles_default += len(a)
        acc_seen += len(c)
    assert roles_default > 0 and acc_seen > 0
