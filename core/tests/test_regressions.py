"""Regression tests for bugs found during the full repository code review."""

import json
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "core"))

from hitpicking import (  # noqa: E402
    FEATURE_VERSION, HYB_SP, HYB_SP2, HYB_SP3, MolSystem,
    PART_LIGAND, PART_RECEPTOR,
)
from hitpicking.al import Learner, PREDICTION  # noqa: E402
from hitpicking.al.features import TOTAL_BITS  # noqa: E402
from hitpicking.al.model import Committee  # noqa: E402
from hitpicking.analysis import Options, ReceptorContext  # noqa: E402
from hitpicking.handbook.scale import _element_hint  # noqa: E402
from hitpicking.io.pdb import _element_from_name, read_pdb  # noqa: E402
from hitpicking.nci.detect import detect_interactions  # noqa: E402
from hitpicking.nci import unsatisfied as U  # noqa: E402
from hitpicking.perceive.conjugation import mark_conjugated  # noqa: E402
from hitpicking.perceive.features import (  # noqa: E402
    classify_acceptor, classify_donor, find_charged_groups, perceive_all,
)
from hitpicking.strain.torsions import (  # noqa: E402
    BIARYL, analyze_torsions, profile_text,
)


def test_subset_slices_conjugated_and_receptor_context_matches_direct():
    # Receptor atom 0 is conjugated (backbone N), atom 1 is NOT conjugated.
    rec = MolSystem(
        [[10.0, 0.0, 0.0], [11.4, 0.0, 0.0], [12.6, 0.0, 0.0]],
        ["N", "C", "O"],
        bonds=[[0, 1], [1, 2]],
        hyb=[HYB_SP2, HYB_SP2, HYB_SP2],
        part=[PART_RECEPTOR, PART_RECEPTOR, PART_RECEPTOR],
        res_name=["ALA", "ALA", "ALA"],
        name=["N", "C", "O"],
    )
    mark_conjugated(rec, set_hyb=True, own_multiple_bond=[False, True, True])
    assert bool(rec.meta["conjugated"][0]) is True

    # Ligand atom 0 is an aliphatic sp3 amine (NOT conjugated).
    # Previously ReceptorContext._combined_features sliced ms without slicing
    # meta["conjugated"], so ligand atom 0 inherited rec.meta["conjugated"][0] == True!
    lig = MolSystem(
        [[0.0, 0.0, 0.0], [1.47, 0.0, 0.0], [-0.5, 0.9, 0.0], [-0.5, -0.9, 0.0]],
        ["N", "C", "H", "H"],
        bonds=[[0, 1], [0, 2], [0, 3]],
        hyb=[HYB_SP3, HYB_SP3, HYB_SP3, HYB_SP3],
        part=[PART_LIGAND] * 4,
    )
    mark_conjugated(lig, set_hyb=True, own_multiple_bond=[False] * 4)
    assert bool(lig.meta["conjugated"][0]) is False

    ctx = ReceptorContext(rec)
    ms = ctx.combine(lig)
    lig_sub = ms.subset(ms.is_ligand)
    assert len(lig_sub.meta["conjugated"]) == lig.n_atoms
    assert list(lig_sub.meta["conjugated"]) == list(lig.meta["conjugated"])

    direct = perceive_all(lig, note_missing_hydrogens=False)
    comb = ctx._combined_features(ms, rec.n_atoms)
    direct_acc = {(f.root, f.moiety_id) for f in direct["acceptors"]}
    comb_acc = {(f.root - rec.n_atoms, f.moiety_id)
                for f in comb["acceptors"] if f.root >= rec.n_atoms}
    assert direct_acc == comb_acc == {(0, "amine_n_primary")}


def test_pairs_within_empty_and_asymmetric_mask_a():
    empty = MolSystem(np.zeros((0, 3)), [])
    ii, jj, dd = empty.pairs_within(4.0)
    assert len(ii) == 0 and len(jj) == 0 and len(dd) == 0

    ms = MolSystem([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                   ["C", "C", "C"])
    # mask_a selects only index 2; mask_b is None -> must still find (2, 1) and (2, 0)
    ii, jj, _ = ms.pairs_within(2.5, mask_a=[False, False, True], mask_b=None)
    pairs = set(zip(ii.tolist(), jj.tolist()))
    assert pairs == {(2, 0), (2, 1)}


def test_pdb_element_fallback_ca_is_carbon_and_keep_waters_false_conect():
    assert _element_from_name("CA", "ALA", "ATOM  ") == "C"
    assert _element_from_name("SE", "MSE", "ATOM  ") == "Se"
    assert _element_from_name("CA", "CA", "HETATM") == "Ca"

    # PDB without columns 77-78, with a water BEFORE a CONECT-bonded cofactor.
    pdb_text = "\n".join([
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00",
        "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 10.00",
        "HETATM    3  O   HOH A 100      20.000   0.000   0.000  1.00 10.00",
        "HETATM    4  C1  LIG A 200      10.000   0.000   0.000  1.00 10.00",
        "HETATM    5  C2  LIG A 200      13.000   0.000   0.000  1.00 10.00",
        "CONECT    4    5",
        "END",
    ]) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as fh:
        fh.write(pdb_text)
        path = fh.name
    try:
        ms = read_pdb(path, keep_waters=False)
        assert list(ms.element) == ["N", "C", "C", "C"]
        # CA must be bonded to N (not skipped as metal Ca)
        assert 1 in set(ms.neighbors(0).tolist())
        # CONECT 4-5 must map to remapped indices (2, 3), not stale (3, 4)
        assert 3 in set(ms.neighbors(2).tolist())
    finally:
        os.unlink(path)


def test_protonated_anilinium_and_nitro_quaternary_n_perception():
    # Protonated anilinium: Ph-NH3+ -> N must stay sp3, non-conjugated
    xyz = [
        [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.1, 1.2, 0.0],
        [1.4, 2.4, 0.0], [0.0, 2.4, 0.0], [-0.7, 1.2, 0.0],
        [-1.5, 0.0, 0.0], [-1.9, 0.9, 0.0], [-1.9, -0.5, 0.8], [-1.9, -0.5, -0.8],
    ]
    el = ["C"] * 6 + ["N", "H", "H", "H"]
    bonds = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
             [0, 6], [6, 7], [6, 8], [6, 9]]
    ms = MolSystem(xyz, el, bonds=bonds,
                   hyb=[HYB_SP2] * 6 + [HYB_SP3] * 4,
                   aromatic=[True] * 6 + [False] * 4,
                   formal_charge=[0] * 6 + [1, 0, 0, 0])
    conj = mark_conjugated(ms, set_hyb=True)
    assert bool(conj[6]) is False
    assert ms.hyb[6] == HYB_SP3

    # Nitro group [N+](=O)[O-] with explicit H elsewhere: NOT a donor, NOT a cation
    nitro = MolSystem(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.1, 1.1, 0.0], [2.1, -1.1, 0.0],
         [-0.4, 1.0, 0.0]],
        ["C", "N", "O", "O", "H"],
        bonds=[[0, 1], [1, 2], [1, 3], [0, 4]],
        hyb=[HYB_SP3, HYB_SP2, HYB_SP2, HYB_SP2, HYB_SP3],
        formal_charge=[0, 1, 0, -1, 0],
        meta={"has_hydrogens": True},
    )
    assert classify_donor(nitro, 1) is None
    assert not any(f.kind == "cation" for f in find_charged_groups(nitro))

    # Quaternary ammonium R4N+: cation, NOT an H-bond donor
    quat = MolSystem(
        [[0.0, 0.0, 0.0], [1.5, 0, 0], [-1.5, 0, 0], [0, 1.5, 0], [0, -1.5, 0],
         [2.5, 0, 0]],
        ["N", "C", "C", "C", "C", "H"],
        bonds=[[0, 1], [0, 2], [0, 3], [0, 4], [1, 5]],
        hyb=[HYB_SP3] * 6,
        formal_charge=[1, 0, 0, 0, 0, 0],
        meta={"has_hydrogens": True},
    )
    assert classify_donor(quat, 0) is None
    assert any(f.kind == "cation" and 0 in f.atoms for f in find_charged_groups(quat))


def test_hiding_hbond_charged_preserves_salt_bridge_and_no_nan_json():
    # Ligand NH3+ donating to receptor carboxylate O-
    ms = MolSystem(
        [
            [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.1, 1.1, 0.0], [2.1, -1.1, 0.0],
            [4.9, 1.1, 0.0], [3.9, 1.1, 0.0], [6.4, 1.1, 0.0],
        ],
        ["C", "C", "O", "O", "N", "H", "C"],
        bonds=[[0, 1], [1, 2], [1, 3], [4, 5], [4, 6]],
        hyb=[HYB_SP3, HYB_SP2, HYB_SP2, HYB_SP2, HYB_SP3, HYB_SP3, HYB_SP3],
        formal_charge=[0, 0, -1, 0, 1, 0, 0],
        part=[PART_RECEPTOR] * 4 + [PART_LIGAND] * 3,
        res_name=["ASP"] * 4 + ["LIG"] * 3,
        name=["CB", "CG", "OD1", "OD2", "N1", "H1", "C1"],
    )
    # With hbond_charged hidden but salt_bridge enabled, salt_bridge must survive!
    res = detect_interactions(ms, enabled={"hbond", "salt_bridge"})
    assert res.counts.get("salt_bridge") == 1
    assert res.counts.get("hbond_charged") is None
    # Strict JSON (no NaN)
    json.dumps(res.to_dict(), allow_nan=False)


def test_weak_hbond_opt_in_and_metal_coordination_unsatisfied():
    # C-H...O weak H-bond: off by default, detected when enabled
    ms = MolSystem(
        [[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [3.3, 0.0, 0.0], [4.5, 0.0, 0.0]],
        ["C", "H", "O", "C"],
        bonds=[[0, 1], [2, 3]],
        hyb=[HYB_SP3, HYB_SP3, HYB_SP2, HYB_SP2],
        part=[PART_LIGAND, PART_LIGAND, PART_RECEPTOR, PART_RECEPTOR],
    )
    default_res = detect_interactions(ms)
    assert default_res.counts.get("weak_hbond") is None
    weak_res = detect_interactions(ms, enabled={"weak_hbond"})
    assert weak_res.counts.get("weak_hbond") == 1

    # metal_coordination is in PAIRING_KINDS and moiety_ids are strings (never None)
    assert "metal_coordination" in U.PAIRING_KINDS
    assert "Ba" in U.METALS


def test_biaryl_ortho_detected_on_either_ring_and_profile_text_clamps():
    # Two phenyl rings linked by bond (0, 6); ortho methyl on ring B (atom 7 -> 12).
    r1 = [[0.0, 0.0, 0.0], [-0.7, 1.2, 0.0], [-2.1, 1.2, 0.0],
          [-2.8, 0.0, 0.0], [-2.1, -1.2, 0.0], [-0.7, -1.2, 0.0]]
    r2 = [[1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [3.6, 1.2, 0.0],
          [4.3, 0.0, 0.0], [3.6, -1.2, 0.0], [2.2, -1.2, 0.0]]
    ortho_me = [[1.5, 2.5, 0.0]]
    bonds = [
        [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
        [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 6],
        [0, 6], [7, 12],
    ]
    ms = MolSystem(
        r1 + r2 + ortho_me, ["C"] * 13, bonds=bonds,
        hyb=[HYB_SP2] * 12 + [HYB_SP3],
        aromatic=[True] * 12 + [False],
        part=[PART_LIGAND] * 13,
    )
    ts = [t for t in analyze_torsions(ms) if t.bond_type == BIARYL]
    assert len(ts) == 1
    assert ts[0].ortho_substituted is True

    # profile_text must clamp out-of-range marker angles without IndexError
    view = {
        "label": "sp3-sp3", "exact": True, "n_scans": 10,
        "x_label": "degrees from eclipsed",
        "curve": [{"angle": 0, "median": 3.0, "q1": 2.5, "q3": 3.5, "n": 10},
                  {"angle": 60, "median": 0.0, "q1": 0.0, "q3": 0.2, "n": 10}],
        "marker": {"angle": 95.0, "measured": 95.0, "energy": 0.1},
    }
    lines = profile_text(view)
    assert lines and "from the minimum" not in "\n".join(lines)


def test_scale_element_hint_recognises_n_oxide():
    assert _element_hint("N-oxide") == "O"


def test_al_prediction_sorts_by_score_and_supports_cancel():
    rng = np.random.default_rng(7)
    lr = Learner(seed=0)
    for i in range(40):
        v = rng.normal(size=TOTAL_BITS)
        rank = i % 3
        v[:32] += rank * 2.0
        lr.add_features("p%d" % i, v)
        if i < 24:
            lr.grade("p%d" % i, rank)
    lr.train(epochs=20, batch_size=16)
    rows = lr.rank_poses(strategy=PREDICTION, exclude_graded=True)
    scores = [p["score"] for _, p in rows]
    assert scores == sorted(scores, reverse=True)

    # cancel_check aborts cleanly without replacing the existing trained committee
    prev_committee = lr.committee
    with pytest.raises(RuntimeError, match="stop"):
        lr.train(epochs=20, cancel_check=lambda: (_ for _ in ()).throw(RuntimeError("stop")))
    assert lr.committee is prev_committee

    # Invalid grade rank raises ValueError
    with pytest.raises(ValueError):
        lr.grade("p0", 99)


def test_web_engine_empty_enabled_and_chimerax_party_roundtrip(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, "web", "js"))
    import engine  # noqa: E402
    monkeypatch.setattr(engine, "WORK", str(tmp_path))

    pdb = "\n".join([
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N",
        "ATOM      2  H   ALA A   1       0.900   0.000   0.000  1.00 10.00           H",
        "ATOM      3  CA  ALA A   1      -0.700   1.200   0.000  1.00 10.00           C",
        "END",
    ]) + "\n"
    mol2 = "\n".join([
        "@<TRIPOS>MOLECULE",
        "ZINC0001",
        "2 1 0 0 0",
        "SMALL",
        "NO_CHARGES",
        "@<TRIPOS>ATOM",
        "1 O1 2.900 0.000 0.000 O.2 1 LIG 0.0",
        "2 C1 4.100 0.000 0.000 C.2 1 LIG 0.0",
        "@<TRIPOS>BOND",
        "1 1 2 2",
    ]) + "\n"
    engine.setup("rec.pdb", pdb)
    engine.load_poses("lig.mol2", mol2)

    # Empty enabled list must disable all interactions instead of restoring defaults
    res_none = json.loads(engine.analyse(0, enabled=[]))
    assert res_none["interactions"] == []

    # Grades-only save_party writes valid FEATURE_VERSION for ChimeraX
    engine.grade(0, "good")
    saved = json.loads(engine.save_party())
    assert saved["feature_version"] == FEATURE_VERSION
    assert saved["grades"] == {"0|ZINC0001": 2}

    # Loading a ChimeraX-keyed party.json matches by pose name and returns grades_by_index
    cx_party = json.dumps({
        "feature_version": FEATURE_VERSION,
        "options": ["bad", "maybe", "good"],
        "grades": {"2.1|ZINC0001": 1},
        "committee": None,
    })
    loaded = json.loads(engine.load_party(cx_party))
    assert loaded["restored"] == 1
    assert loaded["unmatched"] == 0
    assert loaded["grades_by_index"] == {"0": "maybe"}


def test_web_site_atoms_pocket_only_waters_ions_cofactors(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, "web", "js"))
    import engine  # noqa: E402
    monkeypatch.setattr(engine, "WORK", str(tmp_path))

    pdb = "\n".join([
        # Pocket residue (near ligand at ~2.9 A)
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N",
        "ATOM      2  H   ALA A   1       0.900   0.000   0.000  1.00 10.00           H",
        "ATOM      3  CA  ALA A   1      -0.700   1.200   0.000  1.00 10.00           C",
        # Distant residue (50 A away)
        "ATOM      4  N   ALA A   2      50.000   0.000   0.000  1.00 10.00           N",
        "ATOM      5  CA  ALA A   2      51.400   0.000   0.000  1.00 10.00           C",
        # Pocket water (2.8 A from ligand O1) and distant water (40 A away)
        "HETATM    6  O   HOH W 101       2.900   2.800   0.000  1.00 10.00           O",
        "HETATM    7  O   HOH W 102      40.000   0.000   0.000  1.00 10.00           O",
        # Pocket ion (2.5 A from ligand O1) and distant ion (42 A away)
        "HETATM    8 ZN    ZN A 201       2.900  -2.500   0.000  1.00 10.00          ZN",
        "HETATM    9 CA    CA A 202      42.000   0.000   0.000  1.00 10.00          CA",
        # Pocket cofactor (3.2 A from ligand) and distant cofactor (45 A away)
        "HETATM   10  S   SO4 A 301       2.900   0.000   3.200  1.00 10.00           S",
        "HETATM   11  O1  SO4 A 301       2.900   0.000   4.650  1.00 10.00           O",
        "HETATM   12  S   SO4 A 302      45.000   0.000   0.000  1.00 10.00           S",
        "HETATM   13  O1  SO4 A 302      46.450   0.000   0.000  1.00 10.00           O",
        "END",
    ]) + "\n"
    mol2 = "\n".join([
        "@<TRIPOS>MOLECULE",
        "LIG1",
        "2 1 0 0 0",
        "SMALL",
        "NO_CHARGES",
        "@<TRIPOS>ATOM",
        "1 O1 2.900 0.000 0.000 O.2 1 LIG 0.0",
        "2 C1 4.100 0.000 0.000 C.2 1 LIG 0.0",
        "@<TRIPOS>BOND",
        "1 1 2 2",
    ]) + "\n"

    engine.setup("rec_het.pdb", pdb)
    engine.load_poses("lig.mol2", mol2)
    engine.analyse(0)
    sc = json.loads(engine.scene())
    site = {tuple(c) for c in sc["site"]}

    # Pocket residue, water, ion, and cofactor are included
    assert (0.0, 0.0, 0.0) in site
    assert (2.9, 2.8, 0.0) in site
    assert (2.9, -2.5, 0.0) in site
    assert (2.9, 0.0, 3.2) in site

    # Distant residue, water, ion, and cofactor are excluded
    assert (50.0, 0.0, 0.0) not in site
    assert (40.0, 0.0, 0.0) not in site
    assert (42.0, 0.0, 0.0) not in site
    assert (45.0, 0.0, 0.0) not in site


def test_neutral_heterocycle_donors_thiophene_s_and_stranded_120_alignment():
    from hitpicking.handbook import Handbook
    from hitpicking.perceive.features import classify_acceptor, classify_donor

    # 1. Neutral imidazole: N0(imine, 0 H), C1(ar), N2(NH, 1 H), C3(ar), C4(ar), H5 on N2
    ms_im = MolSystem(
        [[1.0, 0.0, 0.0], [0.0, 0.9, 0.0], [-1.0, 0.0, 0.0],
         [-0.6, -1.1, 0.0], [0.6, -1.1, 0.0], [-1.9, 0.3, 0.0]],
        ["N", "C", "N", "C", "C", "H"],
        bonds=[[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [2, 5]],
        hyb=[HYB_SP2] * 5 + [HYB_SP3],
        aromatic=[True] * 5 + [False],
        part=[PART_LIGAND] * 6,
    )
    assert classify_donor(ms_im, 2)[0] == "pyrrole_nh"

    # Protonated imidazolium (both N0 and N2 carry H) -> charged_n_donor
    ms_imp = MolSystem(
        [[1.0, 0.0, 0.0], [0.0, 0.9, 0.0], [-1.0, 0.0, 0.0],
         [-0.6, -1.1, 0.0], [0.6, -1.1, 0.0], [-1.9, 0.3, 0.0], [1.9, 0.3, 0.0]],
        ["N", "C", "N", "C", "C", "H", "H"],
        bonds=[[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [2, 5], [0, 6]],
        hyb=[HYB_SP2] * 5 + [HYB_SP3, HYB_SP3],
        aromatic=[True] * 5 + [False, False],
        part=[PART_LIGAND] * 7,
    )
    assert classify_donor(ms_imp, 2)[0] == "charged_n_donor"

    # 2. Aromatic ring sulfur (thiophene / thiazole) -> thiophene_s (pKBHX -0.50)
    ms_th = MolSystem(
        [[0.0, 1.0, 0.0], [-1.1, 0.2, 0.0], [-0.7, -1.0, 0.0],
         [0.7, -1.0, 0.0], [1.1, 0.2, 0.0]],
        ["S", "C", "C", "C", "C"],
        bonds=[[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]],
        hyb=[HYB_SP2] * 5,
        aromatic=[True] * 5,
        part=[PART_LIGAND] * 5,
    )
    assert classify_acceptor(ms_th, 0)[0] == "thiophene_s"
    assert "thiophene_s" in U.WEAK_ACCEPTORS
    hb = Handbook.load_or_none()
    if hb is not None:
        hit = hb.for_atom(ms_th, 0)
        assert "thiophene_s" in hit.moiety_ids

    # 3. Buried donor-only NH (like benzimidazole N2) with only a 117-deg
    # acceptor (< 120 deg) is flagged stranded (no 110-120 deg dead zone).
    assert U.DHA_MIN == 120.0
    ang_rad = np.radians(180.0 - 117.0)
    t = 2.43
    ox, oy = 1.01 + t * np.cos(ang_rad), t * np.sin(ang_rad)
    xyz = [[0.0, 0.0, 0.0], [1.01, 0.0, 0.0],
           [-0.8, 1.1, 0.0], [-0.8, -1.1, 0.0],
           [ox, oy, 0.0], [ox + 1.4, oy, 0.0]]
    el = ["N", "H", "C", "C", "O", "C"]
    part = [PART_LIGAND] * 4 + [PART_RECEPTOR, PART_RECEPTOR]
    hyb = [HYB_SP2, HYB_SP3, HYB_SP2, HYB_SP2, HYB_SP3, HYB_SP3]
    arom = [True, False, True, True, False, False]
    bonds = [[0, 1], [0, 2], [0, 3], [4, 5]]
    for a in range(-3, 4):
        for b in range(-3, 4):
            xyz.append([3.30, a * 1.9, b * 1.9])
            el.append("C")
            part.append(PART_RECEPTOR)
            hyb.append(HYB_SP3)
            arom.append(False)
    ms_st = MolSystem(xyz, el, bonds=bonds, hyb=hyb, aromatic=arom, part=part)
    assert 115.0 < ms_st.angle(0, 1, 4) < 119.0
    feats = perceive_all(ms_st)
    unsat = U.find_unsatisfied(ms_st, feats, [])
    assert any(u.atom == 0 and u.role == "donor" for u in unsat)
