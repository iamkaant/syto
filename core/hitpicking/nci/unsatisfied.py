"""Buried hydrogen-bond donors and acceptors with no partner.

"Watch out for buried polarity or missed opportunities" is on the
hit-picking checklist for a reason: a polar group that binding strips of
its water and then gives nothing back costs the full price of
desolvation. Bissantz, Kuhn & Stahl (J. Med. Chem. 2010, 53, 5061,
DOI 10.1021/jm100112j) put an unsatisfied buried donor or acceptor among
the most reliable reasons a pose is wrong.

Two conditions, both needed, and both heuristics:

  * no partner - the atom is in no detected hydrogen bond or salt
    bridge, and a deliberately LENIENT geometric test finds no
    complementary atom anywhere around it (the other molecule, its own
    molecule, a water). Lenient on purpose: this module accuses, so a
    poor hydrogen bond must still count as a hydrogen bond.
  * buried - a 1.4 A water probe cannot reach it in the complex. An
    exposed polar atom is paired with solvent that a docked pose simply
    does not show, and flagging those would bury the real cases. A
    pocket atom must also have been reachable BEFORE the ligand arrived:
    it is flagged only when this pose is what took its water away.

Only nitrogen and oxygen are judged.

The verdict is per atom, not per hydrogen or per lone pair: an NH3+
with one of three hydrogens paired is not flagged. That misses some
real problems and is the conservative side to be wrong on.
"""

from __future__ import annotations

import numpy as np

from ..elements import METALS, vdw_radius

PROBE = 1.4               # water, Angstrom
BURIED_SASA = 1.0         # A^2 of probe-accessible surface; below = buried
POCKET_RADIUS = 4.0       # receptor atoms this close to the ligand are judged
CONTACT_MAX = 3.5         # donor...acceptor heavy-atom distance, matches HBOND
CONTACT_NO_H = 3.3        # the same, when there is no hydrogen to test
# Aligned with criteria.HBOND / WATER_DHA_MIN (120 deg) so there is no dead
# zone where a buried donor at 110-119 deg gets neither an H-bond nor a
# stranded warning.
DHA_MIN = 120.0
METAL_MAX = 2.8           # acceptor...metal
SPHERE_POINTS = 96

# Where a water could sit, and how it has to be pointed.
WATER_D = 2.90            # donor/acceptor...water O, the ideal H-bond
WATER_DHA_MIN = 120.0     # D-H...O(water); the same cutoff the detectors use
WATER_LP_MIN = 90.0       # X-A...O(water): on the lone-pair side of the acceptor
# How close a placed water may come to an atom that is not its partner.
# First-shell values: a water can approach another N or O (it may hydrogen
# bond to that too), but not a carbon.
WATER_MIN_POLAR = 2.55
WATER_MIN_OTHER = 3.05
WATER_MIN_H = 2.10

# Acceptors in name only: a lone pair that is delocalised into a ring, a
# carbonyl, a sulfonyl or a nitro group accepts so weakly (pKBHX around
# zero or below on the Laurence scale, DOI 10.1021/jm801331y) that
# leaving it unpaired costs next to nothing. They are still drawn when
# they do make a contact; they are just never accused.
WEAK_ACCEPTORS = frozenset((
    "nitro_o", "aniline_n", "furan_o", "thiophene_s",
    "pyrrole_type_n_substituted", "amide_n_tertiary", "sulfonamide_n"))

PAIRING_KINDS = frozenset(("hbond", "hbond_charged", "salt_bridge",
                           "halogen_bond", "metal_coordination"))


class Unsatisfied:
    """One buried polar atom with nothing to hydrogen-bond to."""

    __slots__ = ("atom", "role", "side", "sasa", "label")

    def __init__(self, atom, role, side, sasa, label):
        self.atom = int(atom)
        self.role = role          # 'donor' | 'acceptor' | 'donor/acceptor'
        self.side = side          # 'ligand' | 'receptor'
        self.sasa = float(sasa)
        self.label = label

    @property
    def message(self):
        return ("%s: stranded H-bond %s (buried, no partner)"
                % (self.label, self.role))

    def to_dict(self):
        return {"atom": self.atom, "role": self.role, "side": self.side,
                "sasa": round(self.sasa, 2), "label": self.label,
                "message": self.message}

    def __repr__(self):
        return "<Unsatisfied %s %s>" % (self.role, self.label)


def _sphere(n=SPHERE_POINTS):
    """Evenly spread unit vectors (golden-spiral)."""
    k = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * k
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


_UNIT = _sphere()


def accessible_area(ms, atoms, radii=None, present=None):
    """Probe-accessible surface of these atoms, in the whole system (A^2).

    Shrake-Rupley, for a handful of atoms at a time: points on each
    atom's expanded sphere, kept when no other atom's expanded sphere
    covers them. `present` leaves atoms out of the system - the ligand,
    to ask what a pocket atom could reach before anything was bound.
    """
    if radii is None:
        radii = np.array([vdw_radius(str(e)) for e in ms.element])
    total = 0.0
    for i in atoms:
        i = int(i)
        ri = radii[i] + PROBE
        d = ms.xyz - ms.xyz[i]
        near = np.flatnonzero((d * d).sum(axis=1)
                              < (ri + radii + PROBE) ** 2)
        near = near[near != i]
        if present is not None:
            near = near[present[near]]
        pts = ms.xyz[i] + ri * _UNIT
        free = np.ones(len(pts), dtype=bool)
        for j in near:
            dj = pts - ms.xyz[j]
            free &= (dj * dj).sum(axis=1) >= (radii[j] + PROBE) ** 2
            if not free.any():
                break
        total += 4.0 * np.pi * ri * ri * free.sum() / len(pts)
    return float(total)


def water_sites(ms, i, role, present=None, points=None):
    """Directions in which a water could hydrogen-bond to atom `i`.

    Returns the number of sampled positions that are clear of every other
    atom AND lie where a hydrogen bond is possible: in front of one of
    the donor's hydrogens, or on the lone-pair side of an acceptor.

    This is the question the accessible surface could not answer. A
    nitrogen whose N-H points into the wall of a pocket can have plenty
    of accessible surface behind it; a water there is sideways to the
    N-H and accepts nothing.
    """
    xyz = ms.xyz
    pts = _UNIT if points is None else points
    probe = xyz[i] + WATER_D * pts

    want_donor = "donor" in role
    want_acceptor = "acceptor" in role
    hyds = [int(h) for h in ms.attached_hydrogens(i)]
    heavy_nbrs = [int(n) for n in ms.heavy_neighbors(i)]

    ok = np.zeros(len(pts), dtype=bool)
    if want_donor and hyds:
        for h in hyds:
            # angle at the hydrogen, between H->D and H->water
            a = xyz[i] - xyz[h]
            b = probe - xyz[h]
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                cos = (b @ a) / (nb * na)
            ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
            ok |= ang >= WATER_DHA_MIN
    if want_acceptor or (want_donor and not hyds):
        # on the lone-pair side: away from everything the atom is bonded to
        side = np.ones(len(pts), dtype=bool)
        for n in heavy_nbrs:
            a = xyz[n] - xyz[i]
            b = probe - xyz[i]
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                cos = (b @ a) / (nb * na)
            ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
            side &= ang >= WATER_LP_MIN
        ok |= side
    if not ok.any():
        return 0

    # ---- and is there room for the water there?
    exclude = {int(i)} | set(hyds)
    d = xyz - xyz[i]
    near = np.flatnonzero((d * d).sum(axis=1) < (WATER_D + WATER_MIN_OTHER) ** 2)
    near = np.array([j for j in near if int(j) not in exclude], dtype=int)
    if present is not None and len(near):
        near = near[present[near]]
    if len(near):
        el = [str(ms.element[j]) for j in near]
        floor = np.array([WATER_MIN_H if e == "H"
                          else WATER_MIN_POLAR if e in ("N", "O", "F", "S")
                          else WATER_MIN_OTHER for e in el])
        gap = np.linalg.norm(probe[:, None, :] - xyz[near][None, :, :], axis=2)
        ok &= (gap >= floor).all(axis=1)
    return int(ok.sum())


def _share_a_neighbour(ms, i, j):
    return bool(set(int(x) for x in ms.neighbors(i))
                & set(int(x) for x in ms.neighbors(j)))


def find_unsatisfied(ms, feats, interactions):
    """Buried donors and acceptors, ligand and pocket, with no partner."""
    # Nitrogen and oxygen only. Perception also lists organic fluorine and
    # the like as weak acceptors, which is right for drawing a contact and
    # wrong here: nothing is owed to a C-F, and every fluorinated ligand
    # would carry a flag.
    strong = {i for i, e in enumerate(ms.element) if str(e) in ("N", "O")}
    donors = {f.root for f in feats.get("donors", ())} & strong
    acceptors = {f.root for f in feats.get("acceptors", ())
                 if f.moiety_id not in WEAK_ACCEPTORS} & strong
    polar = donors | acceptors
    if not polar:
        return []

    lig = np.asarray(ms.is_ligand, dtype=bool)
    water = np.asarray(ms.is_water, dtype=bool)
    hyd = np.asarray(ms.is_hydrogen, dtype=bool)
    lig_heavy = lig & ~hyd
    if not lig_heavy.any():
        return []

    # ---- who is judged: the ligand, and the pocket it sits against
    cand = {a for a in polar if lig[a]}
    lig_xyz = ms.xyz[lig_heavy]
    for a in polar:
        if lig[a] or water[a]:
            continue
        d = lig_xyz - ms.xyz[a]
        if (d * d).sum(axis=1).min() <= POCKET_RADIUS ** 2:
            cand.add(a)
    if not cand:
        return []

    # ---- who has a partner
    paired = set()
    for it in interactions or ():
        if it.kind in PAIRING_KINDS:
            paired.update(int(a) for a in it.lig_atoms)
            paired.update(int(a) for a in it.rec_atoms)

    has_h = bool(feats.get("has_hydrogens", True))
    dmask = np.zeros(ms.n_atoms, bool)
    amask = np.zeros(ms.n_atoms, bool)
    dmask[list(donors)] = True
    amask[list(acceptors)] = True
    ii, jj, dd = ms.pairs_within(CONTACT_MAX, dmask, amask)
    for d_i, a_i, dist in zip(ii, jj, dd):
        d_i, a_i = int(d_i), int(a_i)
        if d_i == a_i or (d_i not in cand and a_i not in cand):
            continue
        if a_i in set(int(x) for x in ms.neighbors(d_i)):
            continue
        if _share_a_neighbour(ms, d_i, a_i):
            continue                      # 1-3: geometry, not a choice
        hyds = ms.attached_hydrogens(d_i) if has_h else []
        if len(hyds):
            ok = any(ms.angle(d_i, int(h), a_i) >= DHA_MIN for h in hyds)
        else:
            ok = dist <= CONTACT_NO_H
        if ok:
            paired.add(d_i)
            paired.add(a_i)

    metal = np.array([str(e) in METALS for e in ms.element], dtype=bool)
    if metal.any():
        mxyz = ms.xyz[metal]
        for a in cand & acceptors:
            d = mxyz - ms.xyz[a]
            if (d * d).sum(axis=1).min() <= METAL_MAX ** 2:
                paired.add(a)

    # ---- of the rest, who is out of water's reach
    radii = np.array([vdw_radius(str(e)) for e in ms.element])
    out = []
    for a in sorted(cand - paired):
        group = [a] + [int(h) for h in ms.attached_hydrogens(a)]
        role = ("donor/acceptor" if a in donors and a in acceptors
                else "donor" if a in donors else "acceptor")
        # Not "can a probe touch it" but "can a water bond to it". An atom
        # with open surface on the side away from its N-H is no better off
        # than a buried one: the water that fits there is sideways to the
        # hydrogen and accepts nothing from it.
        if water_sites(ms, a, role):
            continue
        sasa = accessible_area(ms, group, radii)
        if not lig[a]:
            # A pocket atom is the pose's problem only if the pose is what
            # took its water away. One that had nowhere to put a water in
            # the empty site either is the protein's own business - usually
            # paired in a way a truncated site or a missing hydrogen hides -
            # and would otherwise be flagged identically on every pose.
            if not water_sites(ms, a, role, present=~lig):
                continue
        out.append(Unsatisfied(a, role, "ligand" if lig[a] else "receptor",
                               sasa, ms.atom_label(a)))
    return out
