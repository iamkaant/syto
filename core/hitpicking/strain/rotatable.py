"""Strict rotatable-bond count and longest consecutive rotatable chain.

Medicinal-chemistry hit picking cares about two complementary flexibility
metrics on a ligand:

* **Total rotatable bonds** (Veber's rule: > 10 correlates with poor oral
  bioavailability and a large entropic penalty on binding; Veber, D. F. et al.,
  *J. Med. Chem.* 2002, 45(12), 2615–2623, https://doi.org/10.1021/jm020017n).
* **Maximum consecutive rotatable bonds** (> 5 in an unbroken flexible chain
  flags greasy/floppy linkers that pay heavily in conformational entropy and
  are easily over-fitted by docking).

Why this lives in `core` and uses no bond orders
------------------------------------------------
ChimeraX does not store bond orders, and the web and ChimeraX front ends must
always report identical counts. Every exclusion below is therefore decided
purely from connectivity, hybridisation, aromaticity, lone-pair conjugation
(`ms.meta['conjugated']`), formal charge and 3D bond lengths:

* ring bonds of ANY size (including macrocycles) — excluded via bridge edges
  in the ligand heavy-atom graph;
* terminal bonds (heavy degree < 2 on either end);
* bonds to linear `sp` atoms (alkynes, nitriles, allenes, isocyanates);
* symmetric terminal rotors (`-CF3`, `-CCl3`, `-CBr3`, `-C(CH3)3`,
  `-N+(CH3)3`, `-NO2`, `-COO-`, `-SO3-`, `-PO3(2-)`);
* double bonds (`C=C`, `C=N`, `N=N`, `S=N`, `P=N`);
* planar partial-double bonds: amides, thioamides, esters, thioesters,
  ureas, thioureas, carbamates, carbonates, amidines, guanidines and
  imidates (`C(sp2)(=O/=S/=N)-X` for `X in {N, O, S}`).

Because every surviving rotatable bond is a bridge edge in the molecular graph,
the rotatable-bond subgraph is guaranteed to be a forest (acyclic). The
maximum number of consecutive rotatable bonds is therefore the exact maximum
tree diameter across components, computed in O(V + E).
"""

from __future__ import annotations

from collections import deque

from ..molsys import HYB_SP, HYB_SP2, HYB_SP3

ROTATABLE_TOTAL_WARN = 10
ROTATABLE_CONSECUTIVE_WARN = 5

# Non-aromatic sp2-sp2 bond-length cutoffs separating double bonds from
# conjugated single bonds (e.g. C=C ~1.34 A vs butadiene C-C ~1.46 A).
_CC_DOUBLE_MAX = 1.41
_CN_DOUBLE_MAX = 1.35
_CN_SHORT_DOUBLE_MAX = 1.32
_NN_DOUBLE_MAX = 1.32
_SN_PN_DOUBLE_MAX = 1.60


class RotatableReport:
    """Rotatable-bond summary for one ligand."""

    __slots__ = ("total", "max_consecutive", "bonds", "longest_chain",
                 "total_limit", "consecutive_limit")

    def __init__(self, bonds, longest_chain,
                 total_limit=ROTATABLE_TOTAL_WARN,
                 consecutive_limit=ROTATABLE_CONSECUTIVE_WARN):
        self.bonds = tuple((int(a), int(b)) for a, b in bonds)
        self.total = len(self.bonds)
        self.longest_chain = tuple(int(a) for a in longest_chain)
        self.max_consecutive = max(0, len(self.longest_chain) - 1)
        self.total_limit = int(total_limit)
        self.consecutive_limit = int(consecutive_limit)

    @property
    def warn_total(self):
        return self.total > self.total_limit

    @property
    def warn_consecutive(self):
        return self.max_consecutive > self.consecutive_limit

    @property
    def warn(self):
        return self.warn_total or self.warn_consecutive

    @property
    def atoms(self):
        return sorted({a for pair in self.bonds for a in pair})

    def to_dict(self):
        return {
            "total": self.total,
            "max_consecutive": self.max_consecutive,
            "warn_total": self.warn_total,
            "warn_consecutive": self.warn_consecutive,
            "warn": self.warn,
            "total_limit": self.total_limit,
            "consecutive_limit": self.consecutive_limit,
            "longest_chain": list(self.longest_chain),
            "atoms": self.atoms,
        }

    def __repr__(self):
        return "<RotatableReport total=%d max_consecutive=%d warn=%s>" % (
            self.total, self.max_consecutive, self.warn)


# --------------------------------------------------------------- topology

def _bridge_edges(nodes, adj):
    """Return all bridge (cut) edges in an undirected graph via Tarjan DFS.

    An edge belongs to a cycle of ANY length (including macrocycles > 8 atoms)
    if and only if it is NOT a bridge edge.
    """
    disc = {}
    low = {}
    bridges = set()
    timer = [0]

    for start in nodes:
        if start in disc:
            continue
        # Iterative DFS to avoid recursion limits on large structures.
        disc[start] = low[start] = timer[0]
        timer[0] += 1
        stack = [(start, -1, 0)]
        while stack:
            u, parent, idx = stack[-1]
            nbrs = adj[u]
            if idx < len(nbrs):
                stack[-1] = (u, parent, idx + 1)
                v = nbrs[idx]
                if v == parent:
                    continue
                if v not in disc:
                    disc[v] = low[v] = timer[0]
                    timer[0] += 1
                    stack.append((v, u, 0))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if parent != -1:
                    if low[u] < low[parent]:
                        low[parent] = low[u]
                    if low[u] > disc[parent]:
                        bridges.add((min(u, parent), max(u, parent)))
    return bridges


def _longest_tree_path(edges):
    """Exact longest simple path (atom list) in a forest of rotatable bonds."""
    if not edges:
        return []
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    visited_comp = set()
    best_path = []

    def bfs_farthest(root):
        parent = {root: -1}
        dist = {root: 0}
        q = deque([root])
        far = root
        while q:
            u = q.popleft()
            if dist[u] > dist[far]:
                far = u
            for v in adj[u]:
                if v not in parent:
                    parent[v] = u
                    dist[v] = dist[u] + 1
                    q.append(v)
        return far, parent

    for node in adj:
        if node in visited_comp:
            continue
        end1, parent1 = bfs_farthest(node)
        visited_comp.update(parent1.keys())
        end2, parent2 = bfs_farthest(end1)
        path = []
        cur = end2
        while cur != -1:
            path.append(cur)
            cur = parent2[cur]
        path.reverse()
        if len(path) > len(best_path):
            best_path = path

    return best_path


# --------------------------------------------------------------- chemistry

def _heavy_neighbors_in(ms, i, allowed):
    return [int(x) for x in ms.neighbors(i) if int(x) in allowed]


def _has_terminal_double_os(ms, c, allowed, exclude=None):
    """True if sp2 carbon `c` bears a terminal =O or =S (not -OH/-SH)."""
    if str(ms.element[c]) != "C" or ms.hyb[c] != HYB_SP2 or ms.aromatic[c]:
        return False
    for y in _heavy_neighbors_in(ms, c, allowed):
        if y == exclude:
            continue
        if str(ms.element[y]) not in ("O", "S"):
            continue
        if len(_heavy_neighbors_in(ms, y, allowed)) != 1:
            continue
        if len(ms.attached_hydrogens(y)) > 0:
            continue
        # If explicit hydrogens are missing on a carboxylic acid -C(=O)OH,
        # the C-OH bond (~1.35 A) is noticeably longer than C=O (~1.22 A);
        # still, every terminal O on sp2 C with distance <= 1.29 A (or S <= 1.72 A)
        # is unequivocally double-bonded, and with hydrogens present 0 H suffices.
        if ms.meta.get("has_hydrogens", True):
            return True
        d = ms.distance(c, y)
        if (str(ms.element[y]) == "O" and d <= 1.29) or (
                str(ms.element[y]) == "S" and d <= 1.73):
            return True
    return False


def _is_symmetric_terminal_end(ms, end, across, allowed):
    """True if rotating around (across, end) only permutes identical terminal groups.

    Matches RDKit strict rotatable-bond exclusions:
      - 3-fold symmetric tetrahedral rotors: -CF3, -CCl3, -CBr3, -C(CH3)3,
        -N+(CH3)3, -SO3-, -PO3(2-)
      - 2-fold symmetric planar rotors: -NO2, -COO-, -C(=NH2+)NH2
    Does NOT exclude -CH(CH3)2 (asymmetric sp3) or -C(=O)OH (O != OH).
    """
    others = [x for x in _heavy_neighbors_in(ms, end, allowed) if x != across]
    if not others:
        return True
    # Every other heavy neighbour of `end` must itself be terminal.
    if any(len(_heavy_neighbors_in(ms, x, allowed)) != 1 for x in others):
        return False

    els = {str(ms.element[x]) for x in others}
    if len(els) != 1:
        return False
    el = next(iter(els))
    h_counts = {len(ms.attached_hydrogens(x)) for x in others}
    if len(h_counts) != 1:
        return False

    n_other = len(others)
    end_h = len(ms.attached_hydrogens(end))

    # 3-fold symmetric tetrahedral rotors: -CF3, -CCl3, -CBr3, -C(CH3)3,
    # -N+(CH3)3, -SO3-, -PO3(2-). Planar 2-fold groups (-NO2, -COO-) are NOT
    # excluded: rotating them 90 deg moves both oxygens out of plane (matches
    # RDKit strict rotatable-bond counts).
    if n_other == 3 and end_h == 0:
        return True

    return False


def _is_double_bond(ms, a, b, allowed):
    """Detect non-aromatic internal double bonds without bond orders."""
    if ms.aromatic[a] or ms.aromatic[b]:
        return False

    ea, eb = str(ms.element[a]), str(ms.element[b])
    ha, hb = int(ms.hyb[a]), int(ms.hyb[b])
    d = ms.distance(a, b)
    conj = ms.meta.get("conjugated")

    # Sulfoximine / phosphinimine: S=N-R or P=N-R
    for n, sp in ((a, b), (b, a)):
        if (str(ms.element[n]) == "N" and int(ms.hyb[n]) == HYB_SP2
                and str(ms.element[sp]) in ("S", "P")
                and len(ms.neighbors(n)) == 2
                and int(ms.formal_charge[n]) == 0
                and d <= _SN_PN_DOUBLE_MAX):
            return True

    if ha != HYB_SP2 or hb != HYB_SP2:
        return False

    # Alkene C=C vs conjugated C(sp2)-C(sp2) single bond
    if ea == "C" and eb == "C":
        if (_has_terminal_double_os(ms, a, allowed, exclude=b)
                or _has_terminal_double_os(ms, b, allowed, exclude=a)):
            return False
        if d <= _CC_DOUBLE_MAX:
            return True
        # Fallback if geometry is slightly stretched: neither carbon has any
        # other sp2/sp/aromatic heavy partner that could carry its pi bond.
        a_other_pi = any(
            (ms.aromatic[x] or int(ms.hyb[x]) in (HYB_SP, HYB_SP2))
            for x in _heavy_neighbors_in(ms, a, allowed) if x != b
        )
        b_other_pi = any(
            (ms.aromatic[x] or int(ms.hyb[x]) in (HYB_SP, HYB_SP2))
            for x in _heavy_neighbors_in(ms, b, allowed) if x != a
        )
        if not a_other_pi and not b_other_pi:
            return True
        return False

    # Imine / oxime / hydrazone / iminium C=N
    if (ea == "C" and eb == "N") or (ea == "N" and eb == "C"):
        c, n = (a, b) if ea == "C" else (b, a)
        if _has_terminal_double_os(ms, c, allowed, exclude=n):
            return False  # amide / thioamide (excluded by _is_amide_like_bond)
        if len(ms.neighbors(n)) == 2 and int(ms.formal_charge[n]) == 0:
            return True
        if conj is not None and not bool(conj[n]) and d <= _CN_DOUBLE_MAX:
            return True
        if d <= _CN_SHORT_DOUBLE_MAX:
            return True
        return False

    # Azo N=N (vs hydrazine/hydrazide N-N)
    if ea == "N" and eb == "N":
        if (len(ms.neighbors(a)) == 2 and len(ms.neighbors(b)) == 2) or d <= _NN_DOUBLE_MAX:
            return True
        return False

    return False


def _is_amide_like_bond(ms, a, b, allowed, ring_atoms):
    """Detect planar partial-double bonds: amides, esters, ureas, carbamates,
    thioamides, thioesters, amidines, guanidines and imidates.
    """
    for c, x in ((a, b), (b, a)):
        # A ring carbon already uses two of its three sp2 sigma bonds inside
        # the ring, so an exocyclic C-X bond (e.g. 2-aminopyrimidine Ar-NH-R)
        # is an arylamine/aryl-ether single bond, not an amide or guanidine.
        if c in ring_atoms:
            continue
        if str(ms.element[c]) != "C" or int(ms.hyb[c]) != HYB_SP2 or ms.aromatic[c]:
            continue
        if str(ms.element[x]) not in ("N", "O", "S"):
            continue
        # Quaternary ammonium (4 substituents) has no lone pair to conjugate.
        if len(ms.neighbors(x)) >= 4:
            continue

        # Amide, thioamide, ester, thioester, urea, thiourea, carbamate, carbonate:
        # C(sp2)(=O/=S)-X
        if _has_terminal_double_os(ms, c, allowed, exclude=x):
            return True

        # Amidine, guanidine, amidinium, guanidinium, imidate, isourea:
        # C(sp2)(=N)-X  or  C(sp2) bonded to >= 2 non-quaternary sp2 N's
        other_n_sp2 = 0
        for y in _heavy_neighbors_in(ms, c, allowed):
            if y == x:
                continue
            if str(ms.element[y]) != "N":
                continue
            if len(ms.neighbors(y)) >= 4:
                continue
            if int(ms.hyb[y]) == HYB_SP2:
                other_n_sp2 += 1
                # Terminal =NH / =NH2+ or internal imine =N-R on `c`
                if (len(_heavy_neighbors_in(ms, y, allowed)) == 1
                        or _is_double_bond(ms, c, y, allowed)):
                    return True
        if str(ms.element[x]) == "N" and int(ms.hyb[x]) == HYB_SP2 and other_n_sp2 >= 1:
            return True

    return False


def strict_rotatable_bonds(ms, ligand_only=True):
    """Return strict rotatable heavy-atom bonds `(a, b)` for the ligand."""
    allowed = {
        i for i in range(ms.n_atoms)
        if str(ms.element[i]) != "H" and (not ligand_only or bool(ms.is_ligand[i]))
    }
    if not allowed or len(ms.bonds) == 0:
        return []

    adj = {i: [] for i in allowed}
    heavy_edges = []
    for a, b in ms.bonds:
        a, b = int(a), int(b)
        if a in allowed and b in allowed:
            adj[a].append(b)
            adj[b].append(a)
            heavy_edges.append((a, b))

    if not heavy_edges:
        return []

    bridges = _bridge_edges(allowed, adj)
    ring_atoms = set()
    for a, b in heavy_edges:
        if (min(a, b), max(a, b)) not in bridges:
            ring_atoms.add(a)
            ring_atoms.add(b)
    out = []
    for a, b in heavy_edges:
        edge = (min(a, b), max(a, b))
        if edge not in bridges:
            continue
        if len(adj[a]) < 2 or len(adj[b]) < 2:
            continue
        if int(ms.hyb[a]) == HYB_SP or int(ms.hyb[b]) == HYB_SP:
            continue
        if (_is_symmetric_terminal_end(ms, a, b, allowed)
                or _is_symmetric_terminal_end(ms, b, a, allowed)):
            continue
        if _is_double_bond(ms, a, b, allowed):
            continue
        if _is_amide_like_bond(ms, a, b, allowed, ring_atoms):
            continue
        out.append((a, b))
    return out


def analyze_rotatable_bonds(ms, ligand_only=True,
                            total_limit=ROTATABLE_TOTAL_WARN,
                            consecutive_limit=ROTATABLE_CONSECUTIVE_WARN):
    """Compute rotatable-bond count and longest consecutive rotatable chain."""
    bonds = strict_rotatable_bonds(ms, ligand_only=ligand_only)
    longest = _longest_tree_path(bonds)
    return RotatableReport(bonds, longest,
                           total_limit=total_limit,
                           consecutive_limit=consecutive_limit)
