"""Drawing interactions, labels and highlights in the ChimeraX scene.

Each interaction type gets its own pseudobond group so the user can toggle
types independently from the Model Panel as well as from our own UI.

Colour encodes TYPE; radius and colour saturation encode QUALITY (lines stay
fully opaque so ChimeraX draws them in the opaque pass and a semi-transparent
molecular surface cannot hide them). A weak, badly aligned hydrogen bond is
drawn thin and muted, a textbook one thick and vivid, so the geometry is
readable without opening a panel.
"""

from __future__ import annotations

GROUP_PREFIX = "hitpick "
CENTROID_MODEL = "hitpick centroids"

# Interactions measured between ring centroids rather than between atoms.
# Drawing these to the nearest ring ATOM puts the line in the wrong place and
# gives it the wrong length: a stacking line should run centroid to centroid,
# which is what the distance was measured between.
CENTROID_KINDS = ("pi_stack_parallel", "pi_stack_tshaped", "cation_pi")

# The four atoms a dihedral is measured over. The middle two are the bond
# itself and are already drawn; the outer two are reference atoms chosen by
# the tool, and without showing them the measured angle is unverifiable.
TORSION_GROUP = "torsion"
TORSION_COLOR = (120, 180, 255)

# (r, g, b) 0-255. Chosen to stay distinguishable in both light and dark
# backgrounds and to survive the usual red/green colour-vision deficiencies.
TYPE_COLORS = {
    "hbond":             (90, 160, 255),
    "hbond_charged":     (40, 110, 230),
    "weak_hbond":        (150, 190, 230),
    "salt_bridge":       (235, 110, 60),
    "pi_stack_parallel": (190, 120, 230),
    "pi_stack_tshaped":  (150, 100, 200),
    "cation_pi":         (240, 180, 60),
    "halogen_bond":      (60, 200, 170),
    "hydrophobic":       (170, 170, 170),
    # a coordination bond, not a contact: its own colour, nothing else
    "metal_coordination": (120, 200, 90),
    # Clashes are drawn too: a number in a log is no use when you are looking
    # at the pose. Red for a bad contact, deeper red when it is severe, and a
    # separate colour for the ligand clashing with itself.
    "clash":             (230, 70, 70),
    "severe_clash":      (190, 20, 20),
    "internal_clash":    (235, 130, 40),
}

TYPE_DASHES = {
    "hbond": 6, "hbond_charged": 6, "weak_hbond": 10,
    "salt_bridge": 4, "pi_stack_parallel": 8, "pi_stack_tshaped": 8,
    "cation_pi": 8, "halogen_bond": 6, "hydrophobic": 12,
    "metal_coordination": 0,
    # solid, so a clash reads differently from a favourable interaction at a
    # glance rather than only by colour
    "clash": 0, "severe_clash": 0, "internal_clash": 0,
}

CLASH_KINDS = ("clash", "severe_clash", "internal_clash")

HIGHLIGHT_COLOR = (255, 230, 80, 255)


def group_name(kind):
    return GROUP_PREFIX + kind.replace("_", " ")


def clear_groups(session, kinds=None):
    """Remove our pseudobond groups, leaving everything else alone."""
    from chimerax.atomic import PseudobondGroup
    removed = []
    for m in list(session.models):
        if isinstance(m, PseudobondGroup) and m.name.startswith(GROUP_PREFIX):
            if kinds is None or m.name in {group_name(k) for k in kinds}:
                removed.append(m)
    if removed:
        session.models.close(removed)
    if kinds is None:
        clear_centroids(session)
        clear_stranded(session)
    return len(removed)


STRANDED_MODEL = "hitpick stranded"
# Fully opaque (alpha = 255): it is already an open wireframe mesh, and any
# alpha < 255 pushes it into ChimeraX's transparent pass where a
# semi-transparent pocket surface hides it under single-layer transparency.
STRANDED_COLOR = (255, 61, 187, 255)
STRANDED_RADIUS = 0.7                     # A; just clear of a stick


def clear_stranded(session):
    doomed = [m for m in list(session.models)
              if getattr(m, "name", "") == STRANDED_MODEL]
    if doomed:
        session.models.close(doomed)


def draw_stranded(session, unsatisfied, all_atoms):
    """A wire cage around each stranded H-bond donor or acceptor.

    These used to be words on the atom, "stranded acceptor" three times
    over on one ligand, which covered the chemistry they were about. A
    cage says where; the panel card says which and why. It cannot be
    picked, so a click on the atom inside still reaches the atom.
    Returns the number of cages drawn.
    """
    clear_stranded(session)
    atoms = [all_atoms[u.atom] for u in (unsatisfied or ())
             if 0 <= u.atom < len(all_atoms)]
    if not atoms:
        return 0
    import numpy as np
    from chimerax.atomic import Atom
    from chimerax.core.models import Model
    from chimerax.geometry import Places
    from chimerax.graphics import Drawing
    from chimerax.surface.shapes import sphere_geometry2

    sas = np.zeros((len(atoms), 4), np.float32)
    for i, a in enumerate(atoms):
        sas[i, :3] = a.scene_coord
        sas[i, 3] = (a.radius + 0.15 if a.draw_mode == Atom.SPHERE_STYLE
                     else STRANDED_RADIUS)
    m = Model(STRANDED_MODEL, session)
    d = Drawing("cages")
    va, na, ta = sphere_geometry2(24)
    d.set_geometry(va, na, ta)
    d.display_style = d.Mesh
    d.positions = Places(shift_and_scale=sas)
    d.colors = np.array([STRANDED_COLOR] * len(atoms), np.uint8)
    d.pickable = False
    m.pickable = False
    m.add_drawing(d)
    session.models.add([m])
    return len(atoms)


def label_stranded(session, unsatisfied, all_atoms):
    """"stranded" over "donor"/"acceptor" on each such atom, two lines."""
    texts = {}
    for u in (unsatisfied or ()):
        if 0 <= u.atom < len(all_atoms):
            texts[int(u.atom)] = "stranded\n" + u.role
    return set_label_layer(session, all_atoms, LAYER_STRANDED, texts)


def clear_centroids(session):
    doomed = [m for m in list(session.models)
              if getattr(m, "name", "") == CENTROID_MODEL]
    if doomed:
        session.models.close(doomed)


def _centroid_set(session, create=True):
    """A MarkerSet holding the ring centroids our lines attach to."""
    for m in session.models:
        if getattr(m, "name", "") == CENTROID_MODEL:
            return m
    if not create:
        return None
    from chimerax.markers import MarkerSet
    ms = MarkerSet(session, CENTROID_MODEL)
    session.models.add([ms])
    return ms


def _centroid_marker(session, mset, indices, all_atoms, cache):
    """An (invisible) marker at the centroid of these atoms."""
    import numpy as np
    key = tuple(sorted(int(i) for i in indices))
    if key in cache:
        return cache[key]
    try:
        pts = [all_atoms[i].scene_coord for i in key
               if 0 <= i < len(all_atoms)]
    except Exception:
        return None
    if not pts:
        return None
    c = np.mean(pts, axis=0)
    try:
        # The marker must stay DISPLAYED: a pseudobond is shown only when
        # both endpoint atoms are shown, so hiding the marker made the
        # stacking line undrawable. Tiny and fully transparent instead, so
        # the line appears and the dot does not.
        m = mset.create_marker(c, (180, 180, 180, 0), 0.01)
        m.display = True
        m.radius = 0.01
        m.color = (180, 180, 180, 0)
    except Exception:
        return None
    cache[key] = m
    return m


# ChimeraX draws its own hydrogen bonds at 0.075, so that is the default here
# too: a tool that sits alongside ViewDock should not shout over it. Quality
# still modulates the width, but gently - the previous range went to 0.18 for
# interactions and 0.30 for clashes, up to four times ChimeraX's own.
DEFAULT_LINE_WIDTH = 0.075
_WIDTH = {}


def line_width(session=None):
    return _WIDTH.get(session, DEFAULT_LINE_WIDTH)


def set_line_width(session, width):
    _WIDTH[session] = max(0.005, float(width))
    return _WIDTH[session]


def _quality_style(quality, kind, base=None):
    """Radius and opaque colour from the geometric quality.

    Pseudobonds must keep alpha = 255: under ChimeraX's default single-layer
    transparency, any pseudobond with alpha < 255 is rendered in the
    transparent pass and hidden behind a semi-transparent molecular surface.
    Quality is conveyed by radius and colour saturation instead.
    """
    q = max(0.0, min(1.0, float(quality)))
    base = DEFAULT_LINE_WIDTH if base is None else base
    # 0.7x at the worst, 1.25x at the best: visible but not a different tool
    radius = base * (0.7 + 0.55 * q)
    r, g, b = TYPE_COLORS.get(kind, (200, 200, 200))
    sat = 0.55 + 0.45 * q
    r = int(round(r * sat + 160 * (1.0 - sat)))
    g = int(round(g * sat + 160 * (1.0 - sat)))
    b = int(round(b * sat + 160 * (1.0 - sat)))
    return radius, (r, g, b, 255)


def draw_interactions(session, interactions, all_atoms, show_lengths=True,
                      show_angles=False, min_quality=0.0, show_limits=False):
    """Draw each interaction as a pseudobond, grouped by type.

    Ring-centroid interactions (stacking, cation-pi) have no single atom to
    attach to, so they are drawn to the ring atom nearest the partner. This is
    a rendering compromise and is noted in the label rather than hidden.
    """
    from chimerax.atomic import Atoms
    import numpy as np

    clear_groups(session)
    mset = None
    centroid_cache = {}
    hidden = {}
    by_kind = {}
    for it in interactions:
        if it.quality < min_quality:
            continue
        by_kind.setdefault(it.kind, []).append(it)

    made = {}
    for kind, items in by_kind.items():
        name = group_name(kind)
        pbg = session.pb_manager.get_group(name, create=True)
        pbg.dashes = TYPE_DASHES.get(kind, 6)
        pbg.color = TYPE_COLORS.get(kind, (200, 200, 200)) + (255,)
        for it in items:
            if kind in CENTROID_KINDS:
                if mset is None:
                    mset = _centroid_set(session)
                a1 = _endpoint(session, mset, it.lig_atoms, all_atoms,
                               centroid_cache, it.rec_atoms)
                a2 = _endpoint(session, mset, it.rec_atoms, all_atoms,
                               centroid_cache, it.lig_atoms)
            else:
                a1 = _representative_atom(it.lig_atoms, it.rec_atoms, all_atoms)
                a2 = _representative_atom(it.rec_atoms, it.lig_atoms, all_atoms)
            if a1 is None or a2 is None or a1 is a2:
                continue
            try:
                pb = pbg.new_pseudobond(a1, a2)
            except Exception:
                continue
            radius, rgba = _quality_style(it.quality, kind,
                                          base=line_width(session))
            pb.radius = radius
            pb.color = rgba
            # Note: shown_when_atoms_hidden concerns the atoms' hide BITS
            # (ribbon depiction) and is True by default; it does not help
            # here. `pb.shown` requires both endpoint atoms to be DISPLAYED,
            # so a line to an undisplayed water or side chain cannot be drawn
            # at all. draw_interactions reports how many are affected and
            # `hitpick reveal` fixes them.
            try:
                pb._hitpick_text = interaction_label_text(
                    it, show_lengths, show_angles, show_limits)
                pb._hitpick_band = interaction_band(it)
                pb.hitpick_kind = kind
            except Exception:
                pass
        if pbg.num_pseudobonds == 0:
            session.models.close([pbg])
        else:
            if pbg not in session.models:
                session.models.add([pbg])
            made[kind] = pbg.num_pseudobonds
            hidden[kind] = sum(1 for pb in pbg.pseudobonds if not pb.shown)

    total_hidden = sum(hidden.values())
    if total_hidden:
        session.logger.info(
            "hitpick: %d interaction line(s) point at atoms that are not "
            "displayed, so ChimeraX cannot draw them. Use "
            "<b>hitpick reveal</b> to show those residues."
            % total_hidden, is_html=True)
    return made


def _endpoint(session, mset, group, all_atoms, cache, other_group):
    """Where a centroid-measured line should start or end.

    A ring contributes its centroid; a single atom (the cation of a cation-pi)
    contributes itself.
    """
    if len(group) >= 3:
        m = _centroid_marker(session, mset, group, all_atoms, cache)
        if m is not None:
            return m
    return _representative_atom(group, other_group, all_atoms)


def _representative_atom(group, other_group, all_atoms):
    """The atom of `group` closest to `other_group`, for drawing a line."""
    import numpy as np
    if not group:
        return None
    try:
        atoms = [all_atoms[int(i)] for i in group if 0 <= int(i) < len(all_atoms)]
        others = [all_atoms[int(i)] for i in other_group
                  if 0 <= int(i) < len(all_atoms)]
    except Exception:
        return None
    if not atoms:
        return None
    if len(atoms) == 1 or not others:
        return atoms[0]
    oc = np.mean([a.scene_coord for a in others], axis=0)
    best, bd = None, None
    for a in atoms:
        d = float(np.linalg.norm(a.scene_coord - oc))
        if bd is None or d < bd:
            best, bd = a, d
    return best


LABEL_ATTR = "hitpick_label"
_ATTR_REGISTERED = set()

# ---------------------------------------------------------------------------
# Atom labels come from three independent places and an atom can only carry
# one label, so they are composed in layers rather than written over each
# other.
#
# What went wrong without this: `label_strain` wrote "eclipsed" onto an atom
# and `show_torsion` wrote "1".."4" onto the four atoms of the bond you
# clicked, both into the same attribute. Clicking a strained bond therefore
# ERASED the word that told you it was strained; clicking the next bond did
# not bring it back, because nothing remembered it; and the digits from
# every bond you had clicked stayed on screen for good, because clearing
# only removed the pseudobonds.
#
# Each layer is now stored separately, the drawn text is their join, and a
# layer can be replaced or dropped without touching the others.
LAYER_STRAIN = "strain"
LAYER_TORSION = "torsion"
LAYER_VALUE = "value"
# Drawing order, and colour priority: the digits you just asked for outrank
# a standing strain note, which outranks a handbook value.
LAYER_STRANDED = "stranded"
LAYER_ORDER = (LAYER_TORSION, LAYER_STRAIN, LAYER_VALUE, LAYER_STRANDED)
LAYER_PARTS = "hitpick_label_parts"

# One label3d call carries one colour, so atoms are grouped by whichever
# layer is on top. The torsion colour has to be worked out against the
# current background, which is why this is a function.
STRAIN_TEXT_COLOR = (200, 90, 30, 255)
STRANDED_TEXT_COLOR = (205, 40, 150, 255)


def _layer_colors(session):
    return {LAYER_TORSION: _readable_text_color(session, TORSION_COLOR),
            LAYER_STRAIN: STRAIN_TEXT_COLOR,
            LAYER_VALUE: None,
            LAYER_STRANDED: STRANDED_TEXT_COLOR}


def _register_attrs(session):
    """Register the per-object label attribute once per session.

    Labelling through the `attribute=` argument lets every atom or
    pseudobond carry its own text in a single call. Building one `label`
    COMMAND per atom from a spec string is what the earlier version did, and
    it failed silently for ligands with no chain id - which is why clicking
    "Label pKBHX" appeared to delete every label instead of adding any.
    """
    if session in _ATTR_REGISTERED:
        return
    from chimerax.atomic import Atom, Pseudobond
    for cls in (Atom, Pseudobond):
        try:
            cls.register_attr(session, LABEL_ATTR, "Syto",
                              attr_type=str)
        except Exception:
            pass          # already registered by an earlier session
    # The layer dict is deliberately NOT registered as a session attribute:
    # it is scratch state for composing the text, and the composed text is
    # what a saved session should carry.
    _ATTR_REGISTERED.add(session)


# ----------------------------------------------------------- label layers

def _parts(atom):
    d = getattr(atom, LAYER_PARTS, None)
    return dict(d) if isinstance(d, dict) else {}


def _compose(atom, parts):
    """Write the layers back, and return the text that should be drawn."""
    # The stranded note is two short lines under whatever else is there,
    # not one more item on a line that is already long.
    text = " \u00b7 ".join(parts[k] for k in LAYER_ORDER
                           if parts.get(k) and k != LAYER_STRANDED)
    if parts.get(LAYER_STRANDED):
        text = (text + "\n" if text else "") + parts[LAYER_STRANDED]
    try:
        setattr(atom, LAYER_PARTS, parts)
        setattr(atom, LABEL_ATTR, text)
    except Exception:
        return ""
    return text


def _top_layer(parts):
    for k in LAYER_ORDER:
        if parts.get(k):
            return k
    return None


def set_label_layer(session, all_atoms, layer, texts, color=None):
    """Replace one layer of atom labels, leaving the other layers alone.

    `texts` maps an atom index to the text for this layer; an index left out
    loses its text for this layer only. Returns how many atoms carry text
    in this layer afterwards.
    """
    from chimerax.atomic import Atoms
    from chimerax.core.objects import Objects
    from chimerax.label.label3d import label, label_delete

    if not all_atoms:
        return 0
    _register_attrs(session)

    texts = {int(k): str(v) for k, v in (texts or {}).items() if v}
    touched = []
    for i, a in enumerate(all_atoms):
        parts = _parts(a)
        want = texts.get(i)
        if parts.get(layer) == want:
            if want:
                touched.append(a)
            continue
        if want:
            parts[layer] = want
        else:
            parts.pop(layer, None)
        _compose(a, parts)
        touched.append(a) if want else None

    # redraw everything that still has any label, grouped by which layer is
    # on top, because one label3d call carries one colour
    labelled = [a for a in all_atoms if getattr(a, LABEL_ATTR, "")]
    stale = [a for a in all_atoms
             if getattr(a, LABEL_ATTR, None) is not None
             and not getattr(a, LABEL_ATTR, "")]
    try:
        if stale:
            label_delete(session, Objects(atoms=Atoms(stale)), "atoms")
    except Exception:
        pass
    if not labelled:
        return 0

    colors = _layer_colors(session)
    if color is not None:
        colors[layer] = color
    groups = {}
    for a in labelled:
        groups.setdefault(_top_layer(_parts(a)), []).append(a)
    for top, atoms in groups.items():
        try:
            label(session, Objects(atoms=Atoms(atoms)), "atoms",
                  attribute=LABEL_ATTR, bg_color=_label_backdrop(session),
                  color=colors.get(top), height=ATOM_LABEL_HEIGHT)
        except Exception:
            continue
    _stack_multiline(session, labelled)
    return len([a for a in all_atoms if _parts(a).get(layer)])


def _stack_multiline(session, atoms):
    """Draw labels whose text has line breaks as stacked lines.

    ChimeraX paints a 3D label with one drawText call, which ignores a
    newline. Its label objects do take a ready-made image, so each line
    is rendered separately and the images stacked. A label that is back
    to one line gets its image taken away again, or it would keep
    showing the old words.
    """
    try:
        import numpy as np
        from chimerax.graphics import text_image_rgba
        from chimerax.label.label3d import labels_model
        from Qt.QtCore import QCoreApplication
    except Exception:
        return 0
    gui = QCoreApplication.instance() is not None
    done = 0
    dirty = set()
    for a in atoms:
        try:
            lm = labels_model(a.structure)
            los = lm.labels([a]) if lm is not None else []
        except Exception:
            continue
        if not los:
            continue
        lo = los[0]
        lines = (getattr(a, LABEL_ATTR, "") or "").split("\n")
        if len(lines) < 2:
            if lo.custom_image is not None:
                lo.custom_image = None
                dirty.add(lm)
            continue
        lo.height = ATOM_LABEL_HEIGHT * len(lines)
        dirty.add(lm)
        done += 1
        if not gui:
            continue          # no fonts without a GUI; the text is still set
        bg = lo.background
        xpad = 0 if bg is None else int(.2 * lo.size)
        imgs = [text_image_rgba(t, tuple(lo.color), lo.size, lo.font,
                                background_color=bg, xpad=xpad)
                for t in lines]
        w = max(i.shape[1] for i in imgs)
        fill = (0, 0, 0, 0) if bg is None else tuple(bg)
        rows = []
        for im in reversed(imgs):         # row 0 of an image is its bottom
            pad = np.empty((im.shape[0], w, 4), np.uint8)
            pad[:] = fill
            x0 = (w - im.shape[1]) // 2
            pad[:, x0:x0 + im.shape[1]] = im
            rows.append(pad)
        lo.custom_image = np.concatenate(rows, axis=0)
    for lm in dirty:
        lm.update_labels()
    return done


def clear_label_layer(session, all_atoms, layer):
    return set_label_layer(session, all_atoms, layer, {})


# How a geometric term is doing against its literature envelope. The score
# is already 1.0 at the ideal and 0 at the limit, so these are just names for
# bands of it.
GOOD, MARGINAL, EDGE = "good", "marginal", "edge"
BAND_COLORS = {
    GOOD:     (30, 140, 70),      # comfortably inside the limits
    MARGINAL: (200, 130, 20),     # inside, but well off ideal
    EDGE:     (200, 50, 40),      # only just inside; treat with suspicion
}
BAND_CUTOFFS = (0.55, 0.25)       # >=0.55 good, >=0.25 marginal, else edge


def quality_band(value):
    if value >= BAND_CUTOFFS[0]:
        return GOOD
    if value >= BAND_CUTOFFS[1]:
        return MARGINAL
    return EDGE


def interaction_band(it):
    """The band of the WORST term, which is what decides whether to trust it.

    A hydrogen bond at a perfect distance but 125 degrees off linear is not a
    good hydrogen bond, and averaging would hide that.
    """
    comps = [v for v in it.components.values() if v is not None]
    return quality_band(min(comps)) if comps else quality_band(it.quality)


def _fmt_range(lo, hi):
    return "%g-%g" % (round(lo, 2), round(hi, 2))


def interaction_label_text(it, show_lengths=True, show_angles=False,
                           show_limits=False, show_quality=False):
    """The text drawn on one interaction line.

    Deliberately terse. Colour carries whether the geometry is within its
    limits, so the text does not have to; `show_limits` adds the envelope in
    brackets for anyone who wants the numbers on screen.
    """
    crit = it.criterion
    parts = []
    if show_lengths:
        if show_limits:
            parts.append("%.2f[%s]" % (it.distance,
                                       _fmt_range(crit.d_min, crit.d_max)))
        else:
            parts.append("%.2f" % it.distance)
    if show_angles:
        for k, v in it.angles.items():
            if v is None or v != v:          # NaN: not measurable
                continue
            name = _short_angle(k)
            if k in ("offset", "centroid"):
                parts.append("%s%.1fA" % (name, v))
            elif show_limits and k in crit.angles:
                limit, ideal = crit.angles[k]
                bound = ("%g+" % limit) if ideal >= limit else ("<%g" % limit)
                parts.append("%s%.0f[%s]" % (name, v, bound))
            else:
                parts.append("%s%.0f" % (name, v))
    if show_quality:
        parts.append("q%.2f" % it.quality)
    return " ".join(parts)


def _short_angle(name):
    """Abbreviations kept very short: these are drawn over the structure."""
    return {"dha": "DHA", "haa": "HAX", "interplanar": "tilt",
            "offset": "off", "normal_offset": "off",
            "cxa": "CXA", "xay": "XAY"}.get(name, name)


def draw_clashes(session, strain, all_atoms, show_overlap=True):
    """Draw each clash as a solid pseudobond, grouped by severity.

    Separate groups so the Model Panel can toggle severe clashes, ordinary
    clashes and the ligand's internal clashes independently.
    """
    clear_groups(session, CLASH_KINDS)
    if strain is None:
        return {}

    buckets = {"clash": [], "severe_clash": [], "internal_clash": []}
    for c in strain.clashes:
        buckets["severe_clash" if c.severe else "clash"].append(c)
    for c in strain.internal:
        buckets["internal_clash"].append(c)

    _register_attrs(session)
    made = {}
    for kind, items in buckets.items():
        if not items:
            continue
        pbg = session.pb_manager.get_group(group_name(kind), create=True)
        pbg.dashes = TYPE_DASHES.get(kind, 0)
        r, g, b = TYPE_COLORS[kind]
        pbg.color = (r, g, b, 255)
        for c in items:
            if not (0 <= c.i < len(all_atoms) and 0 <= c.j < len(all_atoms)):
                continue
            try:
                pb = pbg.new_pseudobond(all_atoms[c.i], all_atoms[c.j])
            except Exception:
                continue
            # thickness grows with the overlap so the worst one stands out,
            # but stays in the same family of widths as everything else
            base = line_width(session)
            pb.radius = base * (1.0 + min(0.8, 0.6 * c.overlap))
            pb.color = (r, g, b, 255)
            try:
                pb._hitpick_text = ("%.2f over" % c.overlap) if show_overlap else ""
                pb.hitpick_kind = kind
            except Exception:
                pass
        if pbg.num_pseudobonds == 0:
            session.models.close([pbg])
            continue
        if pbg not in session.models:
            session.models.add([pbg])
        made[kind] = pbg.num_pseudobonds
    return made


def label_strain(session, strain, all_atoms):
    """Put a short note on the atoms of each strain finding.

    Eclipsed torsions and puckered rings have no two atoms to draw a line
    between, so they are labelled on the atom instead.

    This writes one LAYER, so clicking a bond to read its torsion no longer
    erases the word that said the bond was strained.
    """
    from chimerax.atomic import Atoms
    from chimerax.core.objects import Objects
    from chimerax.label.label3d import label

    texts = {}
    for f in (strain.findings if strain is not None else ()):
        if not f.atoms:
            continue
        anchor = f.atoms[len(f.atoms) // 2]
        if not (0 <= anchor < len(all_atoms)):
            continue
        short = {"eclipsed_torsion": "eclipsed", "eclipsed": "eclipsed",
                 "nonplanar_ring": "puckered",
                 "twisted_amide": "twisted amide",
                 "twisted_out_of_conjugation": "out of plane %.0f" % abs(f.value),
                 "forced_planar": "forced flat"}.get(f.kind, f.kind)
        texts[int(anchor)] = short
    # Always set the layer, even when empty: a pose with no strain has to
    # clear the notes left by the previous one.
    return set_label_layer(session, all_atoms, LAYER_STRAIN, texts)


def label_interactions(session, interactions=None, all_atoms=None,
                       show_lengths=True, show_angles=False,
                       show_limits=False):
    """Label each interaction line with its own geometry.

    Uses one label call over a per-pseudobond attribute, so distance AND
    angles can differ per line. The previous version labelled whole groups
    with a fixed "{0.length}" format, which is why switching angles on
    changed nothing.
    """
    from chimerax.atomic import PseudobondGroup
    from chimerax.core.objects import Objects
    from chimerax.label.label3d import label

    _register_attrs(session)
    if not show_lengths and not show_angles:
        clear_interaction_labels(session)
        return 0

    n = 0
    for m in list(session.models):
        if not isinstance(m, PseudobondGroup) or not m.name.startswith(GROUP_PREFIX):
            continue
        pbs = m.pseudobonds
        if len(pbs) == 0:
            continue
        for pb in pbs:
            text = getattr(pb, "_hitpick_text", None)
            if text is None:
                try:
                    text = "%.2f A" % pb.length
                except Exception:
                    text = ""
            try:
                setattr(pb, LABEL_ATTR, text)
            except Exception:
                continue
        kind = m.name[len(GROUP_PREFIX):].replace(" ", "_")
        # One label call per band, so the colour can say whether THIS
        # interaction's geometry is within its limits rather than merely
        # repeating what the line colour already says about its type.
        by_band = {}
        for pb in pbs:
            by_band.setdefault(getattr(pb, "_hitpick_band", GOOD), []).append(pb)
        for band, group in by_band.items():
            rgb = BAND_COLORS.get(band, TYPE_COLORS.get(kind, (60, 60, 60)))
            if kind in CLASH_KINDS:
                rgb = TYPE_COLORS[kind]
            from chimerax.atomic import Pseudobonds
            try:
                label(session, Objects(pseudobonds=Pseudobonds(group)),
                      "pseudobonds", attribute=LABEL_ATTR,
                      color=_readable_text_color(session, rgb),
                      bg_color=_label_backdrop(session),
                      height=LABEL_HEIGHT)
                n += len(group)
            except Exception as e:
                session.logger.info("hitpick: could not label %s (%s)"
                                    % (m.name, e))
    return n


# Label size in scene units. Interaction labels cluster in a small volume, so
# they are kept small; atom annotations are smaller still.
LABEL_HEIGHT = 0.35
ATOM_LABEL_HEIGHT = 0.3


def _scene_background(session):
    try:
        bg = session.main_view.background_color
        return tuple(int(255 * c) for c in bg[:3])
    except Exception:
        return (255, 255, 255)


def _label_backdrop(session):
    """A translucent plate in the scene background colour.

    Without it, label text sits directly on sticks and surfaces and is
    effectively unreadable - which is exactly how it looked the first time
    this was rendered.
    """
    r, g, b = _scene_background(session)
    return (r, g, b, 190)


def _readable_text_color(session, rgb):
    """Darken or lighten the type colour until it reads on the backdrop."""
    r, g, b = _scene_background(session)
    light_bg = (0.299 * r + 0.587 * g + 0.114 * b) > 140
    cr, cg, cb = rgb
    if light_bg:
        f = 0.65                      # darken for a light background
        return (int(cr * f), int(cg * f), int(cb * f), 255)
    f = 0.4                           # lighten for a dark one
    return (int(cr + (255 - cr) * f), int(cg + (255 - cg) * f),
            int(cb + (255 - cb) * f), 255)


def clear_interaction_labels(session):
    from chimerax.atomic import PseudobondGroup
    from chimerax.core.objects import Objects
    from chimerax.label.label3d import label_delete
    for m in list(session.models):
        if not isinstance(m, PseudobondGroup) or not m.name.startswith(GROUP_PREFIX):
            continue
        try:
            label_delete(session, Objects(pseudobonds=m.pseudobonds),
                         "pseudobonds")
        except Exception:
            pass


def annotate_atoms(session, labels, all_atoms, clear_first=True):
    """Put handbook values (e.g. pKBHX) on atoms in the 3D view.

    `labels` maps atom index -> text. Only OUR atoms are relabelled; other
    labels in the session are left alone.
    """
    from chimerax.atomic import Atoms
    from chimerax.core.objects import Objects
    from chimerax.label.label3d import label

    texts = {int(i): str(t) for i, t in labels.items()
             if 0 <= int(i) < len(all_atoms)}
    # `clear_first` only ever meant "replace the previous VALUES", which is
    # what replacing this layer does. It no longer takes the strain notes
    # and torsion numbers with it.
    if not clear_first:
        for i, a in enumerate(all_atoms):
            keep = _parts(a).get(LAYER_VALUE)
            if keep and i not in texts:
                texts[i] = keep
    return set_label_layer(session, all_atoms, LAYER_VALUE, texts)


def clear_atom_labels(session, all_atoms=None):
    """Delete every atom label this tool drew, in all layers.

    This is the "Clear labels" button and `hitpick clear`. To drop one kind
    of label and leave the rest, use clear_label_layer.
    """
    from chimerax.atomic import Atoms
    from chimerax.core.objects import Objects
    from chimerax.label.label3d import label_delete
    if not all_atoms:
        return
    ours = [a for a in all_atoms if getattr(a, LABEL_ATTR, None)]
    for a in ours:
        try:
            setattr(a, LAYER_PARTS, {})
            setattr(a, LABEL_ATTR, "")
        except Exception:
            pass
    if not ours:
        return
    try:
        label_delete(session, Objects(atoms=Atoms(ours)), "atoms")
    except Exception:
        pass


def highlight(session, indices, all_atoms):
    """Select the atoms of a moiety so the user can see what was clicked.

    Flags the change as ours: the handbook also listens for selection changes
    to decide what the user clicked, and highlighting a moiety must not look
    like a new click and recurse.
    """
    from chimerax.atomic import Atoms
    try:
        sel = [all_atoms[int(i)] for i in indices
               if 0 <= int(i) < len(all_atoms)]
    except Exception:
        return 0
    if not sel:
        return 0
    from .state import get_state
    st = get_state(session)
    st._suppress_selection = True
    try:
        session.selection.clear()
        Atoms(sel).selected = True
    finally:
        st._suppress_selection = False
    return len(sel)


def show_torsion(session, torsion, all_atoms, label=True):
    """Mark the four atoms a torsion is measured over.

    The central pair is the rotatable bond; the outer pair are the reference
    atoms this tool picked. Which ones they are changes the number, so they
    are drawn rather than left implicit.
    """
    from chimerax.atomic import Atoms
    from chimerax.core.objects import Objects
    from chimerax.label.label3d import label as label3d

    clear_groups(session, (TORSION_GROUP,))
    if torsion is None:
        return 0
    idx = [int(i) for i in torsion.atoms]
    if len(idx) != 4 or any(not (0 <= i < len(all_atoms)) for i in idx):
        return 0
    atoms = [all_atoms[i] for i in idx]

    pbg = session.pb_manager.get_group(group_name(TORSION_GROUP), create=True)
    pbg.dashes = 4
    pbg.color = TORSION_COLOR + (255,)
    _register_attrs(session)
    # the two reference arms; the middle bond is covalent and already drawn
    for a, b, text in ((atoms[0], atoms[1], "1"), (atoms[2], atoms[3], "4")):
        try:
            pb = pbg.new_pseudobond(a, b)
        except Exception:
            continue
        pb.radius = line_width(session) * 0.8
        pb.color = TORSION_COLOR + (255,)
        try:
            pb._hitpick_text = ""
            pb.hitpick_kind = TORSION_GROUP
        except Exception:
            pass
    if pbg.num_pseudobonds == 0:
        session.models.close([pbg])
    elif pbg not in session.models:
        session.models.add([pbg])

    st = None
    try:
        from .state import get_state
        st = get_state(session)
        st._suppress_selection = True
        session.selection.clear()
        Atoms(atoms).selected = True
    except Exception:
        pass
    finally:
        if st is not None:
            st._suppress_selection = False

    # One layer, replaced wholesale, so the digits from the bond clicked
    # before this one go away instead of piling up on the model, and the
    # strain note on an atom that happens to be in this torsion survives
    # beside its number rather than being overwritten by it.
    set_label_layer(session, all_atoms, LAYER_TORSION,
                    {idx[k]: "%d" % (k + 1) for k in range(4)} if label
                    else {})
    return len(atoms)


def clear_torsion(session, all_atoms=None):
    """Drop the torsion marks, and ONLY those.

    This used to call clear_atom_labels, which deletes every label the tool
    has drawn - handbook values and strain notes included - because they all
    shared one attribute.
    """
    clear_groups(session, (TORSION_GROUP,))
    if all_atoms:
        clear_label_layer(session, all_atoms, LAYER_TORSION)


# Atoms this tool turned on, per session, so they can be turned off again
# without touching anything the user displayed themselves.
_REVEALED = {}


def reveal_partners(session, interactions, all_atoms, show=True):
    """Display the atoms an interaction points at, or put them back.

    A line drawn to a hidden atom still reads, but showing the partner makes
    it obvious what is being contacted. Off by default because it changes
    the display state of the user's own models.

    Reversible, and only over what WE changed. `show=False` hides exactly
    the atoms this function turned on and nothing else - hiding everything
    an interaction touches would switch off whatever the user had already
    chosen to see, which is not undoing our own change but making another.
    """
    from chimerax.atomic import Atoms

    if not show:
        was = _REVEALED.pop(session, None)
        if not was:
            return 0
        try:
            kept = [a for a in was if not a.deleted]
            if kept:
                Atoms(kept).displays = False
            return len(kept)
        except Exception:
            return 0

    sel = []
    for it in interactions:
        for i in tuple(it.lig_atoms) + tuple(it.rec_atoms):
            if 0 <= int(i) < len(all_atoms):
                sel.append(all_atoms[int(i)])
    if not sel:
        return 0
    try:
        atoms = Atoms(sel).unique_residues.atoms
        # Record only what was hidden before we touched it; an atom the
        # user already had on is not ours to turn off later.
        hidden = [a for a, on in zip(atoms, atoms.displays) if not on]
        atoms.displays = True
    except Exception:
        return 0
    _REVEALED.setdefault(session, [])
    have = set(id(a) for a in _REVEALED[session])
    _REVEALED[session].extend(a for a in hidden if id(a) not in have)
    return len(hidden)


def legend_text(counts):
    if not counts:
        return "no interactions detected"
    return "  ".join("%s %d" % (k.replace("_", " "), v)
                     for k, v in sorted(counts.items()))
