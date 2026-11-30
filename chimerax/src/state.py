"""Per-session state: the receptor context, the current pose, the toggles.

Kept in one place so the command layer, the mouse mode, the ViewDock link and
the HTML panel all see the same thing.
"""

from __future__ import annotations

from hitpicking.analysis import Options, ReceptorContext
from hitpicking.handbook import Handbook

_STATE = {}


class HitPickState:
    def __init__(self, session):
        self.session = session
        self.options = Options()
        self.receptor_model = None
        self.context = None          # ReceptorContext
        self.ligand_model = None
        self.result = None           # PoseResult
        self.molsys = None
        self.all_atoms = []          # index -> ChimeraX Atom
        self.handbook = Handbook.load_or_none()
        self.listeners = []          # callables notified when the pose changes
        self.last_hit = None         # last HandbookHit
        self.last_torsion = None     # Torsion for the last clicked bond
        self._sel_handler = None     # selection-changed trigger handler
        self._suppress_selection = False  # True while we set the selection
        self._atom_index_cache = None
        self._close_handlers = []
        self._install_close_handlers()

    def _install_close_handlers(self):
        triggers = getattr(self.session, "triggers", None)
        if triggers is None:
            return
        try:
            if triggers.has_trigger("remove models"):
                self._close_handlers.append(
                    triggers.add_handler("remove models", self._on_models_removed))
            if triggers.has_trigger("begin restore session"):
                self._close_handlers.append(
                    triggers.add_handler("begin restore session", self._on_session_reset))
        except Exception:
            pass

    def _on_models_removed(self, _name, models):
        removed = set(models or ())
        changed = False
        if self.receptor_model is not None and (
                self.receptor_model in removed
                or getattr(self.receptor_model, "id", None) is None):
            self.receptor_model = None
            self.context = None
            changed = True
        if self.ligand_model is not None and (
                self.ligand_model in removed
                or getattr(self.ligand_model, "id", None) is None):
            self.ligand_model = None
            self.result = None
            self.molsys = None
            self.all_atoms = []
            self._atom_index_cache = None
            self.last_hit = None
            self.last_torsion = None
            changed = True
        if changed:
            self.notify()

    def _on_session_reset(self, _name, _data):
        self.receptor_model = None
        self.context = None
        self.ligand_model = None
        self.result = None
        self.molsys = None
        self.all_atoms = []
        self._atom_index_cache = None
        self.last_hit = None
        self.last_torsion = None
        self.notify()

    # ------------------------------------------------------------- helpers

    @property
    def ready(self):
        """Prepared AND still pointing at models that exist.

        A deleted model keeps answering attribute access in ChimeraX, so
        this has to ask whether it is still in the session rather than
        whether the reference is None.
        """
        if self.context is None:
            return False
        rec = self.receptor_model
        if rec is not None and getattr(rec, "id", None) is None:
            return False
        return True

    def atom_index(self, atom):
        """Index of a ChimeraX Atom in the analysed system, or None.

        Cached: this runs on every selection change, and a linear scan over a
        few thousand atoms per click is wasteful. The cache is keyed on the
        identity of the atom list, so it rebuilds whenever a new pose is
        analysed.
        """
        cache = getattr(self, "_atom_index_cache", None)
        if cache is None or cache[0] is not self.all_atoms:
            cache = (self.all_atoms,
                     {id(a): i for i, a in enumerate(self.all_atoms)})
            self._atom_index_cache = cache
        return cache[1].get(id(atom))

    def notify(self):
        for cb in list(self.listeners):
            try:
                cb(self)
            except Exception as e:
                self.session.logger.warning("hitpick listener failed: %s" % e)

    def add_listener(self, cb):
        if cb not in self.listeners:
            self.listeners.append(cb)

    def remove_listener(self, cb):
        if cb in self.listeners:
            self.listeners.remove(cb)


def get_state(session, create=True):
    st = _STATE.get(session)
    if st is None and create:
        st = HitPickState(session)
        _STATE[session] = st
    return st


def clear_state(session):
    _STATE.pop(session, None)
