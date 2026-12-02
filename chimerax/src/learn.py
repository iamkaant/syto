"""`hitpick learn` - active learning over the grades given at a party.

Nothing here is imported until one of these commands is run, so a user who
only wants the handbook never loads the model, the features or numpy's
linear algebra paths.

Grades come from ViewDock's own Rating column where it is running - good,
maybe and bad, with the g/m/b hotkeys - so there is no second place to
record an opinion. Without ViewDock, `hitpick learn grade` sets one
directly on the displayed pose.
"""

from __future__ import annotations

import os

_SESSIONS = {}


class LearnState:
    """The learner plus the pose features gathered so far."""

    def __init__(self, session):
        from hitpicking.al import Learner
        self.session = session
        self.learner = Learner(seed=0)
        self.keys = {}            # key -> ChimeraX structure
        self.last_ranked = []
        self.waiting = 0          # rated in ViewDock but not yet featurised
        self.assumed = set()      # graded by assumption, not by a person
        self.assumed_grade = None
        self._score_cache = None  # (n_poses, suggestion) - see suggest_score_terms

    # ------------------------------------------------------------ poses

    def key_for(self, structure):
        data = getattr(structure, "viewdock_data", None) or {}
        name = data.get("Name") or structure.name
        return "%s|%s" % (structure.id_string, str(name).strip())

    def add(self, structure, result):
        key = self.key_for(structure)
        self.learner.add_pose(key, result)
        self.keys[key] = structure
        return key

    # ----------------------------------------------- docking score terms

    def available_scores(self, limit=400):
        """The numeric terms the loaded poses carry.

        Read straight off ViewDock's structures rather than from the
        learner, so the choice can be made - and seen to be right - before
        the slow collect, not after it. Falls back to what has already been
        featurised when ViewDock is not running.
        """
        from . import adapter, viewdock_link as vl
        samples = []
        try:
            for s in vl.rated_structures(self.session)[:limit]:
                d = adapter.pose_scores(s)
                if d:
                    samples.append(d)
        except Exception:
            samples = []
        if not samples:
            samples = self.learner.observed_scores()[:limit]
        return samples

    def suggest_score_terms(self, refresh=False):
        """What to feed the model, with the evidence.

        Cached on the loaded pose count + observed score count: the panel
        asks for this on every refresh, and walking a few thousand ViewDock
        structures each time a pose is clicked would be felt.
        """
        from hitpicking.al import scoreterms
        from . import viewdock_link as vl
        try:
            structs = vl.rated_structures(self.session)
            n = (len(structs),
                 id(structs[0]) if structs else 0,
                 len(self.learner.scores))
        except Exception:
            n = (-1, 0, len(self.learner.scores))
        if not refresh and self._score_cache and self._score_cache[0] == n:
            return self._score_cache[1]
        info = scoreterms.suggest(self.available_scores())
        self._score_cache = (n, info)
        return info

    def set_score_terms(self, terms):
        """Apply a selection, rewriting the score columns already collected."""
        return self.learner.set_score_terms(terms)

    # ----------------------------------------------------------- grades

    def pull_viewdock_ratings(self):
        """Take grades from ViewDock's Rating column.

        ViewDock stores 0 unrated, 1 bad, 2 maybe, 3 good, which is already
        the ordinal scale the model wants.

        Returns (applied, waiting) where `waiting` counts poses that are
        rated but not yet featurised. Those used to be dropped in silence,
        so grading in ViewDock before pressing "Analyse poses" lost the lot.
        """
        from . import viewdock_link as vl
        vd_pulled = getattr(self, "_vd_pulled", None)
        if vd_pulled is None:
            vd_pulled = self._vd_pulled = set()
        n = waiting = 0
        for structure, rating in vl.iter_rated(self.session):
            key = self.key_for(structure)
            if rating <= 0:
                if key in vd_pulled and key not in self.assumed:
                    self.learner.grades.set(key, None)
                    vd_pulled.discard(key)
                continue
            if key not in self.learner.features:
                waiting += 1
                continue
            if self.learner.grades.rank(key) != int(rating) - 1:
                self.learner.grade(key, int(rating) - 1)
            vd_pulled.add(key)
            # A real click always wins over an assumption, and stops being
            # counted as one.
            self.assumed.discard(key)
            n += 1
        self.waiting = waiting
        return n, waiting

    # -------------------------------------------------------- assumptions

    def assume_unrated(self, grade):
        """Grade every featurised, unrated pose as `grade`.

        Some people work a hit-picking list by exception: they walk the whole
        thing, press b or m on what they object to, and leave the rest alone.
        For them "unrated" is not "unseen", it is "no objection" - and a
        model trained only on the objections learns what to reject and
        nothing about what to keep. ViewDock has nowhere to record that
        distinction, so it has to be asserted here, and only by someone who
        knows the list was walked end to end.

        The keys are remembered so the assumption stays separable from the
        grades a person actually gave: `forget_assumed` takes it back, a
        later click overrides it, and the panel reports the two apart.
        """
        self.pull_viewdock_ratings()
        lr = self.learner
        n = 0
        for key in lr.features:
            if key in lr.grades:
                continue
            lr.grade(key, grade)
            self.assumed.add(key)
            n += 1
        if n or self.assumed:
            self.assumed_grade = grade
        return n

    def forget_assumed(self):
        """Drop every assumed grade, keeping the ones a person gave."""
        n = 0
        for key in list(self.assumed):
            self.learner.grades.set(key, None)
            n += 1
        self.assumed.clear()
        self.assumed_grade = None
        return n

    def human_counts(self):
        """Grade counts split into what was clicked and what was assumed."""
        lr = self.learner
        human = {g: 0 for g in lr.grades.options}
        assumed = {g: 0 for g in lr.grades.options}
        for key in lr.grades.keys():
            lab = lr.grades.label(key)
            if lab is None:
                continue
            (assumed if key in self.assumed else human)[lab] += 1
        return human, assumed


def assumption_evidence(session):
    """Test "the unrated ones are my good ones" against the trained model.

    The premise is checkable and it is worth checking, because getting it
    wrong is expensive: on a list where it does not hold, assuming it turns
    a working model into a worse-than-random one.

    The test is simple. Train on the grades that WERE given, then ask where
    the model puts the unrated poses. If they really are the ones you would
    buy, they should score above the ones you rejected AND above the ones
    you only called maybe. Scoring above bad but below maybe is what you see
    when the unrated poses are simply the ones nobody got to.

    Returns None when there is no trained model to ask, since this costs
    nothing on a trained one and a quarter of a minute otherwise.
    """
    import numpy as np
    st = state(session)
    lr = st.learner
    if lr.committee is None:
        return None
    human = [k for k in lr.grades.keys()
             if k in lr.features and k not in st.assumed]
    unrated = [k for k in lr.features if k not in lr.grades]
    if len(human) < 20 or len(unrated) < 20:
        return None

    preds = lr.predict(human + unrated)
    sc = {k: p["score"] for k, p in preds.items()}
    by_rank = {}
    for k in human:
        by_rank.setdefault(lr.grades.rank(k), []).append(sc[k])
    un = np.array([sc[k] for k in unrated], dtype=float)

    out = {"n_unrated": len(un), "n_human": len(human),
           "median_unrated": float(np.median(un)), "versus": {}}
    for rank, vals in sorted(by_rank.items()):
        vals = np.array(vals, dtype=float)
        if len(vals) < 10:
            continue
        out["versus"][lr.grades.options[rank]] = {
            "n": len(vals),
            "median": float(np.median(vals)),
            "auc": _auc_above(un, vals),
        }
    return out


def _auc_above(a, b):
    """P(a random value from `a` outranks one from `b`), ties at half."""
    import numpy as np
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not len(a) or not len(b):
        return float("nan")
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=float)
    ranks[order] = np.arange(1, len(allv) + 1, dtype=float)
    v = allv[order]
    r = ranks[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i]:
            j += 1
        if j > i:
            r[i:j + 1] = r[i:j + 1].mean()
        i = j + 1
    ranks[order] = r
    return float((ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2.0)
                 / (len(a) * len(b)))


from chimerax.core.state import StateManager


class LearnSession(StateManager):
    """Carries the grades, and only the grades, through a session save.

    Registered as a session state manager the first time the learner is
    touched. ChimeraX finds it again through the bundle's get_class.
    """

    version = 1

    def __init__(self, session):
        self.session = session

    def take_snapshot(self, session, flags):
        st = _SESSIONS.get(session)
        if st is not None:
            try:
                st.pull_viewdock_ratings()
            except Exception:
                pass
        lr = st.learner if st is not None else None
        grades = {}
        if lr is not None:
            grades = {str(k): int(v) for k, v in lr.grades._by_key.items()}
        return {
            "version": self.version,
            "grades": grades,
            "assumed": sorted(st.assumed) if st is not None else [],
            "assumed_grade": getattr(st, "assumed_grade", None),
            "score_terms": list(lr.score_terms) if lr is not None else [],
            "feature_version": getattr(lr, "feature_version", None),
            # what was NOT saved, so the panel can say so rather than
            # quietly presenting an untrained model as a fresh one
            "was_trained": bool(lr is not None and lr.committee is not None),
            "trained_on": int(getattr(lr, "trained_on", 0) or 0),
        }

    @staticmethod
    def restore_snapshot(session, data):
        mgr = _manager(session)
        st = state(session)
        lr = st.learner
        from hitpicking.al import FEATURE_VERSION
        if data.get("feature_version") not in (None, FEATURE_VERSION):
            session.logger.warning(
                "hitpick learn: this session's grades were recorded with "
                "feature version %s and the code now produces %s; the grades "
                "are restored but the features are not comparable."
                % (data.get("feature_version"), FEATURE_VERSION))
        for k, v in (data.get("grades") or {}).items():
            try:
                lr.grades.set(k, int(v))
            except Exception:
                continue
        terms = data.get("score_terms")
        if terms is not None:
            from hitpicking.al import scoreterms
            lr.score_terms = scoreterms.normalize(terms)
        st.assumed = set(data.get("assumed") or [])
        st.assumed_grade = data.get("assumed_grade")
        n = len(data.get("grades") or {})
        if n:
            session.logger.info(
                "hitpick learn: restored %d grade(s) from the session.%s "
                "Run <b>hitpick learn collect</b> to featurise the poses "
                "again, then <b>hitpick learn train</b>." % (
                    n,
                    " The trained model is not kept in a session (it is large"
                    " and quick to rebuild)." if data.get("was_trained") else ""),
                is_html=True)
        return mgr

    def reset_state(self, session):
        clear(session)

    def clear(self):
        clear(self.session)


def _manager(session):
    """The session's state manager, registered once."""
    mgr = getattr(session, "_syto_learn_manager", None)
    if mgr is None:
        mgr = LearnSession(session)
        session._syto_learn_manager = mgr
        try:
            session.add_state_manager("syto learn", mgr)
        except Exception:
            pass
    return mgr


def state(session, create=True):
    st = _SESSIONS.get(session)
    if st is None and create:
        st = LearnState(session)
        _SESSIONS[session] = st
        _manager(session)
    return st


def clear(session):
    _SESSIONS.pop(session, None)


# ------------------------------------------------------------- analysing

def _features_for(hp, lig, job):
    """Analyse one pose for learning only - no drawing, no table update.

    The display path (`hitpick analyze`) also redraws pseudobonds, relabels
    and notifies the panel. Doing that for every pose in a bulk collect is
    both wasted and, in a window, far more expensive than the analysis
    itself, so this is a separate and much leaner route.

    Only the first step touches ChimeraX, so only the first step goes back
    to the GUI thread.
    """
    from hitpicking.analysis import PoseResult
    from hitpicking.nci.detect import detect_interactions
    from hitpicking.perceive.features import perceive_all
    from . import adapter

    def extract():
        ms, _atoms = adapter.from_structures(
            [hp.receptor_model, lig], ligand_structures=[lig])
        # read the scalars here too; `lig` must not be touched off-thread
        return (ms, str(lig.name), int(hp.receptor_model.num_atoms),
                adapter.pose_scores(lig))

    ms, name, n_rec, scores = job.on_main(extract)

    job.checkpoint()
    feats = perceive_all(ms)
    res = detect_interactions(
        ms, enabled=hp.options.enabled_nci,
        include_weak_hbonds=hp.options.include_weak_hbonds,
        features=feats)
    job.checkpoint()
    strain = None
    if hp.options.detect_strain:
        from hitpicking.strain import analyze_strain
        strain = analyze_strain(ms)
    return PoseResult(name, res.interactions, res.warnings, res.counts,
                      scores, combined=ms, n_receptor=n_rec, strain=strain)


def _store(st, key, structure, vector, scores=None):
    """Record one featurised pose. Always called on the GUI thread.

    The raw score dictionary is kept beside the vector so the score-term
    selection can be changed afterwards without analysing the set again.
    """
    st.learner.add_features(key, vector, scores)
    st.keys[key] = structure


def collect(session, limit=None, quiet=False, job=None):
    """Analyse every pose ViewDock knows about and featurise it.

    This is the slow step - about 0.14 s a pose - so with a few thousand
    loaded it is minutes of work and belongs on a background thread. Pass a
    `job` to get progress and cancellation; without one it runs inline, as
    it does under test.
    """
    from .state import get_state
    from . import viewdock_link as vl
    from . import background

    if job is None:
        job = background.Job(session, "analysing")

    def _ensure_ready():
        h = get_state(session)
        if not h.ready:
            from .cmd import hitpick_setup
            hitpick_setup(session)
            h = get_state(session)
        return h

    hp = job.on_main(_ensure_ready)
    st = job.on_main(state, session)

    # Rated poses first. Analysing is the slow step and a real session can
    # hold a few thousand poses, so putting the graded ones at the front
    # means the model becomes trainable in the first seconds rather than
    # after the whole set has been ground through.
    scored = job.on_main(vl.iter_rated, session)
    structures = ([s for s, r in scored if r]
                  + [s for s, r in scored if not r])
    if not structures:
        from . import adapter
        structures = job.on_main(
            adapter.find_ligand_structures, session,
            exclude=[hp.receptor_model] if hp.receptor_model else [])
    if limit:
        structures = structures[:limit]
    if not structures:
        return 0

    def _plan_todo():
        plan = []
        for s in structures:
            if s is hp.receptor_model:
                continue
            key = st.key_for(s)
            if key in st.learner.features:
                continue
            plan.append((s, key))
        return plan, tuple(st.learner.score_terms)

    todo, score_terms = job.on_main(_plan_todo)

    done = 0
    total = len(todo)
    for s, key in todo:
        job.checkpoint()
        try:
            result = _features_for(hp, s, job)
        except background.Cancelled:
            raise
        except Exception:
            continue
        # Featurise on this thread - it is numpy over the detached
        # MolSystem - but write into the learner on the GUI thread. The
        # panel reads those same dictionaries whenever it refreshes, and a
        # dict being written from one thread while another walks it raises
        # "changed size during iteration" at random.
        from hitpicking.al.features import pose_features
        vector = pose_features(result, terms=score_terms)
        job.on_main(_store, st, key, s, vector, result.scores)
        done += 1
        if done % 5 == 0 or done == total:
            job.report(done, total, "analysed %d of %d poses" % (done, total))
            if not quiet:
                job.on_main(
                    session.logger.status,
                    "hitpick learn: analysed %d of %d poses" % (done, total))
    return done


# ------------------------------------------------------------- reporting

def describe(session, pull=True):
    """Current state, taking in any ViewDock ratings first.

    Pulling here rather than only at training time is what lets the panel
    show a grade the moment it is given in ViewDock.
    """
    st = state(session)
    if pull:
        try:
            st.pull_viewdock_ratings()
        except Exception:
            pass
    lr = st.learner
    counts = lr.grades.counts()
    human, assumed = st.human_counts()
    ok, why = lr.can_train()
    return {
        "poses": len(lr.features),
        "graded": lr.n_graded,
        "grades": counts,
        "human_grades": human,
        "assumed_grades": assumed,
        "n_assumed": len(st.assumed),
        "assumed_grade": st.assumed_grade,
        "trained_on": lr.trained_on,
        "train_mode": lr.last_train_mode,
        "will_fine_tune": lr._should_fine_tune(),
        "ready": bool(lr.committee is not None),
        "can_train": ok,
        "why_not": why,
        "feature_version": lr.feature_version,
        "waiting": st.waiting,
        "score_terms": list(lr.score_terms),
    }


def apply_predictions(session):
    """Predict every featurised pose and write it into ViewDock's table.

    This is what turns the model from a 25-row suggestion list into
    something a party can work from: sort the table by HP Pred Rank and
    walk down it exactly as you would any other column.
    """
    from . import viewdock_link as vl
    st = state(session)
    if st.learner.committee is None:
        return 0, "the model has not been trained yet"
    try:
        preds = st.learner.predict()
    except Exception as exc:
        return 0, str(exc)
    n = vl.write_predictions(session, preds, st.keys)
    if not n:
        return 0, ("ViewDock is not running, so there is no table to write "
                   "to. The Learn panel still lists the suggestions.")
    return n, ""


def save(session, path):
    import json
    st = state(session)
    try:
        st.pull_viewdock_ratings()
    except Exception:
        pass
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(st.learner.state(), fh)
    return path


def load(session, path):
    import json
    from hitpicking.al import Learner
    from hitpicking.al.features import SCORE_SLICE, score_block
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    st = state(session)
    prev = st.learner
    if data.get("feature_version") is None and not data.get("committee"):
        # Legacy grades-only party.json from the web front end
        loaded = Learner(seed=0, score_terms=prev.score_terms)
    else:
        loaded = Learner.from_state(data)
    # Also honour web-style human_grades and translate web "0|name" keys to
    # ChimeraX "<id_string>|name" keys when matching loaded poses exist.
    human = data.get("human_grades") or {}
    if human and not loaded.grades:
        for k, v in human.items():
            try:
                loaded.grades.set(k, v)
            except ValueError:
                pass
    try:
        from . import viewdock_link as vl
        exact_keys = set()
        by_name = {}
        for s in vl.rated_structures(session):
            cx_key = st.key_for(s)
            exact_keys.add(cx_key)
            nm = cx_key.split("|", 1)[-1]
            by_name.setdefault(nm, []).append(cx_key)
        for pk in prev.features:
            exact_keys.add(pk)
            nm = pk.split("|", 1)[-1]
            if pk not in by_name.get(nm, ()):
                by_name.setdefault(nm, []).append(pk)
        if by_name:
            remapped = {}
            used = set()
            for k, r in list(loaded.grades._by_key.items()):
                if k in exact_keys:
                    remapped[k] = r
                    used.add(k)
                    continue
                _head, sep, nm = str(k).partition("|")
                if sep and nm in by_name:
                    cand = next((ck for ck in by_name[nm] if ck not in used), None)
                    if cand is not None:
                        remapped[cand] = r
                        used.add(cand)
                        continue
                remapped[k] = r
            loaded.grades._by_key = remapped
    except Exception:
        pass
    # Keep prior-key tracking aligned with any remapped keys so Learner knows
    # accurately how many of the loaded model's training poses are present here.
    if loaded._prior_committee is not None:
        loaded._prior_grade_keys = frozenset(loaded.grades.keys())
    # Preserve already-collected feature vectors (rewriting score slots to
    # match the loaded model's score_terms so predictions stay consistent).
    for k, vec in prev.features.items():
        sc = prev.scores.get(k)
        v = vec.copy()
        if prev.score_terms != loaded.score_terms:
            v[SCORE_SLICE] = score_block(sc, loaded.score_terms)
        loaded.add_features(k, v, scores=sc)
    st.learner = loaded
    st.assumed.clear()
    st.assumed_grade = None
    st.last_ranked = []
    st._score_cache = None
    if hasattr(st, "_vd_pulled"):
        st._vd_pulled.clear()
    return st.learner
