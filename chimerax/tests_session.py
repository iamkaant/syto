"""Grades survive a saved ChimeraX session; the model deliberately does not.

Before this, reopening a .cxs lost every grade: both tools set
SESSION_SAVE = False and nothing registered a state manager, so the
learner came back empty while ViewDock's own ratings came back fine.

What is pinned here is the bargain: the grades (small) ride in the
session, the trained committee and the pose features (large, and quick
to rebuild) do not, and the session file does not grow meaningfully
because of us.

Run:  ChimeraX --nogui --silent --exit --script chimerax/tests_session.py
"""
import os
import sys

from chimerax.core.commands import run

failures = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "tools"))
from samples import AUTOPARTY            # noqa: E402

A = AUTOPARTY + "/autoparty/inputs/"
if not os.path.exists(A + "rec.crg.pdb"):
    print("sample data unavailable; skipping")
    print("SESSION TESTS OK")
    sys.exit(0)

import tempfile                          # noqa: E402

TMP = tempfile.mkdtemp(prefix="syto-session-")
CXS = os.path.join(TMP, "party.cxs")
BARE = os.path.join(TMP, "bare.cxs")

run(session, "open %srec.crg.pdb" % A)
run(session, "open %smore_opcore_enum_asp_h2o_hbond.mol2 format mol2 showTool false" % A)
run(session, "hitpick setup")

ligs = [m for m in session.models if getattr(m, "viewdock_data", None)][:10]
run(session, "hitpick analyze #%s" % ligs[0].id_string)

# A session with nothing of ours in it, to measure what we add.
run(session, "save %s" % BARE)
bare_size = os.path.getsize(BARE)

run(session, "hitpick learn collect limit 10 wait true")
for i, m in enumerate(ligs):
    run(session, "hitpick analyze #%s" % m.id_string, log=False)
    run(session, "hitpick learn grade %s" % ("good" if i % 2 else "bad"),
        log=False)
run(session, "hitpick learn train epochs 15 wait true")

from chimerax.syto import learn           # noqa: E402

ls = learn.state(session)
before = dict(ls.learner.grades.counts())
keys_before = sorted(ls.learner.grades.keys())
check(sum(before.values()) == 10, "10 poses graded before saving: %s" % before)
check(ls.learner.committee is not None, "and a model was trained")

print("[1] the grades ride in the session")
run(session, "save %s" % CXS)
size = os.path.getsize(CXS)
run(session, "close session")
run(session, "open %s" % CXS)

ls = learn.state(session)
after = dict(ls.learner.grades.counts())
check(after == before, "every grade came back: %s" % after)
check(sorted(ls.learner.grades.keys()) == keys_before,
      "and they are attached to the same poses")

print("[2] the heavy parts are left out, on purpose")
check(ls.learner.committee is None,
      "the trained committee is NOT restored (it is rebuilt by training)")
check(len(ls.learner.features) == 0,
      "nor the pose features (rebuilt by 'hitpick learn collect')")
grew = size - bare_size
check(grew < 400_000,
      "the session is within 400 kB of one holding none of our state "
      "(difference %+.0f kB, not the ~39 MB a saved model would add)"
      % (grew / 1000.0))

print("[3] ViewDock's own ratings still come back too")
vd = [m for m in session.models if getattr(m, "viewdock_data", None)]
rated = [m for m in vd if (m.viewdock_data or {}).get("rating")]
check(len(rated) >= 10, "%d pose(s) carry a rating" % len(rated))

print("[4] and the restored grades can be trained on again")
run(session, "hitpick learn collect limit 10 wait true")
run(session, "hitpick learn train epochs 15 wait true")
ls = learn.state(session)
check(ls.learner.committee is not None, "trained again from the saved grades")

for p in (CXS, BARE):
    try:
        os.remove(p)
    except OSError:
        pass
os.rmdir(TMP)

if failures:
    print("FAILURES (%d):" % len(failures))
    for f in failures:
        print("   -", f)
    raise SystemExit(1)
print("SESSION TESTS OK")
