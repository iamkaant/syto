#!/usr/bin/env python
"""Fetch the browser runtime the web page needs, into web/vendor/.

That directory is gitignored: it is 17 MB of someone else's build product
and does not belong in the history. This script puts it back, pinned to an
exact version, so a fresh clone can run the page offline.

Pyodide ships a `core` tarball without any packages, which is what we
want: numpy is the only one needed and it comes as a single wheel. The
alternative is the full 337 MB distribution.

Usage:  python tools/fetch_web_deps.py [--force]
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(ROOT, "web", "vendor", "pyodide")
MOLSTAR_DIR = os.path.join(ROOT, "web", "vendor", "molstar")

# Pinned. Bumping this is a deliberate act: the numpy ABI tag below has to
# move with it, and the parity check has to be re-run, because the whole
# point is that the browser runs the same numpy the bundle does.
PYODIDE_VERSION = "314.0.8"
NUMPY_WHEEL = "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl"

# Mol* is the 3D viewer. Pinned for the same reason Pyodide is: the page
# must render the same way next month, and the MVS primitive transforms
# the interaction lines are drawn with are a versioned interface.
MOLSTAR_VERSION = "5.13.1"
MOLSTAR_URL = ("https://registry.npmjs.org/molstar/-/molstar-%s.tgz"
               % MOLSTAR_VERSION)
# Only these two of the 17 MB tarball are needed: the viewer bundle and
# its stylesheet.
MOLSTAR_FILES = {"package/build/viewer/molstar.js": "molstar.js",
                 "package/build/viewer/molstar.css": "molstar.css"}

CORE_URL = ("https://github.com/pyodide/pyodide/releases/download/"
            "%s/pyodide-core-%s.tar.bz2" % (PYODIDE_VERSION, PYODIDE_VERSION))
WHEEL_URL = ("https://cdn.jsdelivr.net/pyodide/v%s/full/%s"
             % (PYODIDE_VERSION, NUMPY_WHEEL))

# Expected SHA-256 digests of the extracted/downloaded pinned assets.
SHA256 = {
    NUMPY_WHEEL: "a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf",
    "molstar.js": "4fc6493c2471db8834dcc391151b344d7017e4eb8a4eb76c152be5f9dbd23874",
    "molstar.css": "22fbf73b75c11ef57687d08437c95dbfe8430ea895264f6da2b9b01e28bacc49",
}

# A generic client name: the fetch must not carry anything about whoever
# is running it.
HEADERS = {"User-Agent": "hitpicking-build"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path, key):
    want = SHA256.get(key)
    if not want:
        return
    got = sha256_file(path)
    if got != want:
        raise RuntimeError(
            "SHA-256 mismatch for %s: expected %s, got %s" % (key, want, got))


def get(url, dest):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=300) as r, \
            open(dest, "wb") as fh:
        shutil.copyfileobj(r, fh)
    return os.path.getsize(dest)


def fetch_molstar(force=False):
    """The viewer bundle and its stylesheet, out of the npm tarball.

    Two files out of 17 MB. Extracted by exact name rather than by
    unpacking the archive, so nothing else in it is ever written to disk.
    """
    ready = all(os.path.exists(os.path.join(MOLSTAR_DIR, f))
                for f in MOLSTAR_FILES.values())
    if ready and not force:
        print("web/vendor/molstar already present")
        return 0
    print("fetching Mol* %s ..." % MOLSTAR_VERSION)
    with tempfile.TemporaryDirectory() as tmp:
        tgz = os.path.join(tmp, "molstar.tgz")
        n = get(MOLSTAR_URL, tgz)
        print("  %.1f MB downloaded" % (n / 1e6))
        staged = {}
        with tarfile.open(tgz, "r:gz") as tf:
            for member, out in MOLSTAR_FILES.items():
                try:
                    src = tf.extractfile(member)
                except KeyError:
                    src = None
                if src is None:
                    print("  %s is not in the tarball - the layout moved"
                          % member)
                    return 1
                dest = os.path.join(tmp, out)
                with src, open(dest, "wb") as fh:
                    shutil.copyfileobj(src, fh)
                verify_sha256(dest, out)
                staged[out] = dest
        if force and os.path.isdir(MOLSTAR_DIR):
            shutil.rmtree(MOLSTAR_DIR)
        os.makedirs(MOLSTAR_DIR, exist_ok=True)
        for out, dest in staged.items():
            shutil.move(dest, os.path.join(MOLSTAR_DIR, out))
    total = sum(os.path.getsize(os.path.join(MOLSTAR_DIR, f))
                for f in MOLSTAR_FILES.values())
    with open(os.path.join(MOLSTAR_DIR, "VERSION"), "w") as fh:
        fh.write(MOLSTAR_VERSION + "\n")
    print("web/vendor/molstar: %.1f MB, Mol* %s"
          % (total / 1e6, MOLSTAR_VERSION))
    return 0


def main(argv):
    force = "--force" in argv
    if fetch_molstar(force):
        return 1
    ready = (os.path.exists(os.path.join(VENDOR, "pyodide.mjs"))
             and os.path.exists(os.path.join(VENDOR, NUMPY_WHEEL)))
    if ready and not force:
        print("web/vendor/pyodide already present (--force to refetch)")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        tarball = os.path.join(tmp, "core.tar.bz2")
        print("fetching pyodide %s ..." % PYODIDE_VERSION)
        n = get(CORE_URL, tarball)
        print("  %.1f MB" % (n / 1e6))
        # extract into the temp dir, then move only the files we want, so a
        # surprising path in the archive cannot land outside web/vendor
        with tarfile.open(tarball, "r:bz2") as tf:
            safe = [m for m in tf.getmembers()
                    if m.isfile() and not m.name.startswith(("/", ".."))
                    and ".." not in m.name.split("/")]
            tf.extractall(tmp, members=safe)
        root = os.path.join(tmp, "pyodide")
        if not os.path.isdir(root):
            print("unexpected archive layout; nothing extracted")
            return 1

        print("fetching %s ..." % NUMPY_WHEEL)
        wheel_tmp = os.path.join(root, NUMPY_WHEEL)
        n = get(WHEEL_URL, wheel_tmp)
        print("  %.1f MB" % (n / 1e6))
        verify_sha256(wheel_tmp, NUMPY_WHEEL)

        if force and os.path.isdir(VENDOR):
            shutil.rmtree(VENDOR)
        os.makedirs(VENDOR, exist_ok=True)
        for name in sorted(os.listdir(root)):
            shutil.move(os.path.join(root, name), os.path.join(VENDOR, name))

    total = sum(os.path.getsize(os.path.join(VENDOR, f))
                for f in os.listdir(VENDOR)
                if os.path.isfile(os.path.join(VENDOR, f)))
    print("web/vendor/pyodide: %.1f MB, pyodide %s + numpy"
          % (total / 1e6, PYODIDE_VERSION))
    print("now run: python tools/build_web_core.py")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
