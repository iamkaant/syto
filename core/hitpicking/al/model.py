"""A small MLP committee, in numpy.

A faithful port of the AutoParty model (Keiser lab; the user's fork lives at
../AutoParty), with PyTorch removed. The original is

    Linear(in, n) -> ReLU -> Dropout   x hidden_layers
    Linear(n, n_options) -> Sigmoid (ordinal) or Softmax (classes)
    BCE loss, Adam(lr, weight_decay), a committee of `committee_size`
    trained on bootstrap or disjoint splits, predict() returning
    (mean, variance across the committee)

Why numpy rather than torch
---------------------------
At the scale of a hit-picking party - hundreds to a few thousand poses, a
couple of thousand features - a hand-written forward and backward pass
trains a committee in seconds. Dropping torch is what lets this run inside
ChimeraX's Python and, later, inside Pyodide in a browser, which is the
whole premise of the shared core.

Bugs in the original that are not reproduced here
-------------------------------------------------
* `np.mean(epoch_losses, val_losses)` in the validation branch, where the
  second argument is silently taken as `axis`;
* `uncertainty_method` offering 'dropout' and 'distance', neither of which
  is implemented - only 'ensemble' is, so only that is offered here.
"""

from __future__ import annotations

import numpy as np

__all__ = ["MLP", "Committee", "ordinal_targets", "decode_ordinal"]


# --------------------------------------------------------------- labels

def ordinal_targets(ranks, n_options):
    """Thermometer encoding: rank k becomes k+1 ones then zeros.

    Grades are ordered, not categorical - "maybe" sits between "bad" and
    "good" - and a thermometer target is what lets the model learn that,
    rather than treating the three as unrelated classes.
    """
    ranks = np.asarray(ranks, dtype=int)
    out = np.zeros((len(ranks), n_options), dtype=np.float64)
    for i, r in enumerate(ranks):
        out[i, :max(0, min(int(r) + 1, n_options))] = 1.0
    return out


def decode_ordinal(probs, threshold=0.5):
    """Thermometer outputs back to a rank.

    Counts units above the threshold. A non-monotone row (0.9, 0.3, 0.8) is
    resolved at the FIRST crossing rather than by counting, because counting
    would quietly reward an inconsistent prediction.
    """
    probs = np.asarray(probs, dtype=np.float64)
    out = np.zeros(len(probs), dtype=int)
    for i, row in enumerate(probs):
        rank = 0
        for v in row:
            if v >= threshold:
                rank += 1
            else:
                break
        out[i] = max(0, rank - 1)
    return out


# ----------------------------------------------------------------- MLP

class MLP:
    """Dense network with ReLU hidden layers and a sigmoid output."""

    def __init__(self, n_in, n_out, n_neurons=256, hidden_layers=2,
                 dropout=0.2, lr=1e-3, weight_decay=1e-2, seed=0):
        self.rng = np.random.default_rng(seed)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

        sizes = [n_in] + [n_neurons] * hidden_layers + [n_out]
        self.W, self.b = [], []
        for a, c in zip(sizes[:-1], sizes[1:]):
            # He initialisation, appropriate for ReLU
            self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / a), size=(a, c)))
            self.b.append(np.zeros(c))
        self._reset_adam()
        self.n_in, self.n_out = n_in, n_out

    def _reset_adam(self):
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    # ---------------------------------------------------------- forward

    def forward(self, X, train=False):
        """Returns (output, cache) where cache is needed by backward()."""
        a = np.asarray(X, dtype=np.float64)
        acts, masks, pre = [a], [], []
        n_layers = len(self.W)
        for k in range(n_layers):
            z = a @ self.W[k] + self.b[k]
            pre.append(z)
            if k < n_layers - 1:
                a = np.maximum(z, 0.0)
                if train and self.dropout > 0:
                    # inverted dropout: scale at train time so inference is
                    # a plain forward pass
                    keep = 1.0 - self.dropout
                    m = (self.rng.random(a.shape) < keep) / keep
                    a = a * m
                    masks.append(m)
                else:
                    masks.append(None)
            else:
                a = _sigmoid(z)
            acts.append(a)
        return a, {"acts": acts, "masks": masks, "pre": pre}

    def predict(self, X):
        return self.forward(X, train=False)[0]

    # --------------------------------------------------------- backward

    def backward(self, cache, Y):
        """Gradients of the mean BCE loss with respect to W and b."""
        acts, masks = cache["acts"], cache["masks"]
        Y = np.asarray(Y, dtype=np.float64)
        n = len(Y)
        n_layers = len(self.W)

        # d(mean BCE)/d(pre-activation) for a sigmoid output is (p - y),
        # divided by the number of ELEMENTS, because loss() averages over
        # every output unit as PyTorch's BCELoss does by default. Dividing
        # by the batch size alone makes the gradient n_out times too large,
        # which a numerical check catches immediately and training does not.
        delta = (acts[-1] - Y) / (n * self.n_out)
        gW = [None] * n_layers
        gb = [None] * n_layers
        for k in range(n_layers - 1, -1, -1):
            gW[k] = acts[k].T @ delta
            gb[k] = delta.sum(axis=0)
            if k > 0:
                delta = delta @ self.W[k].T
                if masks[k - 1] is not None:
                    delta = delta * masks[k - 1]
                delta = delta * (cache["pre"][k - 1] > 0)
        return gW, gb

    def step(self, gW, gb, beta1=0.9, beta2=0.999, eps=1e-8,
             anchor=None, anchor_decay=0.0):
        """One Adam update, with decoupled weight decay (AdamW).

        When ``anchor=(W0, b0)`` is supplied (fine-tuning a pre-trained model),
        weight decay pulls weights toward ``(W0, b0)`` instead of zero
        (L2-SP regularisation), preserving prior knowledge in directions the
        new grades do not constrain.
        """
        self.t += 1
        for k in range(len(self.W)):
            self.mW[k] = beta1 * self.mW[k] + (1 - beta1) * gW[k]
            self.vW[k] = beta2 * self.vW[k] + (1 - beta2) * (gW[k] ** 2)
            mhat = self.mW[k] / (1 - beta1 ** self.t)
            vhat = self.vW[k] / (1 - beta2 ** self.t)
            if anchor is not None:
                reg_w = anchor_decay * (self.W[k] - anchor[0][k])
            else:
                reg_w = self.weight_decay * self.W[k]
            self.W[k] -= self.lr * (mhat / (np.sqrt(vhat) + eps) + reg_w)

            self.mb[k] = beta1 * self.mb[k] + (1 - beta1) * gb[k]
            self.vb[k] = beta2 * self.vb[k] + (1 - beta2) * (gb[k] ** 2)
            mhat = self.mb[k] / (1 - beta1 ** self.t)
            vhat = self.vb[k] / (1 - beta2 ** self.t)
            reg_b = (anchor_decay * (self.b[k] - anchor[1][k])
                     if anchor is not None else 0.0)
            self.b[k] -= self.lr * (mhat / (np.sqrt(vhat) + eps) + reg_b)

    # ---------------------------------------------------------- fitting

    def loss(self, P, Y):
        P = np.clip(np.asarray(P, dtype=np.float64), 1e-9, 1 - 1e-9)
        Y = np.asarray(Y, dtype=np.float64)
        return float(-np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P)))

    def train_epoch(self, X, Y, batch_size=32, anchor=None, anchor_decay=0.0):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        order = self.rng.permutation(len(X))
        total, seen = 0.0, 0
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            if len(idx) == 0:
                continue
            P, cache = self.forward(X[idx], train=True)
            gW, gb = self.backward(cache, Y[idx])
            self.step(gW, gb, anchor=anchor, anchor_decay=anchor_decay)
            total += self.loss(P, Y[idx]) * len(idx)
            seen += len(idx)
        return total / max(seen, 1)

    # --------------------------------------------------------- persistence

    def state(self):
        return {"W": [w.tolist() for w in self.W],
                "b": [b.tolist() for b in self.b],
                "n_in": self.n_in, "n_out": self.n_out,
                "dropout": self.dropout, "lr": self.lr,
                "weight_decay": self.weight_decay}

    @classmethod
    def from_state(cls, st):
        m = cls(st["n_in"], st["n_out"], n_neurons=1, hidden_layers=0,
                dropout=st.get("dropout", 0.0), lr=st.get("lr", 1e-3),
                weight_decay=st.get("weight_decay", 0.0))
        m.W = [np.asarray(w, dtype=np.float64) for w in st["W"]]
        m.b = [np.asarray(b, dtype=np.float64) for b in st["b"]]
        m._reset_adam()
        return m


def _sigmoid(z):
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _stratified_val_split(Y, val_fraction, rng, min_val=1):
    """Hold out a class-stratified validation split from ordinal targets `Y`.

    For thermometer-encoded targets, ``round(Y.sum(axis=1))`` uniquely recovers
    each grade rank. Stratifying ensures minority classes (e.g. a small number
    of ``good`` poses inside a mostly ``bad`` late-party set) are represented
    in every committee member's early-stopping validation set instead of being
    dropped by chance.
    """
    Y = np.asarray(Y, dtype=np.float64)
    n = len(Y)
    cut = min(n - 1, max(int(min_val), int(round(n * float(val_fraction)))))
    strata = np.rint(Y.sum(axis=1)).astype(int) if Y.ndim > 1 else np.rint(Y).astype(int)
    uniq = sorted(set(int(s) for s in strata))
    if len(uniq) <= 1 or len(uniq) > max(1, n // 3):
        perm = rng.permutation(n)
        return perm[:cut], perm[cut:]

    val_parts, pool_parts = [], []
    for s in uniq:
        idx = rng.permutation(np.flatnonzero(strata == s))
        if len(idx) >= 2:
            k = min(len(idx) - 1, max(1, int(round(len(idx) * float(val_fraction)))))
            val_parts.append(idx[:k])
            pool_parts.append(idx[k:])
        else:
            # Never steal the sole example of a class out of training.
            pool_parts.append(idx)

    if not val_parts:
        perm = rng.permutation(n)
        return perm[:cut], perm[cut:]

    # Top up validation if rounding left fewer than min_val examples.
    val_len = sum(len(p) for p in val_parts)
    while val_len < min_val:
        candidates = [(len(p), i) for i, p in enumerate(pool_parts) if len(p) >= 2]
        if not candidates:
            break
        _, best_i = max(candidates)
        val_parts.append(pool_parts[best_i][:1])
        pool_parts[best_i] = pool_parts[best_i][1:]
        val_len += 1

    return np.concatenate(val_parts), np.concatenate(pool_parts)


# ------------------------------------------------------------ committee

class Committee:
    """Several MLPs on different samples; their spread is the uncertainty."""

    def __init__(self, n_in, n_out, size=3, data_split="bootstrap", seed=0,
                 **mlp_kw):
        self.size = int(size)
        self.data_split = data_split
        self.rng = np.random.default_rng(seed)
        self.members = [MLP(n_in, n_out, seed=seed + 1000 * k, **mlp_kw)
                        for k in range(self.size)]
        self.history = []

    def _splits(self, n):
        if self.data_split == "disjoint":
            order = self.rng.permutation(n)
            return [order[k::self.size] for k in range(self.size)]
        return [self.rng.integers(0, n, size=n) for _ in range(self.size)]

    def fit(self, X, Y, epochs=100, batch_size=32, val_fraction=0.1,
            patience=20, verbose=False, cancel_check=None):
        """Train every member, keeping each one's best validation weights."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        n = len(X)
        if n < 4:
            raise ValueError("need at least 4 graded poses to train")

        use_val = n >= 20 and val_fraction > 0
        self.history = []
        disjoint_splits = self._splits(n) if self.data_split == "disjoint" else None
        for k, m in enumerate(self.members):
            if cancel_check is not None:
                cancel_check()
            if self.data_split == "disjoint":
                idx = disjoint_splits[k]
                xi, yi = X[idx], Y[idx]
                if use_val and len(xi) >= 4:
                    vi, ti = _stratified_val_split(yi, val_fraction, self.rng)
                    xv, yv, xt, yt = xi[vi], yi[vi], xi[ti], yi[ti]
                else:
                    xt, yt, xv, yv = xi, yi, None, None
            elif use_val:
                # Hold out stratified validation indices BEFORE bootstrap
                # resampling so duplicates from the bootstrap never leak into
                # validation and minority grades stay represented.
                vi, pool = _stratified_val_split(Y, val_fraction, self.rng)
                boot = pool[self.rng.integers(0, len(pool), size=len(pool))]
                xt, yt, xv, yv = X[boot], Y[boot], X[vi], Y[vi]
            else:
                idx = self.rng.integers(0, n, size=n)
                xt, yt, xv, yv = X[idx], Y[idx], None, None

            best, best_state, waited = np.inf, None, 0
            curve = []
            for ep in range(epochs):
                if cancel_check is not None:
                    cancel_check()
                tr = m.train_epoch(xt, yt, batch_size)
                if xv is None:
                    curve.append((tr, None))
                    continue
                vl = m.loss(m.predict(xv), yv)
                curve.append((tr, vl))
                if vl < best - 1e-6:
                    best, best_state, waited = vl, m.state(), 0
                else:
                    waited += 1
                    if waited >= patience:
                        break
            if best_state is not None:
                restored = MLP.from_state(best_state)
                m.W, m.b = restored.W, restored.b
            self.history.append(curve)
        return self

    def fine_tune(self, X, Y, epochs=30, batch_size=32, lr_scale=0.2,
                  anchor_decay=0.1, val_fraction=0.15, patience=10,
                  cancel_check=None):
        """Continue training an already-trained committee on new grades.

        Uses a lower learning rate and L2-SP anchoring toward each member's
        pre-trained weights so the model adapts to new compounds without
        catastrophic forgetting of the saved prior.
        """
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        n = len(X)
        if n < 1:
            raise ValueError("need at least 1 graded pose to fine-tune")

        # Scale epochs down for tiny batches so a handful of new grades nudge
        # the pre-trained model gently instead of overfitting it.
        ft_epochs = max(1, min(int(epochs), max(8, n * 2)))
        use_val = n >= 16 and val_fraction > 0
        self.history = []

        for k, m in enumerate(self.members):
            if cancel_check is not None:
                cancel_check()
            anchor = ([w.copy() for w in m.W], [b.copy() for b in m.b])
            orig_lr = m.lr
            m.lr = orig_lr * float(lr_scale)
            m._reset_adam()
            try:
                if use_val:
                    vi, pool = _stratified_val_split(
                        Y, val_fraction, self.rng, min_val=2)
                    boot = pool[self.rng.integers(0, len(pool), size=len(pool))]
                    xt, yt, xv, yv = X[boot], Y[boot], X[vi], Y[vi]
                elif n >= 12:
                    idx = self.rng.integers(0, n, size=n)
                    xt, yt, xv, yv = X[idx], Y[idx], None, None
                else:
                    # Keep every example when n is very small so a bootstrap
                    # draw never drops the only positive/negative examples.
                    xt, yt, xv, yv = X, Y, None, None

                # Start early-stopping from the pre-trained baseline so
                # fine-tuning never regresses validation loss below the prior.
                if xv is not None:
                    best = m.loss(m.predict(xv), yv)
                    best_state = m.state()
                else:
                    best, best_state = np.inf, None
                waited = 0
                curve = []
                for ep in range(ft_epochs):
                    if cancel_check is not None:
                        cancel_check()
                    tr = m.train_epoch(xt, yt, batch_size,
                                       anchor=anchor,
                                       anchor_decay=anchor_decay)
                    if xv is None:
                        curve.append((tr, None))
                        continue
                    vl = m.loss(m.predict(xv), yv)
                    curve.append((tr, vl))
                    if vl < best - 1e-6:
                        best, best_state, waited = vl, m.state(), 0
                    else:
                        waited += 1
                        if waited >= patience:
                            break
                if best_state is not None:
                    restored = MLP.from_state(best_state)
                    m.W, m.b = restored.W, restored.b
                self.history.append(curve)
            finally:
                m.lr = orig_lr
        return self

    def predict(self, X):
        """(mean probabilities, variance across the committee)."""
        preds = np.stack([m.predict(X) for m in self.members])
        return preds.mean(axis=0), preds.var(axis=0)

    def state(self):
        return {"size": self.size, "data_split": self.data_split,
                "members": [m.state() for m in self.members]}

    @classmethod
    def from_state(cls, st):
        first = st["members"][0]
        c = cls(first["n_in"], first["n_out"], size=len(st["members"]),
                data_split=st.get("data_split", "bootstrap"))
        c.members = [MLP.from_state(s) for s in st["members"]]
        return c
