"""Tests for continual L2-SP fine-tuning of loaded Active Learning models."""

from __future__ import annotations

import numpy as np
import pytest

from hitpicking.al import Learner, FP_SD_FLOOR
from hitpicking.al.features import BLOCKS, TOTAL_BITS
from hitpicking.al.model import _stratified_val_split, ordinal_targets


def _make_dataset(rng, n, shift_slice=slice(0, 24), scale=2.2):
    """Synthetic 3-class ordinal dataset with clear signal on `shift_slice`."""
    X = rng.normal(0.0, 0.5, size=(n, TOTAL_BITS))
    y = np.arange(n) % 3
    for i, r in enumerate(y):
        X[i, shift_slice] += (r - 1) * scale
    return X, y


def _auc_binary(scores, labels):
    """Simple ROC-AUC for labels > 0 vs labels == 0."""
    pos = scores[labels > 0]
    neg = scores[labels == 0]
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return wins / (len(pos) * len(neg))


def test_loaded_model_finetunes_and_preserves_prior_accuracy():
    rng = np.random.default_rng(42)
    X_s1, y_s1 = _make_dataset(rng, 120, shift_slice=slice(0, 24), scale=1.8)
    X_eval, y_eval = _make_dataset(rng, 90, shift_slice=slice(0, 24), scale=1.8)

    # Session 1: train on 120 poses and save
    lr1 = Learner(seed=0)
    for i in range(len(X_s1)):
        lr1.add_features("s1_%d" % i, X_s1[i])
        lr1.grade("s1_%d" % i, int(y_s1[i]))
    lr1.train(epochs=60, batch_size=32)
    saved = lr1.state()

    # Session 2: load into a NEW dataset where the 120 Session-1 features are absent,
    # grade only 10 poses (with an extra signal in slice 24..40), and call train().
    lr2 = Learner.from_state(saved)
    for i in range(len(X_eval)):
        lr2.add_features("eval_%d" % i, X_eval[i])
    preds_before = lr2.predict(["eval_%d" % i for i in range(len(X_eval))])
    auc_before = _auc_binary(
        np.array([preds_before["eval_%d" % i]["score"] for i in range(len(X_eval))]),
        y_eval,
    )
    assert auc_before > 0.90

    X_new, y_new = _make_dataset(rng, 10, shift_slice=slice(0, 24), scale=1.8)
    # Add a session-2-specific correction pattern on features 24..40
    for i in range(len(X_new)):
        lr2.add_features("new_%d" % i, X_new[i])
        lr2.grade("new_%d" % i, int(y_new[i]))

    assert lr2._should_fine_tune() is True
    assert lr2.can_train() == (True, "")

    prior_mean = lr2._mean.copy()
    prior_scale = lr2._scale.copy()
    lr2.train(epochs=60)

    assert lr2.last_train_mode == "fine-tuned"
    assert lr2.trained_on == 130
    assert np.allclose(lr2._mean, prior_mean)
    assert np.allclose(lr2._scale, prior_scale)

    preds_after = lr2.predict(["eval_%d" % i for i in range(len(X_eval))])
    auc_ft = _auc_binary(
        np.array([preds_after["eval_%d" % i]["score"] for i in range(len(X_eval))]),
        y_eval,
    )
    # Fine-tuning must preserve the strong prior accuracy on unseen poses
    assert auc_ft > 0.90

    # Compare against the old scratch-retrain bug on only 10 poses:
    lr_scratch = Learner.from_state(saved)
    for i in range(len(X_eval)):
        lr_scratch.add_features("eval_%d" % i, X_eval[i])
    for i in range(len(X_new)):
        lr_scratch.add_features("new_%d" % i, X_new[i])
        lr_scratch.grade("new_%d" % i, int(y_new[i]))
    lr_scratch.train(epochs=60, fine_tune=False)
    assert lr_scratch.last_train_mode == "trained"
    assert lr_scratch.trained_on == 10


def test_repeated_finetune_does_not_double_count_and_single_class_works():
    rng = np.random.default_rng(7)
    X_s1, y_s1 = _make_dataset(rng, 90, shift_slice=slice(0, 24), scale=2.0)
    X_eval, y_eval = _make_dataset(rng, 60, shift_slice=slice(0, 24), scale=2.0)

    lr1 = Learner(seed=0)
    for i in range(len(X_s1)):
        lr1.add_features("s1_%d" % i, X_s1[i])
        lr1.grade("s1_%d" % i, int(y_s1[i]))
    lr1.train(epochs=50, batch_size=32)
    saved = lr1.state()

    # Load into new session, grade 4 false positives ALL as "bad" (single class!)
    lr2 = Learner.from_state(saved)
    for i in range(len(X_eval)):
        lr2.add_features("eval_%d" % i, X_eval[i])

    # Create 4 poses that initially look good on slice 0..24, but carry a
    # bad scaffold signature on slice 40..64, and grade all 4 as "bad".
    fp_keys = []
    for k in range(4):
        v = rng.normal(0.0, 0.3, size=TOTAL_BITS)
        v[0:24] += 1.5
        v[40:64] += 3.0
        key = "fp_%d" % k
        lr2.add_features(key, v)
        lr2.grade(key, "bad")
        fp_keys.append(key)

    before_fp = np.mean([lr2.predict(fp_keys)[k]["score"] for k in fp_keys])
    assert lr2.can_train() == (True, "")
    lr2.train(epochs=50)
    assert lr2.last_train_mode == "fine-tuned"
    assert lr2.trained_on == 94
    after_fp = np.mean([lr2.predict(fp_keys)[k]["score"] for k in fp_keys])
    assert after_fp < before_fp - 0.15

    # Prior distribution must NOT collapse to all-bad despite single-class fine-tuning
    ev_preds = lr2.predict(["eval_%d" % i for i in range(len(X_eval))])
    auc_ev = _auc_binary(
        np.array([ev_preds["eval_%d" % i]["score"] for i in range(len(X_eval))]),
        y_eval,
    )
    assert auc_ev > 0.85

    # Add 2 more grades and train again: trained_on must be 90 + 6 = 96, not 94 + 6
    for k in range(2):
        v = rng.normal(0.0, 0.3, size=TOTAL_BITS)
        v[0:24] += 2.0
        lr2.add_features("more_%d" % k, v)
        lr2.grade("more_%d" % k, "good")
    lr2.train(epochs=50)
    assert lr2.trained_on == 96


def test_full_dataset_resume_trains_from_scratch_and_cancel_is_atomic():
    rng = np.random.default_rng(13)
    X, y = _make_dataset(rng, 45, shift_slice=slice(0, 20), scale=2.0)

    lr1 = Learner(seed=0)
    for i in range(40):
        lr1.add_features("p_%d" % i, X[i])
        lr1.grade("p_%d" % i, int(y[i]))
    lr1.train(epochs=40, batch_size=16)
    saved = lr1.state()

    # All 40 prior poses present in features -> full retrain uses all 45 poses
    lr2 = Learner.from_state(saved)
    for i in range(45):
        lr2.add_features("p_%d" % i, X[i])
    for i in range(40, 45):
        lr2.grade("p_%d" % i, int(y[i]))
    assert lr2._should_fine_tune() is False
    lr2.train(epochs=40, batch_size=16)
    assert lr2.last_train_mode == "trained"
    assert lr2.trained_on == 45

    # Cancellation during fine-tuning must leave the loaded committee untouched
    lr3 = Learner.from_state(saved)
    lr3.add_features("other_0", X[40])
    lr3.grade("other_0", "good")
    prev_committee = lr3.committee
    prev_trained_on = lr3.trained_on
    with pytest.raises(RuntimeError, match="stop"):
        lr3.train(epochs=30, cancel_check=lambda: (_ for _ in ()).throw(RuntimeError("stop")))
    assert lr3.committee is prev_committee
    assert lr3.trained_on == prev_trained_on


def test_scaler_floors_sparse_fingerprint_bits_and_keeps_block_balance():
    rng = np.random.default_rng(123)
    n = 200
    X = np.zeros((n, TOTAL_BITS), dtype=np.float64)
    blocks = {name: (lo, hi) for name, lo, hi in BLOCKS}
    i_lo, _ = blocks["interactions"]
    l_lo, _ = blocks["ligand"]
    d_lo, _ = blocks["descriptors"]

    # Common binary bits (p ~= 0.5) plus a 1-in-200 singleton bit in each FP block
    X[:, i_lo:i_lo + 20] = (rng.random((n, 20)) < 0.5).astype(float)
    X[0, i_lo + 20] = 1.0  # singleton interaction bit (raw sd ~= 0.0705)
    X[:, l_lo:l_lo + 40] = (rng.random((n, 40)) < 0.5).astype(float)
    X[0, l_lo + 40] = 1.0  # singleton ligand bit (raw sd ~= 0.0705)

    # Continuous descriptors with very different scales (must NOT be floored)
    X[:, d_lo] = rng.normal(0.0, 0.05, size=n)
    X[:, d_lo + 1] = rng.normal(0.0, 5.0, size=n)

    lr = Learner()
    mean, scale = lr._compute_scaler(X)
    lr._mean, lr._scale = mean, scale
    Z = lr._apply_scaler(X)

    # 1. Exact equal block variance (1/3 each) is preserved after flooring
    bv = lr.block_variance(X)
    assert abs(bv["interactions"] - 1.0 / 3.0) < 1e-6
    assert abs(bv["ligand"] - 1.0 / 3.0) < 1e-6
    assert abs(bv["descriptors"] - 1.0 / 3.0) < 1e-6

    # 2. Singleton FP bit variance is damped by (raw_sd / FP_SD_FLOOR)^2 instead
    #    of matching a 50%-prevalent bit (and spiking to +14.1 sigma)
    common_var = float(Z[:, i_lo].var())
    singleton_var = float(Z[:, i_lo + 20].var())
    expected_ratio = (X[:, i_lo + 20].std() / FP_SD_FLOOR) ** 2
    assert abs(singleton_var / common_var - expected_ratio) < 1e-6
    assert singleton_var < 0.1 * common_var

    # 3. Descriptor block is NOT floored: 0.05-sd and 5.0-sd descriptors have
    #    identical post-scaling variance
    assert abs(float(Z[:, d_lo].var()) - float(Z[:, d_lo + 1].var())) < 1e-6


def test_stratified_val_split_preserves_minority_classes():
    # Heavy late-party imbalance: 85% bad, 10% maybe, 5% good
    ranks = np.array([0] * 85 + [1] * 10 + [2] * 5, dtype=int)
    Y = ordinal_targets(ranks, 3)
    for seed in range(20):
        vi, pool = _stratified_val_split(Y, 0.1, np.random.default_rng(seed))
        assert len(vi) + len(pool) == len(ranks)
        assert len(set(vi).intersection(set(pool))) == 0
        # Every class with >=2 poses appears in BOTH val and pool
        assert set(ranks[vi]) == {0, 1, 2}
        assert set(ranks[pool]) == {0, 1, 2}

    # Sole example of a class must stay in the training pool, not validation
    ranks_singleton = np.array([0] * 40 + [1] * 9 + [2], dtype=int)
    Y_s = ordinal_targets(ranks_singleton, 3)
    vi, pool = _stratified_val_split(Y_s, 0.1, np.random.default_rng(0))
    assert 49 in pool and 49 not in vi

    # Single-class fine-tune batch still splits cleanly with >= min_val rows
    Y_one = ordinal_targets(np.zeros(20, dtype=int), 3)
    vi, pool = _stratified_val_split(Y_one, 0.15, np.random.default_rng(0), min_val=2)
    assert len(vi) >= 2 and len(vi) + len(pool) == 20
