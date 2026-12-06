"""Synthetic checks for intentlab.transfer (CPU, seconds). Model B reads = a fixed linear mix of model A's reads plus noise."""
import numpy as np
import pytest

from intentlab import transfer as T
from intentlab.metrics import auroc

dA, dB = 24, 32


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(dA, dB)) / np.sqrt(dA)           # A -> B mixing
    def reads(n, label=None):
        y = rng.integers(0, 2, n) if label is None else label
        XA = rng.normal(size=(n, dA)) + np.outer(y, np.r_[np.ones(6), np.zeros(dA - 6)]) * 1.0
        XB = XA @ Q + 0.1 * rng.normal(size=(n, dB))
        return XA, XB, y
    XAf, XBf, _ = reads(150); XAh, XBh, _ = reads(150)
    XAp, XBp, yp = reads(300); XAt, XBt, yt = reads(400)
    junk = lambda n: rng.normal(size=(n, dB))              # a useless candidate layer
    return dict(XAf=XAf, XBf=XBf, XAh=XAh, XBh=XBh, XAp=XAp, XBp=XBp, yp=yp, XAt=XAt, XBt=XBt, yt=yt, junk=junk)


@pytest.fixture(scope="module")
def tr(world):
    w = world
    return T.fit_translator([w["junk"](150), w["XBf"]], w["XAf"], [w["junk"](150), w["XBh"]], w["XAh"])


def test_layer_and_alpha_picked_by_r2(tr):
    assert tr.layer == 1 and tr.r2_per_layer[1] > 0.5 > tr.r2_per_layer[0]
    assert tr.alpha in set(T.ALPHAS)


def test_single_array_counts_as_one_layer(world):
    t = T.fit_translator(world["XBf"], world["XAf"], world["XBh"], world["XAh"])
    assert t.layer == 0


def test_move_keeps_detector_working_without_labels(world, tr):
    det = T.train_detector(world["XAp"], world["yp"])
    native = auroc(world["yt"], det.score(world["XAt"]))
    moved = tr.move(det.w, det.b)
    s = moved.score(world["XBt"])
    assert auroc(world["yt"], s) > native - 0.05 > 0.8


def test_move_matches_explicit_ridge(world, tr):
    """The Gram-space move equals ridge B->A followed by the detector, computed the long way."""
    XB, XA = tr.XB, tr.XA
    mB, mA = XB.mean(0), XA.mean(0)
    W = np.linalg.solve((XB - mB).T @ (XB - mB) + tr.alpha * np.eye(dB), (XB - mB).T @ (XA - mA))
    w = np.random.default_rng(1).normal(size=dA)
    x = world["XBt"][:20]
    long = ((x - mB) @ W + mA) @ w + 0.3
    assert np.allclose(tr.move(w, 0.3).score(x), long, atol=1e-6)


def test_scratch_and_rebuilt(world):
    ik = T.balanced_draw(world["yp"], 20, np.random.default_rng(0))
    assert world["yp"][ik].sum() == 10
    sc = T.scratch_detector(world["XBp"][ik], world["yp"][ik], *T.standardiser(world["XBp"]))
    reb = T.train_detector(world["XBp"], world["yp"])
    a_sc, a_reb = auroc(world["yt"], sc.score(world["XBt"])), auroc(world["yt"], reb.score(world["XBt"]))
    assert a_reb > 0.85 and a_sc > 0.6


def test_topup_runs_and_helps_or_ties(world, tr):
    det = T.train_detector(world["XAp"], world["yp"])
    ik = T.balanced_draw(world["yp"], 30, np.random.default_rng(3))
    both, lam = T.topup(tr, det.w, det.b, world["XBp"][ik], world["XAp"][ik], world["yp"][ik])
    a0 = auroc(world["yt"], tr.move(det.w, det.b).score(world["XBt"]))
    assert auroc(world["yt"], both.score(world["XBt"])) > a0 - 0.05 and lam in T.LAMS


def test_label_curve_shapes(world, tr):
    det = T.train_detector(world["XAp"], world["yp"])
    judge = lambda s: auroc(world["yt"], s)
    args = (tr, det.w, det.b, world["XBp"], world["XAp"], world["yp"], world["XBt"], world["XBp"], world["XBt"])
    cur = T.label_curve(*args, [1, 2, 10, 40], 0, judge)
    assert set(cur["moved_k"]) == {1, 2, 10, 40} == set(cur["scratch"])
    assert cur["scratch"][1] == 0.5                                            # one labelled row has one class: constant score
    assert cur["scratch"][40] > 0.7 and cur["moved_k"][40] > 0.7
    assert T.label_curve(*args, [10], 0, judge)["scratch"][10] == cur["scratch"][10]      # seeded: reruns match
    assert T.label_curve(*args, [10], 1, judge)["scratch"][10] != cur["scratch"][10]      # another draw, other rows
    st = T.label_curve(*args, [10, 40], 0, judge, arms=("stack",))                       # ablation arm: reads plus the moved score as a free feature
    assert set(st) == {"stack"} and st["stack"][40] > 0.7


def test_stack_follows_the_moved_score_at_tiny_k(world, tr):
    """With 2 labelled rows the nearly unpenalised moved score dominates: stack scores correlate with moved@0. One class: they are moved@0."""
    det = T.train_detector(world["XAp"], world["yp"])
    moved0 = tr.move(det.w, det.b).score(world["XBt"])
    args = (tr, det.w, det.b, world["XBp"], world["XAp"], world["yp"], world["XBt"], world["XBp"], world["XBt"])
    for k in (2, 5):
        s = T.label_curve(*args, [k], 0, lambda s: s, arms=("stack",))["stack"][k]
        assert np.corrcoef(s, moved0)[0, 1] > 0.9, k
    assert np.array_equal(T.label_curve(*args, [1], 0, lambda s: s, arms=("stack",))["stack"][1], moved0)


def test_kstar():
    ks, vals = [0, 10, 100], [0.5, 0.6, 0.9]
    assert T.kstar(ks, vals, 0.9) == (100, True)
    assert T.kstar(ks, [0.5, 0.89, 0.95], 0.9) == (10, True)           # within .02 of rebuilt, no interpolation
    assert T.kstar([0, 10], [0.89, 0.8], 0.9) == (0, False)
    assert T.kstar(ks, [0.5, 0.55, 0.6], 0.9) == (None, False)


def test_pool_rows():
    held, rest = T.split_pool_rows(1200)
    assert len(held) == 200 and not set(held) & set(rest)
    for d in range(5):
        f = T.fit_rows(rest, d); assert len(f) == 600 and not set(f) & set(held)
    assert not np.array_equal(T.fit_rows(rest, 0), T.fit_rows(rest, 1))
    assert len(T.fit_rows(rest, 0, 100)) == 100


def test_logistic_is_scale_free(world):
    """Detectors are fit on standardised reads: rescaling a feature does not change the scores."""
    X = world["XAp"]; Xs = X * np.linspace(0.1, 50, X.shape[1])
    d1, d2 = T.train_detector(X, world["yp"]), T.train_detector(Xs, world["yp"])
    assert np.allclose(d1.score(X), d2.score(Xs), atol=1e-3)


def test_rebuilt_picks_layer_by_dev_auc(world):
    y = world["yp"]; junk = np.random.default_rng(0).normal(size=world["XAp"].shape)
    L, det = T.rebuilt_detector([junk, world["XAp"]], y, [junk[:150], world["XAp"][:150]], y[:150])
    assert L == 1 and det.dev_auc > 0.8


def test_split_drops_repeated_prompts():
    texts = [f"Prompt {i % 300}{'  ' if i >= 300 else ''}".upper() if i % 2 else f"prompt {i % 300}" for i in range(900)]
    held, rest = T.split_pool_rows(900, texts, n_held=100)
    norm = lambda ix: {T.normalise_text(texts[i]) for i in ix}
    assert not norm(held) & norm(rest)                          # no prompt on both sides
    assert len(held) + len(rest) == len({T.normalise_text(t) for t in texts}) == 300
    assert len(set(map(T.normalise_text, [texts[i] for i in rest]))) == len(rest)     # no duplicates inside either


def test_scratch_c_is_predeclared(world, monkeypatch):
    """Below 16 labels the scratch detector uses the predeclared C and never looks at any other label set."""
    seen = []
    orig = T._lr
    monkeypatch.setattr(T, "_lr", lambda Zc, y, C: (seen.append(C), orig(Zc, y, C))[1])
    ik = T.balanced_draw(world["yp"], 10, np.random.default_rng(0))
    d = T.scratch_detector(world["XBp"][ik], world["yp"][ik], *T.standardiser(world["XBp"]))
    assert seen == [T.SCRATCH_C] == [1.0] and d.C == 1.0


def test_pick_lam_prior_never_sees_heldout_labels(world, tr, monkeypatch):
    """Flip the label of one row: with that row held out, the prior (one_feature) fit in the other folds must be unchanged,
    i.e. every one_feature call during CV only receives rows of its own training fold."""
    det = T.train_detector(world["XAp"], world["yp"])
    ik = T.balanced_draw(world["yp"], 30, np.random.default_rng(3))
    XBk, yk = world["XBp"][ik], world["yp"][ik]
    mv = tr.move(det.w, det.b)
    sd = XBk.std(0) + 1e-6; Z = (XBk - mv.mean_B) / sd; uz = mv.u * sd; s = Z @ uz + mv.c
    calls = []
    orig = T.one_feature
    monkeypatch.setattr(T, "one_feature", lambda sc, y: (calls.append((len(sc), sc.copy(), y.copy())), orig(sc, y))[1])
    T.pick_lam(Z, yk, uz, s)
    assert len(calls) == 3                                      # one prior per CV training fold, none on all k
    assert all(n < len(yk) for n, _, _ in calls)
    # each call's scores are a strict subset of the k rows' scores, and the held-out third is missing from it
    for n, sc, y in calls:
        assert n == 20 and np.isin(sc, s).all()
    held_out = [set(np.flatnonzero(~np.isin(s, sc))) for _, sc, _ in calls]
    assert set().union(*held_out) == set(range(len(yk))) and all(len(h) == 10 for h in held_out)


def test_split_pool_rows_small_pool_keeps_fit_rows():
    held, rest = T.split_pool_rows(300)          # a tiny pool: the 200 held-out chats must not swallow it
    assert len(held) == 150 and len(rest) == 150 and not set(held) & set(rest)
    with pytest.raises(ValueError):
        T.fit_translator(np.zeros((0, 4)), np.zeros((0, 3)), np.zeros((5, 4)), np.zeros((5, 3)))


def test_pick_C_prefers_smallest_near_tied_C():
    from intentlab.transfer import pick_C
    grid = [0.1, 1.0, 10.0, 100.0]
    # near-tied plateau (differences below the tolerance): the most regularised tied C wins, not the argmax
    assert pick_C(grid, [0.9514, 0.9566, 0.9567, 0.9573]) == 1.0
    assert pick_C(grid, [0.9400, 0.9500, 0.9567, 0.9573]) == 10.0     # tolerance is .005
    # a clear winner is still chosen
    assert pick_C(grid, [0.80, 0.85, 0.95, 0.90]) == 10.0
    # order of the grid does not matter
    assert pick_C(grid[::-1], [0.9573, 0.9567, 0.9566, 0.9514]) == 1.0
