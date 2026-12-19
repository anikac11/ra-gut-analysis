"""Tests for src/logreg.py, src/prep.py and src/helpers.py.

Run from the repository's top folder:

    python tests/run_tests.py            # all tests
    python tests/run_tests.py logreg     # src/logreg.py only
    python tests/run_tests.py prep       # src/prep.py only
    python tests/run_tests.py helpers    # src/helpers.py only

From a notebook in notebooks/:   %run ../tests/run_tests.py

Each test prints PASS, FAIL (with details) or NOT DONE.
"""
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

results = {"PASS": 0, "FAIL": 0, "NOT DONE": 0}


def run(name, test, hint):
    try:
        test()
        status = "PASS"
    except NotImplementedError:
        status = "NOT DONE"
    except Exception as e:  # noqa: BLE001 - we want to report any failure
        status = "FAIL"
        detail = "".join(traceback.format_exception_only(type(e), e)).strip()
    results[status] += 1
    mark = {"PASS": "PASS    ", "FAIL": "FAIL    ", "NOT DONE": "NOT DONE"}[status]
    print(f"  {mark} {name}")
    if status == "FAIL":
        print(f"           what happened: {detail}")
        print(f"           {hint}")


def close(got, expected, tol=1e-6):
    got = np.asarray(got, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if got.shape != expected.shape:
        raise AssertionError(f"shape is {got.shape}, expected {expected.shape}")
    if not np.allclose(got, expected, atol=tol, rtol=1e-5):
        raise AssertionError(f"got {np.round(got, 6).tolist()}, expected {np.round(expected, 6).tolist()}")


# A small example with a known answer
X6 = np.array([[0.5, 1.5], [1, 1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])
y6 = np.array([0, 0, 0, 1, 1, 1.0])
w6 = np.array([1.0, 1.0])
b6 = -3.0


def test_logreg():
    from src import logreg as L
    print("\nsrc/logreg.py")

    run("sigmoid gives 0.269, 0.5, 0.881 for -1, 0, 2",
        lambda: close(L.sigmoid(np.array([-1.0, 0.0, 2.0])), [0.2689414213699951, 0.5, 0.8807970779778823]),
        "Expected 1 / (1 + e^(-z)) for each value.")

    run("compute_cost gives 0.3669 on the small example",
        lambda: close(L.compute_cost(X6, y6, w6, b6), 0.36686678640551745),
        "Expected the average logistic loss over all rows.")

    run("compute_cost_reg adds lambda_/(2m) * sum(w^2)",
        lambda: close(L.compute_cost_reg(X6, y6, w6, b6, 0.7), 0.4835334530721841),
        "Expected the cost plus lambda_ / (2m) times the sum of the squared weights.")

    def grad():
        out = L.compute_gradient_reg(X6, y6, w6, b6, 0.7)
        if not (isinstance(out, tuple) and len(out) == 2):
            raise AssertionError("it should return two things: dj_db, dj_dw")
        db, dw = out
        if np.ndim(db) != 0:
            raise AssertionError("the first thing returned should be dj_db, a single number (b comes first)")
        close(db, -0.036199749142716765)
        close(dw, [-0.09020354230376441, -0.027280097504073522])
    run("compute_gradient_reg returns dj_db, dj_dw with the right values", grad,
        "Expected dj_db (one number) first, then dj_dw (one value per feature).")

    def speed():
        rng = np.random.default_rng(0)
        X = rng.normal(size=(2238, 204))
        y = (rng.random(2238) > 0.5).astype(float)
        w = rng.normal(size=204) * 0.01
        L.compute_gradient_reg(X, y, w, 0.0, 1.0)  # warm up
        t = time.perf_counter()
        for _ in range(5):
            L.compute_gradient_reg(X, y, w, 0.0, 1.0)
        per_call = (time.perf_counter() - t) / 5
        if per_call > 0.02:
            raise AssertionError(f"one gradient took {per_call:.3f} seconds; a vectorized one takes about 0.002")
    run("compute_gradient_reg is fast enough (vectorized)", speed,
        "Expected a vectorized version, with no Python loops over rows or features.")

    def gd():
        w, b, J, _ = L.gradient_descent(X6, y6, np.zeros(2), 0.0, L.compute_cost_reg, L.compute_gradient_reg,
                                        0.1, 1000, 0.7, verbose=False)
        if len(J) != 1000:
            raise AssertionError(f"J_history has {len(J)} entries, expected 1000")
        if not J[-1] < J[0]:
            raise AssertionError("the cost did not go down")
        close(w, [1.0945546648478877, 0.9111331209191065], tol=1e-5)
        close(b, -2.8344073715492293, tol=1e-5)
    run("gradient_descent lowers the cost and reaches the expected w and b", gd,
        "This depends on compute_cost_reg and compute_gradient_reg. Check those first.")

    run("predict_proba gives the probability for each row",
        lambda: close(L.predict_proba(X6, w6, b6), [0.268941, 0.268941, 0.268941, 0.622459, 0.731059, 0.622459], tol=1e-5),
        "Expected one probability between 0 and 1 for each row.")

    def pred():
        p = np.asarray(L.predict(X6, w6, b6))
        close(p, [0, 0, 0, 1, 1, 1])
        if not np.issubdtype(p.dtype, np.integer):
            raise AssertionError(f"predictions should be whole numbers 0/1, got type {p.dtype}")
    run("predict gives 0/1 with a cutoff of 0.5", pred,
        "Expected whole-number 0/1 predictions, using a cutoff of 0.5.")


def test_prep():
    from src import prep as P
    print("\nsrc/prep.py")

    run("log_transform is log10(x + 0.01)",
        lambda: close(P.log_transform(np.array([[0.0, 1.0], [0.01, 30.0]])),
                      [[-2.0, 0.004321373782642578], [-1.6989700043360187, 1.4772659954248526]]),
        "Expected log10(x + 0.01), so that 0 becomes -2.")

    def zfit():
        T = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
        mu, sigma = P.zscore_fit(T)
        close(mu, [3.0, 5.0])
        close(sigma, [1.632993161855452, 1.0])
    run("zscore_fit gives each column's mean and std, and turns a std of 0 into 1", zfit,
        "Expected each column's mean and standard deviation, with a standard deviation of 0 replaced by 1.")

    run("zscore_apply is (X - mu) / sigma",
        lambda: close(P.zscore_apply(np.array([[3.0, 7.0]]), np.array([3.0, 5.0]), np.array([1.632993161855452, 1.0])),
                      [[0.0, 2.0]]),
        "Expected (X - mu) / sigma.")


def test_helpers():
    import pandas as pd
    from src import helpers as H
    print("\nsrc/helpers.py")

    rng = np.random.default_rng(7)
    d = pd.DataFrame(rng.random((60, 3)) * 10, columns=["a", "b", "c"])
    d["y"] = (d["a"] + rng.normal(0, 2, 60) > 5).astype(int)
    tr, te = d.iloc[:45], d.iloc[45:]

    def prep_log():
        Xtr, Xte = H.prepare(tr, te, ["a", "b", "c"], log=True)
        if Xtr.shape != (45, 3) or Xte.shape != (15, 3):
            raise AssertionError(f"shapes are {Xtr.shape} and {Xte.shape}, expected (45, 3) and (15, 3)")
        close(Xtr.mean(axis=0), [0, 0, 0], tol=1e-6)
        close(Xtr.std(axis=0), [1, 1, 1], tol=1e-6)
        close(Xte[0], [0.4241681529177376, 0.8922229035860403, 0.23474919798368601], tol=1e-6)
    run("prepare (log=True) scales with the training set only", prep_log,
        "Expected training columns with mean 0 and standard deviation 1, and test data scaled with the training set's mean and standard deviation.")

    def prep_nolog():
        _, Xte = H.prepare(tr, te, ["a", "b"], log=False)
        close(Xte[0], [0.1391248426696869, 1.5325267493473056], tol=1e-6)
    run("prepare (log=False) skips the log step", prep_nolog,
        "Expected no log step when log=False, and scaling from the training set only.")

    def fit_():
        Xtr, _ = H.prepare(tr, te, ["a", "b", "c"], log=True)
        w, b, J = H.fit(Xtr, tr["y"].to_numpy(), 1.0, num_iters=500)
        if len(J) != 500:
            raise AssertionError(f"J_history has {len(J)} entries, expected 500 (did you pass num_iters on?)")
        close(w, [2.3780478085453094, 0.08092188592760437, -0.010773345696801565], tol=1e-5)
        close(b, -0.8850280986100479, tol=1e-5)
    run("fit returns w, b, J_history from gradient descent", fit_,
        "Expected w, b and a cost history with num_iters values, starting from all-zero weights. If a prepare test failed above, fix that first.")

    def eval_():
        out = H.evaluate(d, ["a", "b", "c"], 1.0)
        if len(out) != 3:
            raise AssertionError("evaluate should return 3 numbers: average, lowest, highest")
        close(out, [0.9371428571428572, 0.8857142857142857, 1.0], tol=1e-6)
    run("evaluate averages the test AUC over 5 splits", eval_,
        "Expected the mean, lowest and highest test AUC over stratified 80/20 splits, one per seed. If an earlier test failed, fix that first.")


if __name__ == "__main__":
    groups = {"logreg": test_logreg, "prep": test_prep, "helpers": test_helpers}
    chosen = [a for a in sys.argv[1:] if a in groups] or list(groups)
    for g in chosen:
        groups[g]()
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['NOT DONE']} not done")
