"""Design regression: which design choices drive the required sample size?
Fits log(n) ~ log(f) + rho + log(k) + m to the design grid made by design_reg.py."""
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

FORMULA = "logn ~ logf + rho + logk + m"


def prep_grid(g):
    g = g.copy()
    g["logn"], g["logf"], g["logk"] = np.log(g.n), np.log(g.f), np.log(g.k)
    return g


def fit_and_test(g, test, seed=830, test_frac=0.25):
    """Fit on a random 75% of designs, report accuracy on the held-out 25%."""
    d = g[g.test == test].reset_index(drop=True)
    hold = np.random.default_rng(seed).random(len(d)) < test_frac
    mod = smf.ols(FORMULA, d[~hold]).fit()
    te = d[hold].assign(pred=np.exp(mod.predict(d[hold])))
    resid = te.logn - np.log(te.pred)
    r2 = 1 - (resid ** 2).sum() / ((te.logn - te.logn.mean()) ** 2).sum()
    err = 100 * np.median(np.abs(te.pred / te.n - 1))
    return mod, te, r2, err


def fold_changes(g, test):
    """How many times larger the required n gets across the range of each setting (others held at middle values)."""
    d = g[g.test == test]
    base = {"f": 0.25, "rho": 0.5, "k": 4, "m": 5}
    ranges = {"f": (0.40, 0.10), "rho": (0.1, 0.9), "k": (2, 6), "m": (8, 2)}
    labels = {"f": "Effect size 0.40 → 0.10", "rho": "ρ 0.1 → 0.9", "k": "Treatments 2 → 6", "m": "Time points 8 → 2"}
    out = []
    for fac, (a, b) in ranges.items():
        sel = d
        for o, v in base.items():
            if o != fac:
                sel = sel[np.isclose(sel[o], v)]
        n_a = sel[np.isclose(sel[fac], a)].n.iloc[0]
        n_b = sel[np.isclose(sel[fac], b)].n.iloc[0]
        out.append({"setting": labels[fac], "n from": n_a, "n to": n_b, "fold change": n_b / n_a})
    return pd.DataFrame(out)
