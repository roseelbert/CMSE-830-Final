"""RCBD analysis matching the R workflow: lm(y ~ trt + rep), emmeans, Tukey, CLD letters."""
import numpy as np, pandas as pd
from scipy import stats

TRT_ORDER = ["LD", "385", "365", "330", "280"]


def _design(trt, rep, tl, rl):
    return np.column_stack([np.ones(len(trt))] + [(trt == t).astype(float) for t in tl[1:]]
                           + [(rep == r).astype(float) for r in rl[1:]])


def fit_rcbd(df, y, trt="trt", rep="rep"):
    df = df.dropna(subset=[y])
    tl = [t for t in TRT_ORDER if t in set(df[trt])]
    rl = sorted(df[rep].unique())
    T, R, yv = df[trt].values, df[rep].values, df[y].values.astype(float)
    X = _design(T, R, tl, rl)
    b, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ b
    dfe = len(yv) - np.linalg.matrix_rank(X)
    mse = resid @ resid / dfe
    V = mse * np.linalg.pinv(X.T @ X)
    # treatment F test (Type III, = emmeans::joint_tests): compare with block-only model
    X0 = _design(np.array(["_"] * len(T)), R, ["_"], rl)
    sse0 = np.sum((yv - X0 @ np.linalg.lstsq(X0, yv, rcond=None)[0]) ** 2)
    df1 = len(tl) - 1
    F = ((sse0 - resid @ resid) / df1) / mse
    # emmeans: average prediction over blocks with equal weight
    L = np.vstack([np.mean([_design(np.array([t]), np.array([r]), tl, rl)[0] for r in rl], 0) for t in tl])
    est, se = L @ b, np.sqrt(np.diag(L @ V @ L.T))
    tq = stats.t.ppf(0.975, dfe)
    em = pd.DataFrame({"trt": tl, "emmean": est, "SE": se, "df": dfe,
                       "lower.CL": est - tq * se, "upper.CL": est + tq * se})
    # Tukey pairwise
    pairs = []
    for i in range(len(tl)):
        for j in range(i + 1, len(tl)):
            c = L[i] - L[j]
            d, sed = c @ b, np.sqrt(c @ V @ c)
            t = d / sed
            p = stats.studentized_range.sf(abs(t) * np.sqrt(2), len(tl), dfe)
            pairs.append({"contrast": f"{tl[i]} - {tl[j]}", "estimate": d, "SE": sed, "t": t, "p (Tukey)": p,
                          "i": i, "j": j})
    pw = pd.DataFrame(pairs)
    em[".group"] = cld(est, pw)
    return {"emmeans": em, "pairs": pw.drop(columns=["i", "j"]), "F": F, "df": (df1, dfe),
            "p": stats.f.sf(F, df1, dfe), "mse": mse, "resid": resid, "fitted": X @ b, "data": df}


def cld(means, pw, alpha=0.05):
    """Compact letter display (insert-and-absorb). Highest mean gets 'a'."""
    k = len(means)
    sig = {(r.i, r.j) for r in pw.itertuples() if r[5] < alpha}
    sig |= {(j, i) for i, j in sig}
    groups = [set(range(k))]
    for i, j in sorted(sig):
        if i > j:
            continue
        new = []
        for g in groups:
            if i in g and j in g:
                new += [g - {i}, g - {j}]
            else:
                new.append(g)
        new = [g for g in new if not any(g < h for h in new)]  # absorb subsets
        groups = list({frozenset(g): g for g in new}.values())
    # order letters by the highest mean in each group
    groups.sort(key=lambda g: -max(means[x] for x in g))
    letters = ["".join(chr(97 + gi) for gi, g in enumerate(groups) if x in g) for x in range(k)]
    return letters


def outliers(res, cutoff=3.0):
    """Standardized residuals (resid / sqrt(MSE)) beyond the cutoff, like the R script's |resid| > 3 check."""
    z = res["resid"] / np.sqrt(res["mse"])
    out = res["data"].assign(std_resid=z)
    return out[np.abs(z) > cutoff]


def relative_efficiency(df, y, trt="trt", rep="rep"):
    """Efficiency of the RCBD relative to a CRD (no blocks), with Fisher's df correction.
    RE = 1.3 means a CRD would need about 30% more plants for the same precision."""
    df = df.dropna(subset=[y])
    r = fit_rcbd(df, y, trt, rep)
    g = df.groupby(trt)[y]
    df_crd = len(df) - df[trt].nunique()
    mse_crd = ((df[y] - g.transform("mean")) ** 2).sum() / df_crd
    df_rcbd = r["df"][1]
    corr = ((df_rcbd + 1) * (df_crd + 3)) / ((df_rcbd + 3) * (df_crd + 1))
    return {"RE": mse_crd / r["mse"] * corr, "mse_rcbd": r["mse"], "mse_crd": mse_crd,
            "df_rcbd": df_rcbd, "df_crd": df_crd, "p_rcbd": r["p"]}
