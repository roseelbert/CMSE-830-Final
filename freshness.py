"""Freshness score: PCA on the six postharvest measures, averaged to experimental unit x day."""
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

MEASURES = ["CF", "leaf_QI", "apical_shoot_QI", "axil_shoot_QI", "apical_stem_WL", "axil_shoot_WL"]
UNIT = ["TOH", "si", "rep"]


def unit_day_means(ph):
    """Each measure came from different plants, so average plants to rep (experimental unit) x day."""
    return ph.groupby(UNIT + ["day", "variable"])["value"].mean().unstack("variable")[MEASURES]


def fit_pca(u):
    """Standardize each measure, run PCA. PC1 sign set so higher = fresher (follows leaf QI)."""
    Z = StandardScaler().fit_transform(u[MEASURES])
    pca = PCA().fit(Z)
    sign = np.sign(pca.components_[0, MEASURES.index("leaf_QI")])
    load = pd.DataFrame(pca.components_.T, index=MEASURES,
                        columns=[f"PC{i + 1}" for i in range(len(MEASURES))])
    load["PC1"] *= sign
    scored = u.copy()
    scored["PC1"] = pca.transform(Z)[:, 0] * sign
    return scored, pca.explained_variance_ratio_, load


def loo_stability(u):
    """Smallest |cosine| between PC1 loadings when each unit is left out in turn (1 = identical)."""
    ref = fit_pca(u)[2]["PC1"].values
    idx = u.index.droplevel("day")
    return min(abs(fit_pca(u[idx != un])[2]["PC1"].values @ ref) for un in idx.unique())
