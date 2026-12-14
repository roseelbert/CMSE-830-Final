# Repeated Measures Utilization in Horticulture - Streamlit app
# Rose Elbert, CMSE 830, Fall 2026
# Run with:  streamlit run app.py
#
# Needs rcbd.py, design_regression.py and freshness.py next to this file.
# Data files (looked for in ./data/ first, then next to this script):
#   ph_combined.txt          postharvest basil data (long format, tab-separated)
#   uv_seedling.csv          UV propagation experiment, seedling stage (RCBD)
#   uv_finished.csv          UV propagation experiment, finished stage (RCBD)
#   design_grid.csv          required n for 2,700 designs (made by design_reg.py)
#   rm_power_validation.csv  analytic power vs. Monte Carlo simulated power

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pathlib import Path
from scipy import stats
from rcbd import fit_rcbd, relative_efficiency
import design_regression as dr
import freshness as fr

st.set_page_config(page_title="Experimental Designs in Horticulture", layout="wide")

# =====================================================================
# Shared settings: colors, labels, power formula
# =====================================================================

# Sequential blues for ORDERED groups (fewer -> more), plus a different line
# style for each so the lines are still distinguishable in grayscale or for
# color-blind users. Blue/orange for the two-group comparison is CVD-safe.
SEQ_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
LINE_STYLES = [(0, (1, 1.5)), "--", "-.", "-"]
ACCENT = "#eb6834"      # orange: "your design" markers
TARGET_GRAY = "#999999"

TESTS = {"Treatment main effect": "between",
         "Time main effect": "within",
         "Treatment × time": "interaction"}
TEST_HELP = {
    "between": "Do treatments differ on average, across all time points?",
    "within": "Does the response change over time (averaged over treatments)?",
    "interaction": "Do treatments change differently over time (do the curves diverge)?",
}
EFFECTS = {"Small (f = 0.10)": 0.10, "Medium (f = 0.25)": 0.25,
           "Large (f = 0.40)": 0.40, "Custom": None}


def rm_power(test, f, N, k, m, rho, eps=1.0, alpha=0.05):
    """Power of a repeated-measures ANOVA F test (noncentral F, same as G*Power).

    test : 'between' (treatment), 'within' (time) or 'interaction'
    f    : Cohen's f effect size
    N    : total number of experimental units (n per treatment x k)
    k    : number of treatments, m : number of time points
    rho  : correlation between repeated measurements on the same unit
    eps  : sphericity epsilon (1 = sphericity holds, 1/(m-1) = worst case)
    """
    N = np.asarray(N, dtype=float)
    if test == "between":
        lam = f**2 * N * m / (1 + (m - 1) * rho)
        df1, df2 = k - 1, N - k
    elif test == "within":
        lam = f**2 * N * m * eps / (1 - rho)
        df1, df2 = (m - 1) * eps, (N - k) * (m - 1) * eps
    else:  # interaction
        lam = f**2 * N * m * eps / (1 - rho)
        df1, df2 = (k - 1) * (m - 1) * eps, (N - k) * (m - 1) * eps
    return stats.ncf.sf(stats.f.ppf(1 - alpha, df1, df2), df1, df2, lam)


def subsample_f(f, s, icc):
    """Measuring s plants per experimental unit raises the effective effect size,
    because the unit mean is less noisy. The gain shrinks as ICC rises
    (plants in one unit that are very alike add little new information)."""
    if s == 1:
        return f
    return f / np.sqrt(icc + (1 - icc) / s)


def n_for_power(test, f, k, m, rho, eps, target=0.80, n_max=300):
    """Smallest n per treatment that reaches the target power (None if > n_max)."""
    ns = np.arange(2, n_max + 1)
    p = rm_power(test, f, ns * k, k, m, rho, eps)
    hit = np.nonzero(p >= target)[0]
    return int(ns[hit[0]]) if hit.size else None


def style_axes(ax):
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


APP_DIR = Path(__file__).resolve().parent


def data_path(name):
    """Find a data file in ./data/ (GitHub layout) or next to the app."""
    for folder in (APP_DIR / "data", APP_DIR):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(name)


@st.cache_data
def load_postharvest():
    return pd.read_csv(data_path("ph_combined.txt"), delimiter="\t")


@st.cache_data
def load_validation():
    return pd.read_csv(data_path("rm_power_validation.csv"))


# ---- UV propagation (RCBD) data ----
WAVES = ["LD", "385", "365", "330", "280"]
UV_VARS = {"height": "Height (cm)", "avgdiameter": "Average diameter (cm)",
           "growthindex": "Growth index (cm)", "caliper": "Caliper (mm)",
           "sdm": "Shoot dry mass (g)", "rdm": "Root dry mass (g)", "tdm": "Total dry mass (g)",
           "rs_ratio": "Root : shoot ratio", "qi": "Quality index", "marketability": "Marketability (1–9)"}


@st.cache_data
def load_uv():
    d = pd.concat([pd.read_csv(data_path("uv_seedling.csv")), pd.read_csv(data_path("uv_finished.csv"))])
    d["trt"] = d["wavelength"].astype(str)
    d["wavelength"] = d["trt"]
    d["rep"] = d["rep"].astype(str)
    return d


@st.cache_data
def all_relative_efficiency(uv):
    rows = []
    for stage in ["seedling", "finished"]:
        for var, lab in UV_VARS.items():
            for cv in sorted(uv.cultivar.unique()):
                d = uv[(uv.stage == stage) & (uv.cultivar == cv)]
                if var not in d or d[var].notna().sum() < 20:
                    continue
                r = relative_efficiency(d, var)
                rows.append({"stage": stage, "cultivar": cv, "var": var,
                             "label": f"{stage.capitalize()}: {lab}", "RE": r["RE"]})
    return pd.DataFrame(rows)


@st.cache_data
def freshness_pca():
    u = fr.unit_day_means(load_postharvest())
    scored, ev, load = fr.fit_pca(u)
    return u, scored, ev, load, fr.loo_stability(u)


@st.cache_data
def design_grid():
    return dr.prep_grid(pd.read_csv(data_path("design_grid.csv")))


# Readable names for the postharvest variables
VAR_NAMES = {"CF": "Chlorophyll fluorescence",
             "leaf_QI": "Leaf quality index (1–9)",
             "apical_shoot_QI": "Apical shoot quality index (1–9)",
             "axil_shoot_QI": "Axillary shoot quality index (1–9)",
             "apical_stem_WL": "Apical stem remaining fresh weight (g)",
             "axil_shoot_WL": "Axillary shoot remaining fresh weight (g)"}
VAR_TYPES = {"CF": "Continuous", "leaf_QI": "Ordinal", "apical_shoot_QI": "Ordinal",
             "axil_shoot_QI": "Ordinal", "apical_stem_WL": "Continuous",
             "axil_shoot_WL": "Continuous"}

# =====================================================================
# Header
# =====================================================================
st.title("Repeated Measures Utilization in Horticulture")
st.write(
    "Repeated-measures designs, where the same plant or plot is measured again and again over time, "
    "are underused in horticulture. Use this app to **plan the sample size** of an experiment before "
    "you run it, **see which design choices drive that sample size**, and learn from two real basil "
    "experiments: a **repeated-measures** postharvest storage study and a **randomized complete "
    "block design (RCBD)** propagation study."
)

tab_start, tab_plan, tab_compare, tab_ph, tab_rcbd, tab_methods = st.tabs(
    ["① Start here", "② Sample size planner", "③ Compare designs",
     "④ Postharvest example", "⑤ RCBD example", "⑥ Data, methods & limitations"])

# =====================================================================
# Tab 1: Start here (documentation / how to use)
# =====================================================================
with tab_start:
    st.header("How to use this app")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown(
            """
**Who it is for:** horticulture graduate students and faculty who already know
basic statistics (means, variance, ANOVA, p-values) and are designing an
experiment where each experimental unit is measured more than once.

**Suggested path**

*Repeated-measures designs*
1. **Sample size planner:** enter your design and the smallest effect you care about;
   get the units per treatment needed for 80% power.
2. **Compare designs:** see how treatments and plants per unit change *n*, and a
   regression that ranks **which design choices matter most**.
3. **Postharvest example:** real basil storage data: curves, summaries, ρ and ε for the
   planner, and a **freshness score (PCA)** that combines six measures.

*Randomized complete block design*

4. **RCBD example:** a UV propagation experiment: treatment means with Tukey letters, and
   **how many plants blocking saved**.

5. **Data, methods & limitations:** data sources, validation, assumptions.

**New since the midterm:** the design regression (2), the freshness score (3) and the RCBD example (4).
            """
        )
    with c2:
        st.subheader("Key terms")
        with st.expander("Experimental unit vs. subsample", expanded=True):
            st.write("The **experimental unit** is the smallest thing a treatment is "
                     "independently applied to (a pot, a tray, a bench, a storage box). "
                     "Plants measured *within* one unit are **subsamples**. They help "
                     "precision but are not independent replicates.")
        with st.expander("Power"):
            st.write("The probability that your experiment detects an effect *if it "
                     "really exists*. 80% is the conventional target; at 50% power, a "
                     "real effect is missed half the time.")
        with st.expander("Effect size (Cohen's f)"):
            st.write("How large the treatment differences are relative to the "
                     "noise. f = 0.10 small, 0.25 medium, 0.40 large. "
                     "f = √(η²ₚ / (1 − η²ₚ)), so a past study's partial eta-squared "
                     "can be converted to f.")
        with st.expander("Correlation between time points (ρ)"):
            st.write("How similar repeated measurements on the same unit are. High "
                     "ρ makes **time and treatment × time** effects *easier* to detect "
                     "(each unit is its own control) but the **treatment main effect** "
                     "*harder* (repeat measurements add less new information).")
        with st.expander("Sphericity (ε)"):
            st.write("Repeated-measures ANOVA assumes all pairs of time points are "
                     "equally correlated. Real data usually violate this: days close "
                     "together are more alike than days far apart. ε = 1 means the "
                     "assumption holds; smaller ε means it is violated and power for "
                     "time-related effects drops (Greenhouse–Geisser correction).")
        with st.expander("Blocking and RCBD"):
            st.write("A **block** is a group of experimental units expected to be alike (a bench, a "
                     "chamber, a run). In a randomized complete block design every treatment appears "
                     "once in each block, so block-to-block differences are removed from the error.")
        with st.expander("PCA (principal component analysis)"):
            st.write("Turns several correlated measurements into a few uncorrelated scores. The first "
                     "component (PC1) is the combination that captures the most variation.")
        with st.expander("ICC (intraclass correlation)"):
            st.write("How alike plants in the same experimental unit are (0 = no more "
                     "alike than plants in different units, 1 = identical). High ICC "
                     "means extra plants per unit add little information.")

# =====================================================================
# Tab 2: Sample size planner
# =====================================================================
with tab_plan:
    st.header("Sample size planner")
    st.write("Set your design on the left. The curve shows power for every possible "
             "number of experimental units per treatment. The orange marker is the *n* "
             "you are planning to use.")

    left, right = st.columns([1, 2.2], gap="large")
    with left:
        st.subheader("1 · What do you want to detect?")
        effect_label = st.selectbox(
            "Expected effect size", list(EFFECTS), index=1,
            help="The smallest difference worth detecting. Use a pilot study or a "
                 "published study if you have one; otherwise 'Medium' is a common default.")
        if EFFECTS[effect_label] is None:
            f = st.number_input("Cohen's f", 0.05, 1.50, 0.25, 0.01)
        else:
            f = EFFECTS[effect_label]
        test_label = st.radio("Effect you want to detect", list(TESTS),
                              help="Choose the hypothesis that answers your research question.")
        test = TESTS[test_label]
        st.caption(TEST_HELP[test])

        st.subheader("2 · Your design")
        k = st.slider("Number of treatments", 2, 6, 3)
        m = st.slider("Number of time points", 2, 8, 5)
        rho = st.slider("Correlation between time points (ρ)", 0.1, 0.9, 0.5, 0.1,
                        help="Not sure? 0.5 is moderate. The Postharvest tab "
                             "estimates ρ from real basil data.")
        eps = st.slider("Sphericity (ε)", round(1 / (m - 1), 2), 1.0, 1.0, 0.05,
                        help="1 = all time points equally correlated. Lower values "
                             "are more realistic for long time series.",
                        disabled=(m == 2))
        if m == 2:
            eps = 1.0  # sphericity always holds with only two time points
        s = st.selectbox("Plants measured per experimental unit", [1, 2, 3, 4, 5, 7])
        icc = st.slider("ICC (how alike plants in one unit are)", 0.0, 0.9, 0.3, 0.1,
                        disabled=(s == 1))

        st.subheader("3 · Your planned n")
        n_plan = st.slider("Experimental units per treatment you plan to use",
                           2, 60, 10,
                           help="Many horticulture studies use 10–15 per treatment.")

    f_eff = subsample_f(f, s, icc)
    n_req = n_for_power(test, f_eff, k, m, rho, eps)
    p_plan = float(rm_power(test, f_eff, n_plan * k, k, m, rho, eps))

    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Units per treatment for 80% power",
                  n_req if n_req else "> 300")
        c2.metric("Total experimental units", n_req * k if n_req else "—")
        c3.metric(f"Power at your n = {n_plan}", f"{p_plan:.0%}")
        c3.caption("✅ meets the 80% target" if p_plan >= 0.8 else "⚠️ below the 80% target")

        # x-range grows with the answer so the crossing point is always visible
        n_top = int(min(300, max(60, n_plan + 5, (n_req or 300) * 1.4)))
        ns = np.arange(2, n_top + 1)
        power = rm_power(test, f_eff, ns * k, k, m, rho, eps)

        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.plot(ns, power, color="#1c5cab", lw=2.5, label="Power")
        ax.axhline(0.8, color=TARGET_GRAY, ls=":", lw=1)
        ax.text(n_top, 0.79, "80% target", ha="right", va="top", fontsize=8, color="#666666")
        if n_req:
            ax.axvline(n_req, color="#1c5cab", ls="--", lw=1, alpha=0.7)
            ax.annotate(f"80% reached at n = {n_req}", (n_req, 0.04), xytext=(5, 0),
                        textcoords="offset points", color="#1c5cab", fontsize=9)
        ax.plot([n_plan], [p_plan], marker="D", ms=9, color=ACCENT, zorder=5)
        ax.annotate(f"your n = {n_plan}\npower = {p_plan:.0%}", (n_plan, p_plan),
                    xytext=(12, -10), textcoords="offset points", ha="left", va="top",
                    color=ACCENT, fontsize=9)
        ax.set_xlabel("Experimental units per treatment (n)")
        ax.set_ylabel("Power (probability of detecting the effect)")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, n_top)
        ax.set_title(f"{test_label}: f = {f:.2f}, {k} treatments, {m} time points, "
                     f"ρ = {rho:.1f}, ε = {eps:.2f}", loc="left", fontsize=10.5)
        style_axes(ax)
        st.pyplot(fig)
        plt.close(fig)

        # Labor estimate: what this design costs in measurements
        if n_req:
            plants = n_req * k * s
            st.info(f"**Workload at 80% power:** {n_req * k} experimental units × {s} "
                    f"plant{'s' if s > 1 else ''} = **{plants} plants**, measured {m} times "
                    f"= **{plants * m:,} measurements**.")

        # Same design, all three tests, so users see which hypothesis drives n
        st.subheader("Same design, all three hypotheses")
        rows = []
        for lbl, t in TESTS.items():
            nr = n_for_power(t, f_eff, k, m, rho, eps)
            rows.append({"Hypothesis": lbl,
                         "n per treatment for 80% power": nr if nr else "> 300",
                         f"Power at your n = {n_plan}":
                             f"{float(rm_power(t, f_eff, n_plan * k, k, m, rho, eps)):.0%}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("The treatment main effect almost always needs the most units. If your "
                   "real question is whether treatments *change differently over time*, "
                   "the treatment × time test is the one to power. α = 0.05 throughout.")

# =====================================================================
# Tab 3: Compare designs (interactive version of the notebook grid figure)
# =====================================================================
with tab_compare:
    st.header("Compare designs")
    st.write("Each line is a different design. Pick what to vary; everything else is "
             "held at the values below.")

    cc1, cc2, cc3, cc4 = st.columns(4)
    vary = cc1.radio("Vary", ["Number of treatments", "Plants per unit (subsampling)"])
    cmp_test_label = cc2.selectbox("Hypothesis", list(TESTS), key="cmp_test")
    cmp_f = cc3.select_slider("Effect size f", [0.10, 0.15, 0.25, 0.40], value=0.25)
    cmp_rho = cc4.select_slider("ρ", [0.2, 0.5, 0.8], value=0.5)
    cmp_test = TESTS[cmp_test_label]
    cmp_m = 5

    if vary == "Number of treatments":
        options = st.multiselect("Treatments to compare", [2, 3, 4, 5, 6],
                                 default=[2, 4, 6])
        designs = [(f"{kk} treatments", kk, 1, 0.0) for kk in sorted(options)]
    else:
        cmp_icc = st.slider("ICC among plants in a unit", 0.0, 0.9, 0.3, 0.1, key="cmp_icc")
        options = st.multiselect("Plants per unit to compare", [1, 2, 4, 7],
                                 default=[1, 2, 4])
        designs = [(f"{ss} plant{'s' if ss > 1 else ''} / unit", 3, ss, cmp_icc)
                   for ss in sorted(options)]

    if not designs:
        st.warning("Pick at least one design to compare.")
    else:
        ns = np.arange(2, 61)
        fig, ax = plt.subplots(figsize=(9, 4.4))
        table = []
        for i, (lbl, kk, ss, ii) in enumerate(designs):
            j = int(round(i * (len(SEQ_COLORS) - 1) / max(len(designs) - 1, 1)))
            fe = subsample_f(cmp_f, ss, ii)
            p = rm_power(cmp_test, fe, ns * kk, kk, cmp_m, cmp_rho)
            ax.plot(ns, p, color=SEQ_COLORS[j], ls=LINE_STYLES[i % len(LINE_STYLES)],
                    lw=2.2, label=lbl)
            nr = n_for_power(cmp_test, fe, kk, cmp_m, cmp_rho, 1.0)
            table.append({"Design": lbl, "n per treatment for 80%": nr if nr else "> 300",
                          "Total units": nr * kk if nr else "—",
                          "Total plants measured": nr * kk * ss if nr else "—"})
        ax.axhline(0.8, color=TARGET_GRAY, ls=":", lw=1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Experimental units per treatment (n)")
        ax.set_ylabel("Power")
        ax.set_title(f"{cmp_test_label}: f = {cmp_f}, {cmp_m} time points, ρ = {cmp_rho}",
                     loc="left", fontsize=10.5)
        ax.legend(frameon=False, loc="lower right")
        style_axes(ax)
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(pd.DataFrame(table), hide_index=True)

    # ---- What drives the required sample size? (one regression over a design grid) ----
    st.subheader("Which design choices drive the required sample size?")
    st.write(
        "The required *n* (80% power) was computed for 900 designs per hypothesis "
        "(6 effect sizes × 5 ρ × 5 treatment counts × 6 time-point counts). A regression, "
        "**log n ~ log f + ρ + log k + m**, then shows how much each setting matters.")
    reg_test_label = st.selectbox("Hypothesis", list(TESTS), key="reg_test")
    g = design_grid()
    mod, te, r2, err = dr.fit_and_test(g, TESTS[reg_test_label])
    fc = dr.fold_changes(g, TESTS[reg_test_label])
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.barh(fc.setting, np.log2(fc["fold change"]),
                color=[ACCENT if v > 1 else "#1c5cab" for v in fc["fold change"]])
        for i, (v, a, b) in enumerate(zip(fc["fold change"], fc["n from"], fc["n to"])):
            ax.text(np.log2(v) + (0.1 if v > 1 else -0.1), i, f"×{v:.2f}  (n {a} → {b})",
                    va="center", ha="left" if v > 1 else "right", fontsize=8)
        ax.axvline(0, color="#666666", lw=1)
        lim = np.abs(np.log2(fc["fold change"])).max() + 1.8
        ax.set_xlim(-lim, lim); ax.invert_yaxis()
        ax.set_xlabel("Change in required n (log₂ scale; right = more units needed)")
        ax.set_title("Each setting moved across its range, others held at the middle", loc="left", fontsize=9)
        style_axes(ax); st.pyplot(fig); plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.scatter(te.n, te.pred, s=9, alpha=0.6, color="#1c5cab")
        hi = max(te.n.max(), te.pred.max()) * 1.2
        ax.plot([1.5, hi], [1.5, hi], color=TARGET_GRAY, ls="--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Exact n"); ax.set_ylabel("Predicted n")
        ax.set_title("Check on 25% of designs not used to fit", loc="left", fontsize=9)
        style_axes(ax); st.pyplot(fig); plt.close(fig)
    m1, m2, m3 = st.columns(3)
    m1.metric("Test R² (log n)", f"{r2:.3f}")
    m2.metric("Median error in n", f"{err:.0f}%")
    m3.metric("Effect-size coefficient", f"{mod.params['logf']:.2f}")
    st.caption(
        "**Reading it:** effect size matters most by far: a small effect needs 10–14× more units than a "
        "large one (theory says n ∝ 1/f², a coefficient of −2). ρ pushes in opposite directions: high "
        "correlation makes the treatment main effect harder to detect but time effects much easier. "
        "**Where it fails:** for time effects, many designs need only 2–3 units; n cannot go lower, so "
        "the straight-line model is least accurate there.")

    # ---- Pseudoreplication demonstration ----
    st.subheader("Why plants inside one unit are not replicates")
    pc1, pc2, pc3 = st.columns(3)
    pr_s = pc1.selectbox("Plants per unit", [2, 4, 7], index=1, key="pr_s")
    pr_icc = pc2.slider("ICC", 0.0, 0.9, 0.3, 0.1, key="pr_icc")
    pr_n = pc3.slider("True experimental units per treatment", 2, 30, 4, key="pr_n")
    k3 = 3
    true_p = float(rm_power(cmp_test, subsample_f(cmp_f, pr_s, pr_icc), pr_n * k3, k3, cmp_m, cmp_rho))
    naive_p = float(rm_power(cmp_test, cmp_f, pr_n * pr_s * k3, k3, cmp_m, cmp_rho))
    m1, m2 = st.columns(2)
    m1.metric(f"Power you'd *claim* counting {pr_n * pr_s} plants as reps", f"{naive_p:.0%}")
    m2.metric(f"Actual power with {pr_n} real units × {pr_s} plants", f"{true_p:.0%}",
              delta=f"{(true_p - naive_p) * 100:+.0f} percentage points", delta_color="normal")
    st.caption("3 treatments, settings above. Treating subsamples as replicates inflates "
               "the degrees of freedom and makes a design look better powered than it is. "
               "The gap grows as ICC increases.")

# =====================================================================
# Tab 4: Postharvest example
# =====================================================================
with tab_ph:
    ph = load_postharvest()
    st.header("Postharvest example: basil in cold storage")
    st.write("Genovese basil stored at 5 °C and measured every other day for 13 days. "
             "Treatments are **TOH** (3 or 7) crossed with **si** (0, 25, 50, 75), "
             "with 2 replicate units per combination and several plants measured in each unit. "
             "That makes this dataset a real example of the subsampling structure "
             "in the planner: **rep = experimental unit, plant = subsample.**")

    o1, o2, o3 = st.columns(3)
    var = o1.selectbox("Measurement", list(VAR_NAMES), format_func=VAR_NAMES.get)
    scale = o2.radio("Scale", ["Raw values", "% of each plant's day-1 value"],
                     help="Expressing each plant relative to its own day 1 removes "
                          "plant-to-plant starting differences.")
    color_by = o3.radio("Color groups by", ["TOH", "si"], horizontal=True)
    show_plants = st.checkbox("Show every individual plant (faint lines)", value=True)

    d = ph[ph["variable"] == var].sort_values(["sample_id", "day"]).copy()
    if scale.startswith("%"):
        d["y"] = d["value"] / d.groupby("sample_id")["value"].transform("first") * 100
        ylab = f"{VAR_NAMES[var]} (% of day 1)"
    else:
        d["y"] = d["value"]
        ylab = VAR_NAMES[var]
    end_day = int(d["day"].max())

    levels = sorted(d[color_by].unique())
    if color_by == "TOH":
        palette = {3: "#2a78d6", 7: ACCENT}
    else:  # si is ordered, so use the sequential blues
        palette = dict(zip(levels, SEQ_COLORS))
    styles = dict(zip(levels, ["-", "--", "-.", (0, (1, 1.5))]))

    # Unit (rep)-level curves -> group mean ± SE across units
    unit_curves = d.groupby(["TOH", "si", "rep", "day"])["y"].mean().reset_index()
    curve = (unit_curves.groupby([color_by, "day"])["y"]
             .agg(mean="mean", se=lambda x: x.std(ddof=1) / np.sqrt(len(x)))
             .reset_index())

    # Distill each plant to one number: AUC (time-averaged level) and endpoint
    def summarize_plant(g):
        days, y = g["day"].to_numpy(), g["y"].to_numpy()
        return pd.Series({"AUC": np.trapezoid(y, days) / (days.max() - days.min()),
                          "Endpoint": y[-1]})

    plants = (d.groupby(["TOH", "si", "rep", "plant"])
                .apply(summarize_plant, include_groups=False).reset_index())
    units = plants.groupby(["TOH", "si", "rep"])[["AUC", "Endpoint"]].mean().reset_index()

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    for lvl in levels:
        col = palette[lvl]
        if show_plants:
            for _, g in d[d[color_by] == lvl].groupby("sample_id"):
                axA.plot(g["day"], g["y"], color=col, alpha=0.07, lw=0.8)
        c = curve[curve[color_by] == lvl]
        axA.fill_between(c["day"], c["mean"] - c["se"], c["mean"] + c["se"],
                         color=col, alpha=0.2, lw=0)
        axA.plot(c["day"], c["mean"], color=col, ls=styles[lvl], lw=2.5, marker="o",
                 ms=5, label=f"{color_by} {lvl}")
    axA.axvline(end_day, color=TARGET_GRAY, ls=":", lw=1)
    axA.set_xlabel("Days in storage at 5 °C")
    axA.set_ylabel(ylab)
    axA.set_xticks(sorted(d["day"].unique()))
    axA.set_title("A. Full repeated-measures curves (mean ± SE of reps)", loc="left", fontsize=11)
    axA.legend(frameon=False, loc="best")

    width = 0.6 / len(levels)
    rng = np.random.default_rng(1)
    for i, measure in enumerate(["AUC", "Endpoint"]):
        for j, lvl in enumerate(levels):
            y = units.loc[units[color_by] == lvl, measure]
            x0 = i + (j - (len(levels) - 1) / 2) * width
            axB.scatter(x0 + rng.uniform(-0.03, 0.03, len(y)), y, color=palette[lvl],
                        alpha=0.45, s=28, lw=0)
            ci = stats.t.ppf(0.975, len(y) - 1) * y.std(ddof=1) / np.sqrt(len(y))
            axB.errorbar(x0, y.mean(), yerr=ci, color=palette[lvl], fmt="o", ms=7,
                         capsize=4, lw=2)
    axB.set_xticks([0, 1])
    axB.set_xticklabels(["AUC\n(average over storage)", f"Endpoint\n(day {end_day} only)"])
    axB.set_ylabel(ylab)
    axB.set_title("B. Distilled: one number per rep (mean ± 95% CI)", loc="left", fontsize=11)
    for ax in (axA, axB):
        style_axes(ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Panel A keeps all the information. Panel B reduces each rep to a single "
               "number so a standard ANOVA can be run on independent units. AUC uses every "
               "measurement; the endpoint throws away all but the last day.")

    # ---- ANOVA on the distilled summaries ----
    st.subheader("Does TOH or si affect the distilled summaries?")
    pseudo = st.toggle("Treat every plant as a replicate (pseudoreplication, for comparison)")
    data_for_model = plants if pseudo else units
    anova_rows = []
    for measure in ["AUC", "Endpoint"]:
        model = smf.ols(f"{measure} ~ C(TOH) * C(si)", data=data_for_model).fit()
        tab = sm.stats.anova_lm(model, typ=2)
        for term, label in [("C(TOH)", "TOH"), ("C(si)", "si"), ("C(TOH):C(si)", "TOH × si")]:
            anova_rows.append({"Summary": measure, "Effect": label,
                               "F": round(tab.loc[term, "F"], 2),
                               "df": f"{int(tab.loc[term, 'df'])}, {int(tab.loc['Residual', 'df'])}",
                               "p-value": round(tab.loc[term, "PR(>F)"], 4)})
    anova = pd.DataFrame(anova_rows)
    st.dataframe(anova.style.map(lambda p: "font-weight: bold" if p < 0.05 else "",
                                 subset=["p-value"]),
                 hide_index=True)
    if pseudo:
        st.warning(f"With plants as replicates the residual df jumps to "
                   f"{anova['df'].iloc[0].split(', ')[1]}, so p-values shrink. That precision "
                   "is fake: plants in the same rep share storage conditions and are not "
                   "independent. Compare with the toggle off.")
    else:
        st.caption(f"Two-way ANOVA (Type II) with rep means as the experimental units "
                   f"({len(units)} units). Bold = p < 0.05. With only 2 reps per "
                   "combination, power here is low. See the planner for how many reps would be needed.")

    # ---- Estimate rho and sphericity from these data -> feed back to planner ----
    st.subheader("Use these data to set ρ and ε in the planner")
    wide = d.pivot_table(index=["sample_id", "TOH", "si"], columns="day", values="value")
    resid = wide - wide.groupby(level=["TOH", "si"]).transform("mean")
    S = np.cov(resid.to_numpy(), rowvar=False)
    m_obs = S.shape[0]
    # Orthonormal contrasts -> Greenhouse-Geisser epsilon
    C = np.linalg.qr(np.vstack([np.ones(m_obs), np.eye(m_obs)[:-1]]).T)[0][:, 1:].T
    M = C @ S @ C.T
    gg_eps = np.trace(M) ** 2 / ((m_obs - 1) * np.trace(M @ M))
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(resid.to_numpy(), rowvar=False)
    rho_hat = np.nanmean(R[np.triu_indices(m_obs, 1)])
    e1, e2 = st.columns(2)
    e1.metric("Average correlation between days (ρ)", f"{rho_hat:.2f}")
    e2.metric("Greenhouse–Geisser ε", f"{gg_eps:.2f}",
              help=f"Lower bound for {m_obs} time points is {1 / (m_obs - 1):.2f}.")
    st.caption("Estimated from plant-level residuals after removing each treatment's mean "
               "curve. ε well below 1 means sphericity is violated, which is typical when "
               "days close together are more alike than days far apart. "
               + ("Day 1 has no variation for quality indices (all plants start at 9), so "
                  "ρ is averaged over the remaining days. " if VAR_TYPES[var] == "Ordinal" else "")
               + "Remaining fresh weight changes slowly and steadily, so its ρ is near 1.")

    # ---- Freshness score (PCA) ----
    st.subheader("Combine the six measures into one freshness score (PCA)")
    st.write(
        "Each measure was taken on different plants, so plants are averaged within each rep "
        "(the experimental unit) on each day: 16 units × 7 days. Each measure is standardized, then "
        "principal component analysis finds the combination that captures the most variation.")
    u_pca, scored, ev, load, loo = freshness_pca()
    p1, p2, p3 = st.columns([1, 1.2, 1.5])
    with p1:
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.bar(range(1, 7), ev * 100, color=["#0d366b"] + ["#86b6ef"] * 5)
        for x, v in zip(range(1, 7), ev):
            ax.text(x, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=8)
        ax.set_xlabel("Component"); ax.set_ylabel("% of variance"); ax.set_ylim(0, 85)
        ax.set_title("Scree plot", loc="left", fontsize=10)
        style_axes(ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with p2:
        short = {"CF": "Chl. fluor.", "leaf_QI": "Leaf QI", "apical_shoot_QI": "Apical QI",
                 "axil_shoot_QI": "Axillary QI", "apical_stem_WL": "Apical stem wt",
                 "axil_shoot_WL": "Axillary wt"}
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.barh([short[m] for m in load.index], load["PC1"], color="#0d366b")
        ax.axvline(0, color="#666666", lw=0.8); ax.invert_yaxis()
        ax.set_xlabel("PC1 loading")
        ax.set_title("What PC1 is made of", loc="left", fontsize=10)
        style_axes(ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with p3:
        dd = scored.reset_index()
        lv = sorted(dd[color_by].unique())
        pal = {3: "#2a78d6", 7: ACCENT} if color_by == "TOH" else dict(zip(lv, SEQ_COLORS))
        cv_ = dd.groupby([color_by, "day"]).PC1.agg(["mean", "sem"]).reset_index()
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        for l, sty in zip(lv, ["-", "--", "-.", (0, (1, 1.5))]):
            c = cv_[cv_[color_by] == l]
            ax.fill_between(c.day, c["mean"] - c["sem"], c["mean"] + c["sem"], color=pal[l], alpha=0.18, lw=0)
            ax.plot(c.day, c["mean"], ls=sty, marker="o", ms=3.5, lw=2, color=pal[l], label=f"{color_by} {l}")
        ax.set_xlabel("Days in storage"); ax.set_ylabel("Freshness score (PC1)")
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("Freshness over storage (mean ± SE of units)", loc="left", fontsize=10)
        style_axes(ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption(
        f"**PC1 explains {ev[0]:.0%} of the variation** and is close to an average of fluorescence, "
        "the three quality scores and axillary shoot weight (higher = fresher). Apical stem weight "
        f"barely contributes: it follows its own pattern (PC2, {ev[1]:.0%}). Dropping any one unit leaves "
        f"PC1 essentially unchanged (|cosine| ≥ {loo:.4f}). One score now replaces six charts: freshness "
        "falls steadily through storage, and treatment groups overlap. Groups follow the "
        "*Color groups by* choice at the top of this tab.")

# =====================================================================
# Tab 5: RCBD example
# =====================================================================
with tab_rcbd:
    st.header("RCBD example: UV light on basil propagation")
    st.write(
        "In a **randomized complete block design (RCBD)** every treatment appears once in each "
        "block (here, a replicate run). Blocks remove background differences from the error. "
        "This tab analyzes a real UV experiment as an RCBD and asks: **how many plants did "
        "blocking save?**")
    uv = load_uv()
    st.caption("5 basil cultivars × 5 lighting treatments (LD control, or night interruption with "
               "385, 365, 330 or 280 nm) × 2 blocks × 10 plants, at the seedling and finished stage. "
               "Some 280 nm plants died, so those cells are smaller or empty.")

    st.subheader("1 · Treatment means")
    a1, a2, a3 = st.columns(3)
    stage = a1.radio("Growth stage", ["seedling", "finished"], horizontal=True, format_func=str.capitalize)
    cv = a2.selectbox("Cultivar", sorted(uv.cultivar.unique()))
    sub = uv[(uv.stage == stage) & (uv.cultivar == cv)]
    uvar = a3.selectbox("Response", [v for v in UV_VARS if v in sub and sub[v].notna().any()],
                        format_func=UV_VARS.get)
    res = fit_rcbd(sub, uvar)
    em = res["emmeans"]
    left, right = st.columns([1.6, 1])
    with left:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        rng = np.random.default_rng(0)
        for i, t in enumerate(em.trt):
            y = res["data"].loc[res["data"].trt == t, uvar]
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=12, alpha=0.3, color="#86b6ef", lw=0)
        ax.errorbar(range(len(em)), em.emmean, yerr=[em.emmean - em["lower.CL"], em["upper.CL"] - em.emmean],
                    fmt="o", color="#0d366b", ms=7, capsize=4, lw=2)
        top = max(res["data"][uvar].max(), em["upper.CL"].max())
        for i, g_ in enumerate(em[".group"]):
            ax.text(i, top * 1.04, g_, ha="center", va="bottom", fontsize=11, color="#0d366b", fontweight="bold")
        ax.set_xticks(range(len(em)))
        ax.set_xticklabels([("LD (control)" if t == "LD" else f"{t} nm") for t in em.trt])
        ax.set_ylabel(UV_VARS[uvar]); ax.set_ylim(top=top * 1.15)
        ax.set_title(f"{cv}, {stage}: mean ± 95% CI (dots = plants)", loc="left", fontsize=10)
        style_axes(ax); st.pyplot(fig); plt.close(fig)
    with right:
        df1, df2 = res["df"]
        st.metric("Treatment effect", f"F({df1}, {df2}) = {res['F']:.1f}")
        st.caption(f"p = {res['p']:.2g}. Model: response ~ treatment + block.")
        st.write("Treatments sharing a letter are **not** significantly different (Tukey, α = 0.05).")
        st.caption("This reproduces the original R analysis (emmeans + Tukey letters) for 78 of 93 "
                   "published tables; the rest trace to spreadsheet errors or later data edits.")

    st.subheader("2 · How many plants did blocking save?")
    st.write("Reanalyzing the same data **without blocks** (a completely randomized design, CRD) "
             "gives a larger error variance. The ratio is the **relative efficiency (RE)**: "
             "RE = 1.3 means a CRD needs about 30% more plants for the same precision.")
    re_all = all_relative_efficiency(uv)
    order = re_all.groupby("var").RE.median().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(range(len(order)), order.values, color="#1c5cab", alpha=0.85, label="median across cultivars & stages")
    for i, v in enumerate(order.index):
        pts = re_all.loc[re_all["var"] == v, "RE"]
        ax.scatter(np.full(len(pts), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(pts)),
                   pts, s=12, color="#0d366b", zorder=3)
    ax.axhline(1, color=TARGET_GRAY, ls=":", lw=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([UV_VARS[v].split(" (")[0] for v in order.index], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Relative efficiency (RCBD vs CRD)")
    ax.set_title("Bars = median, dots = each cultivar × stage", loc="left", fontsize=10)
    style_axes(ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    b1, b2 = st.columns(2)
    b1.metric("Median RE (all 70 cases)", f"{re_all.RE.median():.2f}")
    b2.metric("Cases where blocking helped (RE > 1.1)", f"{(re_all.RE > 1.1).mean():.0%}")
    st.caption("Size and dry-mass traits gain the most from blocking; caliper, ratios and 1–9 scores "
               "gain almost nothing, because the two runs mostly differed in plant *size*.")
    p1, p2 = st.columns(2)
    n_rcbd = p1.number_input("Plants per treatment with blocking", 4, 200, 20)
    re_pick = p2.slider("Relative efficiency", 1.0, 2.2, float(round(re_all.RE.median(), 2)), 0.01)
    st.info(f"Without blocking you would need about **{int(np.ceil(n_rcbd * re_pick))} plants per "
            f"treatment** for the same precision ({int(np.ceil(n_rcbd * re_pick)) - n_rcbd} extra).")
    st.caption("**Cautions:** only 2 blocks, so each RE is itself uncertain. Plants are entered as "
               "replicates with block as a fixed effect, matching the original R analysis.")


# =====================================================================
# Tab 6: Data, methods & limitations
# =====================================================================
with tab_methods:
    ph = load_postharvest()
    uv_all = load_uv()
    uv_n = [int((uv_all.stage == s_).sum()) for s_ in ("seedling", "finished")]
    st.header("Data, methods & limitations")

    st.subheader("Data")
    st.markdown(
        f"""
**Postharvest dataset (`ph_combined.txt`).** Collected by the author during M.S.
research at Michigan State University. Long format: **one row = one measurement of one
plant on one day** ({ph.shape[0]:,} rows × {ph.shape[1]} columns). Each plant
(`sample_id`) is measured on 7 days (1–13). Plants are subsamples within replicate
units (`rep`), which are the experimental units.

**UV propagation dataset (`uv_seedling.csv`, `uv_finished.csv`).** Collected by the author
(M.S. research, MSU). One row = **one plant**. 5 basil cultivars × 5 lighting treatments (long-day
control, or night interruption with 385, 365, 330 or 280 nm) × 2 replicate runs (blocks) × 10 plants,
measured at the seedling ({uv_n[0]} plants) and finished ({uv_n[1]} plants) stages.

**Design grid (`design_grid.csv`).** Generated, not measured: required *n* for 80% power for
2,700 designs (3 hypotheses × 6 effect sizes × 5 ρ × 5 treatment counts × 6 time-point counts),
computed with the same power formula as the planner (code in the notebook).

**Power calculations.** Not a dataset. Power is computed directly from the
noncentral F distribution for each setting the user picks.
        """)
    with st.expander("Variable dictionary (all datasets)"):
        st.markdown(
            """
| Dataset | Column | Meaning | Type |
|---|---|---|---|
| Postharvest | `sample_id` | plant ID (variable_rep_TOH_si_plant) | ID |
| Postharvest | `TOH` | time of harvest: 7 = 0700 h, 3 = 1500 h | treatment (2 levels) |
| Postharvest | `si` | silicon rate (0, 25, 50, 75) | treatment (4 levels) |
| Postharvest | `rep` | replicate unit = experimental unit | block / unit |
| Postharvest | `plant` | plant within rep (subsample); **different plants for each variable** | subsample |
| Postharvest | `day` | days in storage at 5 °C (1, 3, …, 13) | time |
| Postharvest | `variable` | CF, leaf_QI, apical_shoot_QI, axil_shoot_QI, apical_stem_WL, axil_shoot_WL | measure name |
| Postharvest | `value` | CF: chlorophyll fluorescence (Fv/Fm); QI: 1–9 quality score (9 = best); WL: remaining fresh weight (g) | response |
| UV | `wavelength` | LD control, 385, 365, 330, 280 nm | treatment (5 levels) |
| UV | `rep` | replicate run | block |
| UV | `height`, `diameter`, `diameter2`, `avgdiameter`, `growthindex` | plant size (cm) | continuous |
| UV | `caliper` | stem caliper (mm) | continuous |
| UV | `sdm`, `rdm`, `tdm` | shoot, root, total dry mass (g) | continuous |
| UV | `rs_ratio` | root : shoot dry mass | ratio |
| UV | `qi`, `sq`, `marketability` | quality index, sturdiness quotient, 1–9 marketability score | derived / ordinal |
            """)

    audit = (ph.groupby("variable")
               .agg(plants=("sample_id", "nunique"), rows=("value", "size"),
                    minimum=("value", "min"), maximum=("value", "max"),
                    missing=("value", lambda x: int(x.isna().sum())))
               .reset_index())
    audit.insert(1, "Measurement", audit["variable"].map(VAR_NAMES))
    audit.insert(2, "Type", audit["variable"].map(VAR_TYPES))
    st.dataframe(audit, hide_index=True)

    q1, q2, q3 = st.columns(3)
    q1.metric("Missing values", int(ph.isna().sum().sum()))
    q2.metric("Duplicate rows", int(ph.duplicated().sum()))
    q3.metric("Plant × day duplicates",
              int(ph.duplicated(["sample_id", "day"]).sum()))
    st.markdown(
        """
**Data-quality decisions**
1. The data are complete (no missing values), so no imputation is needed.
2. No duplicate rows or repeated plant × day measurements, so nothing was removed.
3. All values are within plausible ranges (quality indices 1–9), so all data are kept.
4. Quality indices are ordinal (1–9 scale); they are plotted as means for
   illustration, but an ordinal model would be more rigorous.
        """)

    st.subheader("Power method and validation")
    st.markdown(
        r"""
Power uses the noncentral F distribution, the same approach as G\*Power's
"ANOVA: repeated measures" options. For *N* total units, *k* treatments,
*m* time points, correlation ρ and sphericity ε:

- **Treatment main effect:** λ = f²·N·m / (1 + (m−1)ρ), df = (k−1, N−k)
- **Time main effect:** λ = f²·N·m·ε / (1−ρ), df = ((m−1)ε, (N−k)(m−1)ε)
- **Treatment × time:** λ = f²·N·m·ε / (1−ρ), df = ((k−1)(m−1)ε, (N−k)(m−1)ε)

Subsampling *s* plants per unit with intraclass correlation ICC raises the effective
effect size to f / √(ICC + (1−ICC)/s).
        """)
    try:
        val = load_validation()
        mad = val["difference"].abs().mean()
        v1, v2 = st.columns([1, 1.3])
        with v1:
            st.write(f"The analytic formula was checked against **Monte Carlo simulation** "
                     f"(simulated datasets analyzed with repeated-measures ANOVA) for "
                     f"{len(val)} designs. Mean absolute difference: **{mad:.3f}** "
                     f"(max {val['difference'].abs().max():.3f}). Results were also "
                     f"cross-checked in R.")
            st.dataframe(val.groupby("effect")["difference"]
                         .agg(designs="size",
                              mean_abs_diff=lambda x: round(x.abs().mean(), 4))
                         .rename(index={v: k for k, v in TESTS.items()}))
        with v2:
            fig, ax = plt.subplots(figsize=(5, 4))
            markers = {"between": "o", "within": "s", "interaction": "^"}
            cols = {"between": "#2a78d6", "within": ACCENT, "interaction": "#1baf7a"}
            for t, g in val.groupby("effect"):
                ax.scatter(g["power_analytic"], g["power_simulated"], s=22, alpha=0.7,
                           marker=markers[t], color=cols[t],
                           label={v: k for k, v in TESTS.items()}[t])
            ax.plot([0, 1], [0, 1], color=TARGET_GRAY, lw=1, ls="--")
            ax.set_xlabel("Analytic power (app)")
            ax.set_ylabel("Simulated power")
            ax.set_title("Points on the line = formula matches simulation",
                         loc="left", fontsize=10)
            ax.legend(frameon=False, fontsize=8)
            style_axes(ax)
            st.pyplot(fig)
            plt.close(fig)
    except FileNotFoundError:
        st.info("Add rm_power_validation.csv to the app folder to show the validation check.")

    st.subheader("New analyses (final project) and how they were checked")
    st.markdown(
        """
| Analysis | Method | Evaluation / validation |
|---|---|---|
| **RCBD** (UV data) | OLS `y ~ treatment + rep`; estimated marginal means; Tukey-adjusted pairs; compact letters | Reproduces the original R `emmeans` output for 78 of 93 tables (remaining differences traced to data edits / spreadsheet errors); residual Q–Q and residual-vs-fitted plots |
| **Blocking efficiency** | Relative efficiency of RCBD vs. CRD, Fisher's df correction | Compared across 70 cultivar × response combinations |
| **Design regression** | OLS: log *n* ~ log f + ρ + log k + m, over 2,700 designs | Random 75/25 train/test split; log f coefficient checked against theory (−2) |
| **Freshness score** | PCA on standardized unit × day means of six postharvest measures | Scree plot; leave-one-unit-out stability of PC1 |
        """)

    st.subheader("Assumptions and limitations")
    st.markdown(
        """
- **Balanced, complete designs.** Every treatment has the same number of units and no
  measurements are missing. Unbalanced data or dropouts reduce power.
- **Normal residuals and equal variances across treatments.** Ordinal scores
  (quality indices) and percentages may violate this.
- **One correlation (ρ) for all pairs of time points.** Sphericity can be relaxed with ε,
  but ε is a single correction. It does not model a specific structure such as AR(1),
  where nearby days are more correlated. Mixed models with an explicit covariance
  structure would handle this better.
- **Effect size must be guessed in advance.** The answer is only as good as the f you enter.
  Use pilot data or published η²ₚ where possible.
- **Treatments are assumed to be representative**, and subsamples within a unit are
  assumed exchangeable (one ICC for all units).
- **Postharvest example is small** (2 reps per treatment combination, one cultivar, one
  storage temperature), so it illustrates methods and is not meant to support general conclusions.
- **RCBD analysis treats plants as replicates** (with rep as a fixed block), matching the
  original R analysis; with only 2 blocks a stricter unit-mean analysis has very little power.
- **Design regression describes the power formula, not real data.** It is a summary of how the
  formula behaves; it breaks down where the required n hits its minimum of 2.
- **Freshness score** combines ordinal (1–9) and continuous measures after standardizing; it is
  driven mostly by storage time.
- **Basic statistics knowledge is assumed.** The app defines key terms but does not teach
  ANOVA from scratch.
        """)

    st.subheader("AI-use disclosure")
    st.write("Claude (Anthropic) was used to help write the Python/Streamlit code, translate "
             "the R RCBD analysis into Python, and write the PCA and design-regression code. "
             "Power results were checked against simulation and R, and the RCBD results against the "
             "original R output. The project question, data, design decisions and interpretation "
             "are the author's. Full disclosure: AI_DISCLOSURE.md in the GitHub repository.")
