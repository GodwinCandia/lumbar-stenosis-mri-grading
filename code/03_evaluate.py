"""
Step 3 — Evaluate (run on your Mac; CPU only, a few minutes)

Usage:
    python 03_evaluate.py --preds path/to/folder_with_preds_csvs --meta path/to/study_meta.csv

Produces a `results/` folder with tables (CSV) and figures (PNG) for the manuscript:
  table1_sequence_ablation.csv     per config x condition: weighted log loss, AUC (severe),
                                   AUC (moderate-or-worse), quadratic weighted kappa, accuracy
  table2_paired_vs_all.csv         difference of each config vs the full protocol (95% CI)
  table3_triage.csv                patient-level "any severe" triage at a 90%-specificity threshold
  table4_calibration_conformal.csv ECE before/after temperature scaling; conformal coverage & set size
  table5_subgroups.csv             performance by scanner vendor and field strength
  table6_attention.csv             share of attention each sequence receives
  fig1_ablation.png, fig2_triage_roc.png, fig3_reliability.png, fig4_subgroups.png
All confidence intervals are 95% patient-level (cluster) bootstrap intervals.
"""
import os, glob, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, cohen_kappa_score, roc_curve

CONDITIONS = ["spinal_canal_stenosis",
              "left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing",
              "left_subarticular_stenosis", "right_subarticular_stenosis"]
COND_SHORT = {"spinal_canal_stenosis": "Canal", "left_neural_foraminal_narrowing": "L foramen",
              "right_neural_foraminal_narrowing": "R foramen", "left_subarticular_stenosis": "L subarticular",
              "right_subarticular_stenosis": "R subarticular", "ALL": "All conditions"}
CONFIG_ORDER = ["sagT2", "sagT2_sagT1", "sagT2_axT2", "all"]
CONFIG_LABEL = {"sagT2": "Sag T2 only", "sagT2_sagT1": "Sag T2 + Sag T1",
                "sagT2_axT2": "Sag T2 + Ax T2", "all": "All three"}
W = np.array([1.0, 2.0, 4.0])
PCOLS = ["p_normal_mild", "p_moderate", "p_severe"]


# ---------------------------------------------------------------- metrics
def wlogloss(P, y):
    p = np.clip(P[np.arange(len(y)), y], 1e-7, 1)
    w = W[y]
    return float(-(w * np.log(p)).sum() / w.sum())

def auc(y_bin, s):
    return float(roc_auc_score(y_bin, s)) if 0 < y_bin.sum() < len(y_bin) else np.nan

def metrics(P, y):
    return {"weighted_logloss": wlogloss(P, y),
            "auc_severe": auc((y == 2).astype(int), P[:, 2]),
            "auc_moderate_plus": auc((y >= 1).astype(int), P[:, 1] + P[:, 2]),
            "qwk": float(cohen_kappa_score(y, P.argmax(1), weights="quadratic")) if len(np.unique(y)) > 1 else np.nan,
            "accuracy": float((P.argmax(1) == y).mean())}

def ece(p, y_bin, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y_bin[m].mean())
    return float(e)


# ---------------------------------------------------------------- bootstrap
class ClusterBoot:
    """Resample patients with replacement; returns row indices for each replicate."""
    def __init__(self, study_ids, B, seed=0):
        codes, uniq = pd.factorize(study_ids)
        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
        self.groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
        rng = np.random.default_rng(seed)
        self.draws = [rng.integers(0, len(uniq), len(uniq)) for _ in range(B)]

    def __iter__(self):
        for d in self.draws:
            yield np.concatenate([self.groups[i] for i in d])

def ci(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    return (np.nan, np.nan) if len(v) < 10 else (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

def fmt(est, lo, hi, d=3):
    return f"{est:.{d}f} ({lo:.{d}f}–{hi:.{d}f})" if np.isfinite(est) else "n/a"


# ---------------------------------------------------------------- calibration helpers
def apply_temperature(P, T):
    logit = np.log(np.clip(P, 1e-7, 1)) / T
    logit -= logit.max(1, keepdims=True)
    e = np.exp(logit)
    return e / e.sum(1, keepdims=True)

def fit_temperature(P, y):
    grid = np.exp(np.linspace(np.log(0.3), np.log(5), 120))
    nll = [-np.log(np.clip(apply_temperature(P, T)[np.arange(len(y)), y], 1e-7, 1)).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])

def conformal(P_cal, y_cal, P_test, alpha):
    s = 1 - P_cal[np.arange(len(y_cal)), y_cal]
    n = len(s)
    q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    sets = P_test >= 1 - q
    return sets


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="folder containing preds_*.csv (and attention_*.csv)")
    ap.add_argument("--meta", required=True, help="study_meta.csv from step 1")
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--spec", type=float, default=0.90, help="target specificity for triage threshold")
    ap.add_argument("--alpha", type=float, default=0.10, help="conformal miscoverage (0.10 = 90% coverage)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(a.preds, "preds_*.csv")))
    if not files:
        raise SystemExit(f"No preds_*.csv found in {a.preds}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.label >= 0]
    # seed ensemble: average probabilities over seeds
    key = ["config", "split", "study_id", "level", "condition", "label"]
    df = df.groupby(key, as_index=False)[PCOLS].mean()
    configs = [c for c in CONFIG_ORDER if c in df.config.unique()] + \
              [c for c in df.config.unique() if c not in CONFIG_ORDER]
    meta = pd.read_csv(a.meta)
    meta["vendor"] = meta.manufacturer.fillna("Unknown").astype(str).str.split().str[0].str.upper().replace({"": "UNKNOWN"})
    fs = meta.field_strength
    meta["field"] = np.where(fs.isna(), "Unknown", np.where(fs < 2, "≤1.5 T", "≥3 T"))
    df = df.merge(meta[["study_id", "vendor", "field"]], on="study_id", how="left")
    ref = "all" if "all" in configs else configs[-1]
    print(f"Configs: {configs}; seeds averaged; reference = {ref}")

    test = {c: df[(df.config == c) & (df.split == "test")].sort_values(["study_id", "level", "condition"]).reset_index(drop=True)
            for c in configs}
    cal = {c: df[(df.config == c) & (df.split == "cal")].reset_index(drop=True) for c in configs}
    # all configs share the same test rows -> one bootstrap plan
    boot = ClusterBoot(test[ref].study_id.values, a.boot)

    # ---------- Table 1 + 2: ablation & paired differences
    t1, t2 = [], []
    for cond in CONDITIONS + ["ALL"]:
        sel = {c: (np.ones(len(test[c]), bool) if cond == "ALL" else (test[c].condition == cond).values) for c in configs}
        for c in configs:
            d = test[c][sel[c]].reset_index(drop=True)
            P, y = d[PCOLS].values, d.label.values
            est = metrics(P, y)
            bs = ClusterBoot(d.study_id.values, a.boot)
            reps = [metrics(P[i], y[i]) for i in bs]
            row = {"config": CONFIG_LABEL.get(c, c), "condition": COND_SHORT[cond], "n_rows": len(d),
                   "n_severe": int((y == 2).sum())}
            for m, v in est.items():
                lo, hi = ci([r[m] for r in reps]); row[m] = fmt(v, lo, hi)
                row[m + "_est"] = v
            t1.append(row)
            if c != ref:
                dr = test[ref][sel[ref]].reset_index(drop=True)
                Pr = dr[PCOLS].values
                diffs = {m: [] for m in ["weighted_logloss", "auc_severe"]}
                for i in bs:
                    mc, mr = metrics(P[i], y[i]), metrics(Pr[i], y[i])
                    for m in diffs:
                        diffs[m].append(mc[m] - mr[m])
                e_c, e_r = metrics(P, y), metrics(Pr, y)
                r2 = {"config": CONFIG_LABEL.get(c, c), "vs": CONFIG_LABEL.get(ref, ref), "condition": COND_SHORT[cond]}
                for m in diffs:
                    lo, hi = ci(diffs[m]); r2[f"delta_{m}"] = fmt(e_c[m] - e_r[m], lo, hi)
                    r2[f"delta_{m}_excludes_0"] = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
                t2.append(r2)
    t1 = pd.DataFrame(t1); t1.to_csv(os.path.join(a.out, "table1_sequence_ablation.csv"), index=False)
    pd.DataFrame(t2).to_csv(os.path.join(a.out, "table2_paired_vs_all.csv"), index=False)
    print("Table 1/2 written")

    # ---------- Table 3: patient-level triage (any severe finding at any of 25 locations)
    t3 = []
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for c in configs:
        def patient_level(d):
            g = d.groupby("study_id").agg(score=("p_severe", "max"), y=("label", lambda s: int((s == 2).any())))
            return g.score.values, g.y.values, g.index.values
        s_cal, y_cal, _ = patient_level(cal[c])
        s_te, y_te, ids = patient_level(test[c])
        neg = np.sort(s_cal[y_cal == 0])
        thr = float(np.quantile(neg, a.spec)) if len(neg) else 0.5     # threshold fixed on calibration set
        def tri(s, y):
            pred = s > thr
            tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
            tn, fp = (~pred & (y == 0)).sum(), (pred & (y == 0)).sum()
            return {"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
                    "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
                    "flagged_fraction": pred.mean(), "auc": auc(y, s)}
        est = tri(s_te, y_te)
        rng = np.random.default_rng(1)
        reps = [tri(s_te[i], y_te[i]) for i in (rng.integers(0, len(y_te), len(y_te)) for _ in range(a.boot))]
        row = {"config": CONFIG_LABEL.get(c, c), "n_patients": len(y_te), "n_any_severe": int(y_te.sum()),
               "threshold": round(thr, 4)}
        for m, v in est.items():
            lo, hi = ci([r[m] for r in reps]); row[m] = fmt(v, lo, hi)
        t3.append(row)
        if 0 < y_te.sum() < len(y_te):
            fpr, tpr, _ = roc_curve(y_te, s_te)
            ax.plot(fpr, tpr, label=f"{CONFIG_LABEL.get(c, c)} (AUC {est['auc']:.2f})")
    ax.plot([0, 1], [0, 1], ls=":", c="grey"); ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
    ax.set_title("Patient-level triage: any severe stenosis", fontsize=10); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig2_triage_roc.png"), dpi=300); plt.close(fig)
    pd.DataFrame(t3).to_csv(os.path.join(a.out, "table3_triage.csv"), index=False)
    print("Table 3 written")

    # ---------- Table 4: calibration + conformal prediction
    t4 = []
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for c in configs:
        Pc, yc = cal[c][PCOLS].values, cal[c].label.values
        Pt, yt = test[c][PCOLS].values, test[c].label.values
        T = fit_temperature(Pc, yc)
        Pt_T = apply_temperature(Pt, T)
        sets = conformal(apply_temperature(Pc, T), yc, Pt_T, a.alpha)
        cover = sets[np.arange(len(yt)), yt]
        row = {"config": CONFIG_LABEL.get(c, c), "temperature": round(T, 3),
               "ece_severe_raw": round(ece(Pt[:, 2], (yt == 2).astype(float)), 4),
               "ece_severe_scaled": round(ece(Pt_T[:, 2], (yt == 2).astype(float)), 4),
               "weighted_logloss_raw": round(wlogloss(Pt, yt), 4),
               "weighted_logloss_scaled": round(wlogloss(Pt_T, yt), 4),
               f"conformal_target_coverage": 1 - a.alpha,
               "conformal_coverage_all": round(cover.mean(), 4),
               "conformal_mean_set_size": round(sets.sum(1).mean(), 3),
               "conformal_coverage_true_severe": round(cover[yt == 2].mean(), 4) if (yt == 2).any() else np.nan}
        for cond in CONDITIONS:
            m = (test[c].condition == cond).values
            row[f"coverage_{COND_SHORT[cond]}"] = round(cover[m].mean(), 4)
        t4.append(row)
        for ax, P, title in [(axes[0], Pt, "Before temperature scaling"), (axes[1], Pt_T, "After")]:
            p, yb = P[:, 2], (yt == 2).astype(float)
            edges = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
            xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
            ys = [yb[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
            ax.plot(xs, ys, marker="o", ms=3, label=CONFIG_LABEL.get(c, c)); ax.set_title(title, fontsize=10)
    for ax in axes:
        ax.plot([0, 1], [0, 1], ls=":", c="grey"); ax.set_xlabel("Predicted P(severe)")
    axes[0].set_ylabel("Observed fraction severe"); axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig3_reliability.png"), dpi=300); plt.close(fig)
    pd.DataFrame(t4).to_csv(os.path.join(a.out, "table4_calibration_conformal.csv"), index=False)
    print("Table 4 written")

    # ---------- Table 5: subgroups (vendor, field strength)
    t5 = []
    for c in configs:
        d = test[c]
        for var in ["vendor", "field"]:
            for g, dg in d.groupby(var):
                if dg.study_id.nunique() < 10:
                    continue
                P, y = dg[PCOLS].values, dg.label.values
                est = metrics(P, y)
                reps = [metrics(P[i], y[i]) for i in ClusterBoot(dg.study_id.values, a.boot)]
                row = {"config": CONFIG_LABEL.get(c, c), "variable": var, "group": g,
                       "n_patients": dg.study_id.nunique(), "n_severe": int((y == 2).sum())}
                for m in ["weighted_logloss", "auc_severe", "qwk"]:
                    lo, hi = ci([r[m] for r in reps]); row[m] = fmt(est[m], lo, hi); row[m + "_est"] = est[m]
                    row[m + "_lo"], row[m + "_hi"] = lo, hi
                t5.append(row)
    t5 = pd.DataFrame(t5); t5.to_csv(os.path.join(a.out, "table5_subgroups.csv"), index=False)
    print("Table 5 written")

    # ---------- Table 6: attention share per sequence
    att_files = glob.glob(os.path.join(a.preds, "attention_*.csv"))
    if att_files:
        rows = []
        for f in att_files:
            name = os.path.basename(f)[len("attention_"):-4]
            cfg = name.rsplit("_seed", 1)[0]
            t = pd.read_csv(f, index_col=0); t["config"] = cfg; t["condition"] = t.index
            rows.append(t)
        att = pd.concat(rows).groupby(["config", "condition"]).mean().reset_index()
        att.to_csv(os.path.join(a.out, "table6_attention.csv"), index=False)

    # ---------- Figure 1: ablation (weighted log loss, lower is better; AUC severe)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    conds = CONDITIONS + ["ALL"]
    width = 0.8 / len(configs)
    for k, c in enumerate(configs):
        sub = t1[t1.config == CONFIG_LABEL.get(c, c)].set_index("condition").loc[[COND_SHORT[x] for x in conds]]
        for ax, m in zip(axes, ["weighted_logloss", "auc_severe"]):
            est = sub[m + "_est"].values
            lohi = np.array([[float(s.split("(")[1].split("–")[0]), float(s.split("–")[1].rstrip(")"))]
                             if "(" in s and "nan" not in s else [np.nan, np.nan] for s in sub[m]])
            xs = np.arange(len(conds)) + (k - (len(configs) - 1) / 2) * width
            ax.bar(xs, est, width, label=CONFIG_LABEL.get(c, c))
            ax.errorbar(xs, est, yerr=[est - lohi[:, 0], lohi[:, 1] - est], fmt="none", ecolor="black", lw=0.7, capsize=1.5)
    for ax, t in zip(axes, ["Weighted log loss (lower is better)", "AUC for severe (higher is better)"]):
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([COND_SHORT[x] for x in conds], rotation=30, ha="right", fontsize=8)
        ax.set_title(t, fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(0.5, 1.0); axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig1_ablation.png"), dpi=300); plt.close(fig)

    # ---------- Figure 4: subgroups (reference config)
    if len(t5):
        s = t5[t5.config == CONFIG_LABEL.get(ref, ref)].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(5, 0.4 * len(s) + 1))
        yy = np.arange(len(s))[::-1]
        ax.errorbar(s.auc_severe_est, yy, xerr=[s.auc_severe_est - s.auc_severe_lo, s.auc_severe_hi - s.auc_severe_est],
                    fmt="o", ms=4, c="black", capsize=2)
        ax.set_yticks(yy); ax.set_yticklabels([f"{v}: {g} (n={n})" for v, g, n in zip(s.variable, s.group, s.n_patients)], fontsize=8)
        ax.set_xlabel("AUC for severe (95% CI)"); ax.set_title(f"Subgroups — {CONFIG_LABEL.get(ref, ref)}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig4_subgroups.png"), dpi=300); plt.close(fig)

    print(f"\nDone. Results in: {os.path.abspath(a.out)}")
    show = t1[t1.condition == "All conditions"][["config", "weighted_logloss", "auc_severe", "qwk"]]
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
