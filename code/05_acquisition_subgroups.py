"""
Step 5 - Robustness by acquisition settings (run on your Mac; CPU only, a few minutes)

The public Kaggle/MIRA DICOMs have scanner vendor, field strength, age and sex removed,
so robustness is assessed with the acquisition parameters that remain in the headers.
Per patient we use the Sagittal T2/STIR series:
  * slice thickness  (<4 mm, 4 mm, >4 mm)
  * in-plane pixel spacing (<=0.50 mm, 0.51-0.75 mm, >0.75 mm)

Usage:
    python3 05_acquisition_subgroups.py --preds kaggle_out --acq kaggle_out/acq_meta.csv --out results

Writes:
  table8_acquisition_subgroups.csv   per config x variable x group: weighted log loss, AUC severe, QWK (95% CI)
  table9_acquisition_differences.csv each group minus the reference group (4 mm; 0.51-0.75 mm), 95% CI
  fig5_acquisition_subgroups.png     forest plot of AUC (severe) and weighted log loss
"""
import os, sys, glob, argparse, importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
for name in ("03_evaluate.py", "eval03.py"):
    p = os.path.join(here, name)
    if os.path.exists(p):
        spec = importlib.util.spec_from_file_location("ev", p); ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev); break
else:
    sys.exit("Put this script next to 03_evaluate.py")

METRICS = ["weighted_logloss", "auc_severe", "qwk"]
REF = {"slice_thickness": "4 mm", "pixel_spacing": "0.51–0.75 mm"}
ORDER = {"slice_thickness": ["<4 mm", "4 mm", ">4 mm"],
         "pixel_spacing": ["≤0.50 mm", "0.51–0.75 mm", ">0.75 mm"]}
LABEL = {"slice_thickness": "Sag T2 slice thickness", "pixel_spacing": "Sag T2 in-plane pixel spacing"}


def study_groups(acq):
    s = acq[acq.series_description.str.startswith("Sagittal T2")].sort_values(["study_id", "series_id"])
    s = s.groupby("study_id").first()
    st = s.slice_thickness
    ps = s.pixel_spacing
    g = pd.DataFrame(index=s.index)
    g["slice_thickness"] = np.select([st < 3.95, st <= 4.05], ["<4 mm", "4 mm"], ">4 mm")
    g.loc[st.isna(), "slice_thickness"] = np.nan
    g["pixel_spacing"] = np.select([ps <= 0.505, ps <= 0.755], ["≤0.50 mm", "0.51–0.75 mm"], ">0.75 mm")
    g.loc[ps.isna(), "pixel_spacing"] = np.nan
    return g.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--acq", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.preds, "preds_*.csv")))], ignore_index=True)
    df = df[(df.label >= 0) & (df.split == "test")]
    key = ["config", "split", "study_id", "level", "condition", "label"]
    df = df.groupby(key, as_index=False)[ev.PCOLS].mean()
    groups = study_groups(pd.read_csv(a.acq))
    df = df.merge(groups, on="study_id", how="left")
    configs = [c for c in ev.CONFIG_ORDER if c in df.config.unique()]

    rows, diffs, reps_store = [], [], {}
    for c in configs:
        d = df[df.config == c]
        for var in ORDER:
            for g in ORDER[var]:
                dg = d[d[var] == g].reset_index(drop=True)
                if dg.study_id.nunique() < 10:
                    continue
                P, y = dg[ev.PCOLS].values, dg.label.values
                est = ev.metrics(P, y)
                reps = [ev.metrics(P[i], y[i]) for i in ev.ClusterBoot(dg.study_id.values, a.boot)]
                reps_store[(c, var, g)] = (est, reps)
                row = {"config": ev.CONFIG_LABEL[c], "variable": LABEL[var], "group": g,
                       "n_patients": dg.study_id.nunique(), "n_severe_locations": int((y == 2).sum())}
                for m in METRICS:
                    lo, hi = ev.ci([r[m] for r in reps])
                    row[m] = ev.fmt(est[m], lo, hi); row[m + "_est"], row[m + "_lo"], row[m + "_hi"] = est[m], lo, hi
                rows.append(row)
            # differences vs reference group (independent patients -> independent bootstraps)
            if (c, var, REF[var]) not in reps_store:
                continue
            er, rr = reps_store[(c, var, REF[var])]
            for g in ORDER[var]:
                if g == REF[var] or (c, var, g) not in reps_store:
                    continue
                eg, rg = reps_store[(c, var, g)]
                r2 = {"config": ev.CONFIG_LABEL[c], "variable": LABEL[var], "group": g, "vs": REF[var]}
                for m in ["weighted_logloss", "auc_severe"]:
                    dd = [x[m] - z[m] for x, z in zip(rg, rr)]
                    lo, hi = ev.ci(dd)
                    r2[f"delta_{m}"] = ev.fmt(eg[m] - er[m], lo, hi)
                    r2[f"delta_{m}_excludes_0"] = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
                diffs.append(r2)

    t8 = pd.DataFrame(rows); t8.to_csv(os.path.join(a.out, "table8_acquisition_subgroups.csv"), index=False)
    pd.DataFrame(diffs).to_csv(os.path.join(a.out, "table9_acquisition_differences.csv"), index=False)

    # forest plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
    labels, ypos = [], 0
    ticks = []
    for var in ORDER:
        for g in ORDER[var]:
            sub = t8[(t8.variable == LABEL[var]) & (t8.group == g)]
            if sub.empty:
                continue
            n = int(sub.n_patients.iloc[0])
            for k, c in enumerate(configs):
                r = sub[sub.config == ev.CONFIG_LABEL[c]]
                if r.empty:
                    continue
                yy = ypos + k * 0.18
                for ax, m in zip(axes, ["auc_severe", "weighted_logloss"]):
                    e, lo, hi = r[m + "_est"].iloc[0], r[m + "_lo"].iloc[0], r[m + "_hi"].iloc[0]
                    ax.errorbar(e, yy, xerr=[[e - lo], [hi - e]], fmt="o", ms=3.5, color=f"C{k}", lw=1,
                                label=ev.CONFIG_LABEL[c] if (ypos == 0) else None)
            ticks.append(ypos + 0.27); labels.append(f"{LABEL[var].replace('Sag T2 ', '')}: {g} (n={n})")
            ypos += 1
        ypos += 0.5
    axes[0].set_yticks(ticks); axes[0].set_yticklabels(labels); axes[0].invert_yaxis()
    axes[0].set_xlabel("AUC, severe (higher is better)"); axes[1].set_xlabel("Weighted log loss (lower is better)")
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", lw=0.3)
    fig.suptitle("Performance by acquisition settings (test set, 95% patient-level bootstrap CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig5_acquisition_subgroups.png"), dpi=300)

    print(t8[["config", "variable", "group", "n_patients", "n_severe_locations"] + METRICS].to_string(index=False))
    print(pd.DataFrame(diffs).to_string(index=False))


if __name__ == "__main__":
    main()
