"""Turn results/*.csv into LaTeX tables (matching the paper) and figures."""
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = [("cleveland", "UCI Cleveland"), ("framingham", "Framingham"), ("brfss", "CDC BRFSS")]
MODELS = [("lr", "Logistic Reg."), ("svm", "SVM"), ("rf", "Random Forest"), ("xgb", "XGBoost"),
          ("lgbm", "LightGBM"), ("voting", "Soft voting"), ("stacking", "Stacking (proposed)")]
SINGLES = ["lr", "svm", "rf", "xgb", "lgbm"]
A = 0.05


def _read(res, ds, kind):
    p = Path(res) / f"{ds}_{kind}.csv"
    return pd.read_csv(p) if p.exists() else None


def ms(s, scale=1.0, nd=3):
    s = pd.Series(s).dropna() * scale
    if s.empty:
        return "--"
    return f"{s.mean():.{nd}f}$\\pm${(s.std(ddof=1) if len(s) > 1 else 0.0):.{nd}f}"


def mean(s, scale=1.0, nd=3):
    s = pd.Series(s).dropna() * scale
    return "--" if s.empty else f"{s.mean():.{nd}f}"


def _table(caption, label, cols, header, body):
    return ("\\begin{table}[htbp]\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\n"
            "{\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
            f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep\\fill}}{cols}@{{}}}}\n"
            "\\toprule\n" + header + "\\midrule\n" + body + "\\botrule\n"
            "\\end{tabular*}}\n\\end{table}\n")


def _block(name, rows):
    """multirow block: first row carries the dataset name."""
    out = []
    for i, r in enumerate(rows):
        first = f"\\multirow{{{len(rows)}}}{{*}}{{{name}}}" if i == 0 else ""
        out.append(f"{first} & " + " & ".join(r) + " \\\\\n")
    return "".join(out)


def _join(blocks):
    return "\\midrule\n".join(b for b in blocks if b)


def tab_baseline(res):
    blocks = []
    for ds, name in DATASETS:
        d = _read(res, ds, "predictive")
        if d is None:
            continue
        rows = []
        for m, mn in MODELS:
            g = d[d.model == m]
            if len(g):
                rows.append([mn] + [ms(g[c]) for c in ("acc", "f1", "auc", "ece")])
        blocks.append(_block(name, rows))
    return _table("Predictive performance and calibration across datasets "
                  "(mean $\\pm$ std over seeds)", "tab:baseline", "llcccc",
                  "Dataset & Model & Acc. & F1 & AUC & ECE \\\\\n", _join(blocks))


def tab_conformal(res):
    blocks = []
    for ds, name in DATASETS:
        d = _read(res, ds, "conformal")
        if d is None:
            continue
        rows = []
        for a in (0.05, 0.10):
            g = d[(d.model == "stacking") & (d.variant == "marginal") & np.isclose(d.alpha, a)]
            gain = mean(g.sel_gain, nd=3)
            rows.append([f"{a:.2f}", f"{1 - a:.2f}", ms(g.coverage), mean(g.set_size, nd=2),
                         mean(g.defer_rate, 100, 1),
                         f"{mean(g.sel_acc)} ({'+' if gain[0] != '-' and gain != '--' else ''}{gain})"])
        blocks.append(_block(name, rows))
    return _table("Conformal prediction results for the stacking ensemble "
                  "(mean over seeds)", "tab:conformal", "lcccccc",
                  "Dataset & $\\alpha$ & Target & Cov. & Set size & Defer\\% & "
                  "Sel.\\ acc.\\ ($\\Delta_{\\text{acc}}$) \\\\\n", _join(blocks))


def tab_uncertainty(res):
    names = [("platt", "Platt scaling"), ("isotonic", "Isotonic reg."),
             ("disagreement", "Disagreement ($\\sigma_K$)"), ("icp", "Stacking + ICP")]
    blocks = []
    for ds, name in DATASETS:
        d = _read(res, ds, "uq")
        if d is None:
            continue
        d = d[np.isclose(d.alpha, A)]
        rows = []
        for m, mn in names:
            g = d[d.method == m]
            cov = "n/a" if m == "disagreement" else mean(g.coverage)
            rows.append([mn, cov, mean(g.defer_rate, 100, 1), mean(g.sel_acc_matched),
                         mean(g.aurc, nd=4)])
        blocks.append(_block(name, rows))
    return _table("Uncertainty and deferral comparison ($\\alpha=0.05$, selective accuracy at "
                  "matched deferral rate)", "tab:uncertainty_cmp", "llcccc",
                  "Dataset & Method & Cov.\\ (nom.) & Defer\\% & Sel.\\ acc.\\ (matched) & "
                  "AURC \\\\\n", _join(blocks))


def tab_subgroup(res):
    rows = []
    for ds, name in DATASETS:
        c, s = _read(res, ds, "conformal"), _read(res, ds, "subgroup")
        if c is None:
            continue
        st = c[(c.model == "stacking") & np.isclose(c.alpha, A)]
        mg, mo = st[st.variant == "marginal"], st[st.variant == "mondrian"]
        sg = s[(s.variant == "marginal") & np.isclose(s.alpha, A)] if s is not None else None

        def pair(a, b):
            if sg is None:
                return "-- / --"
            return f"{mean(sg[sg.group == a].coverage, nd=2)} / {mean(sg[sg.group == b].coverage, nd=2)}"
        rows.append([name, mean(mg.cov_y0, nd=2), mean(mg.cov_y1, nd=2), mean(mo.cov_y1, nd=2),
                     pair("female", "male"), pair("age_lt", "age_ge"),
                     mean(mo.defer_rate, 100, 1)])
    body = "".join(" & ".join(r) + " \\\\\n" for r in rows)
    header = ("& \\multicolumn{3}{c}{Class coverage} & \\multicolumn{2}{c}{Subgroup coverage} & \\\\\n"
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
              "Dataset & $y=0$ & $y=1$ & Mond.\\ $y=1$ & F / M & $<55$ / $\\ge 55$ & M.\\ Defer\\% \\\\\n")
    return _table("Per-class and demographic subgroup coverage at $\\alpha=0.05$ (target $0.95$)",
                  "tab:subgroup", "lcccccc", header, body)


def tab_shift(res):
    p = Path(res) / "shift.csv"
    d = pd.read_csv(p) if p.exists() else None
    nm = {"cleveland": "UCI", "framingham": "Framingham", "brfss": "BRFSS"}
    pairs = {"clinical": [("cleveland", "framingham"), ("framingham", "cleveland")],
             "population": [("framingham", "brfss"), ("brfss", "framingham")]}
    blocks = []
    for schema, label in (("clinical", "Clinical (5)"), ("population", "Population (7)")):
        rows = []
        for src, tgt in pairs[schema]:
            g = (d[(d.schema == schema) & (d.source == src) & (d.target == tgt)
                   & np.isclose(d.alpha, A)] if d is not None else None)
            name = f"{nm[src]} $\\rightarrow$ {nm[tgt]}"
            if g is None or g.empty:
                rows.append([name, "--", "--", "--", "--"])
            else:
                rows.append([name, mean(g.auc_tgt), ms(g.cov_tgt), mean(g.size_tgt, nd=2),
                             mean(g.defer_tgt, 100, 1)])
        blocks.append(_block(label, rows))
    return _table("Cross-dataset transfer under distribution shift ($\\alpha=0.05$, target $0.95$)",
                  "tab:shift", "llcccc",
                  "Schema & Source $\\rightarrow$ Target & AUC & Cov. & Set size & Defer\\% \\\\\n",
                  _join(blocks))


def tab_ablation(res):
    blocks = []
    for ds, name in DATASETS:
        pr, cf = _read(res, ds, "predictive"), _read(res, ds, "conformal")
        if pr is None or cf is None:
            continue
        best = pr[pr.model.isin(SINGLES)].groupby("model").auc.mean().idxmax()

        def row(label, model, icp):
            p = pr[pr.model == model]
            r = [label, mean(p.auc), mean(p.ece)]
            if icp:
                c = cf[(cf.model == model) & (cf.variant == "marginal") & np.isclose(cf.alpha, A)]
                r += [mean(c.coverage), mean(c.set_size, nd=2)]
            else:
                r += ["n/a", "n/a"]
            return r
        rows = [row(f"Best single ({best}), no ICP", best, False),
                row("Best single + ICP", best, True), row("Soft voting + ICP", "voting", True),
                row("Stacking, no ICP", "stacking", False), row("Stacking + ICP", "stacking", True)]
        blocks.append(_block(name, rows))
    return _table("Ablation study across datasets ($\\alpha=0.05$)", "tab:ablation", "llcccc",
                  "Dataset & Configuration & AUC & ECE & Cov. & Set size \\\\\n", _join(blocks))


def build_tables(res, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fns = dict(baseline=tab_baseline, conformal=tab_conformal, uncertainty=tab_uncertainty,
               subgroup=tab_subgroup, shift=tab_shift, ablation=tab_ablation)
    for k, fn in fns.items():
        (out / f"tab_{k}.tex").write_text(fn(res))
    return sorted(out.glob("tab_*.tex"))


def build_figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    made = []

    sweeps = {ds: _read(res, ds, "sweep") for ds, _ in DATASETS}
    sweeps = {k: v for k, v in sweeps.items() if v is not None}
    if sweeps:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        for (ds, name) in DATASETS:
            if ds not in sweeps:
                continue
            for variant, ls in (("marginal", "-"), ("mondrian", "--")):
                g = sweeps[ds][sweeps[ds].variant == variant].groupby("alpha").mean(numeric_only=True)
                ax.plot(g.defer_rate * 100, g.sel_acc, ls, marker="o", ms=3.5,
                        label=f"{name} ({variant})")
        ax.set_xlabel("Deferral rate (%)")
        ax.set_ylabel("Accuracy on decided cases")
        ax.set_title("Selective accuracy vs. deferral (alpha 0.01 to 0.20)", fontsize=9)
        ax.grid(alpha=.3)
        ax.legend(fontsize=6.5)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_deferral_curve.{ext}", dpi=200)
        plt.close(fig)
        made.append("fig_deferral_curve")

        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        ax.plot([0.75, 1], [0.75, 1], "k:", label="ideal")
        for (ds, name) in DATASETS:
            if ds not in sweeps:
                continue
            for variant, mk in (("marginal", "o"), ("mondrian", "s")):
                g = sweeps[ds][sweeps[ds].variant == variant].groupby("alpha").mean(numeric_only=True)
                ax.plot(1 - g.index, g.coverage, mk + "-", ms=3.5, label=f"{name} ({variant})")
        ax.set_xlabel("Target coverage (1 - alpha)")
        ax.set_ylabel("Empirical coverage")
        ax.grid(alpha=.3)
        ax.legend(fontsize=6.5)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_coverage.{ext}", dpi=200)
        plt.close(fig)
        made.append("fig_coverage")

    for ds, name in DATASETS + [("synthetic", "Synthetic (test only)")]:
        s = _read(res, ds, "shap")
        if s is None:
            continue
        g = s.groupby("feature").importance.mean().sort_values().tail(10)
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        ax.barh(g.index, g.values, color="#2a7ab0")
        ax.set_xlabel("Consensus mean |SHAP| (normalised)")
        ax.set_title(f"{name}: top features", fontsize=9)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_shap_{ds}.{ext}", dpi=200)
        plt.close(fig)
        made.append(f"fig_shap_{ds}")
    return made
