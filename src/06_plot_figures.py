"""Render manuscript figures from the locked temporal validation outputs."""

import argparse
import json
import re
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


ingest = import_module("01_ingest_clean")
tab = import_module("03_train_tabular")
ROOT = ingest.ROOT
DATA = ROOT / "data/processed"
TABLES = tab.VALIDATION_OUTPUT / "tables"
FIGURES = tab.VALIDATION_OUTPUT / "figures"
MODELS = tab.RUN
EXPLANATIONS = MODELS
ID = ingest.ID
WIDTH_MM = 170
INK, MUTED, RULE, GRID = "#213340", "#526475", "#9EACB2", "#E2E8EB"
TEAL, NAVY, RUST, PURPLE = "#165B71", "#3D5A9A", "#8C402C", "#674979"
MODELS_STYLES = {
    "XGBoost": (NAVY, "--", "s"),
    "Text-BioClinicalBERT": (RUST, (0, (1.2, 1.7)), "^"),
    "Fusion-B": (PURPLE, (0, (5, 1.5, 1.2, 1.5)), "D"),
    "Fusion-A": (TEAL, "-", "o"),
}
MODEL_ORDER = ["XGBoost", "Text-BioClinicalBERT", "Fusion-A", "Fusion-B"]
FEATURE_LABELS = {"Diagnosis": "Primary diagnosis", "ClinicalBERT embedding": "ClinicalBERT embedding",
                  "Body_Part": "Primary body part", "Age_Years": "Age", "Sport": "Sport", "Month": "Treatment month",
                  "Sex": "Recorded sex", "Location": "Injury location"}
CASE_ORDER = ("typical_severe", "typical_discharged")


def figure(height_mm):
    return plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4), facecolor="white")


def panel(ax, letter, title):
    return ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", fontsize=9, pad=7)


def check_text_margins(fig, labels, points=9):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inset = renderer.points_to_pixels(points)
    for label in labels:
        bounds = label.get_window_extent(renderer)
        if bounds.x0 < inset or bounds.x1 > fig.bbox.x1 - inset:
            raise ValueError(f"Insufficient figure margin for {label.get_text()!r} (text bounds {bounds.x0:.1f}–{bounds.x1:.1f}, canvas {fig.bbox.x1:.1f}, inset {inset:.1f})")


def chart(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.52)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, pad=2.4)


def legend(ax, *args, **kwargs):
    return ax.legend(*args, frameon=False, fontsize=6.5, borderaxespad=0.4, handlelength=2, **kwargs)


def model_key(name):
    color, style, _ = MODELS_STYLES[name]
    return Line2D([], [], color=color, linestyle=style, lw=1.7 if name == "Fusion-A" else 1.15, label=name)


def arrow(ax, start, end, *, color=RULE, head=True):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>" if head else "-", mutation_scale=8,
                                linewidth=0.9, color=color, shrinkA=0, shrinkB=0, zorder=1))


def node(ax, x, y, w, h, lines, color=TEAL, fill="#F1F7F8", secondary_font=7.35):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                linewidth=0.85, edgecolor=color, facecolor=fill, zorder=2))
    lines = list(lines)
    for i, line in enumerate(lines):
        ax.text(x, y + (len(lines)-1-2*i)*h*0.155, line, ha="center", va="center", zorder=3,
                fontsize=8 if i == 0 else secondary_font, weight="bold" if i == 0 else "normal", color=INK)


def diagram(ax, letter, title):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    panel(ax, letter, title)


def workflow():
    audit = pd.read_csv(ROOT / "docs/g1_ingestion_audit.csv")
    totals = audit.sum(numeric_only=True)
    raw, matched, eligible, excluded = (int(totals[key]) for key in ("raw_n", "product_match_n", "eligible_n", "excluded_6_n"))
    dev = int(audit.loc[audit.year.le(2022), "eligible_n"].sum())
    ext = int(audit.loc[audit.year.ge(2023), "eligible_n"].sum())
    observed = [len(pd.read_parquet(DATA / f"neiss_{suffix}.parquet", columns=[ID]))
                for suffix in ("development", "external_validation")]
    if sorted(audit.year.tolist()) != list(ingest.YEARS) or matched - excluded != eligible or observed != [dev, ext] or dev + ext != eligible:
        raise ValueError("Ingestion audit and processed counts disagree")

    fig = figure(147)
    ax = fig.add_axes((0.034, 0.60, 0.932, 0.34))
    diagram(ax, "A", "Cohort selection")
    node(ax, .108, .68, .195, .29, ["NEISS visits", "2016–2025", f"n = {raw:,}"])
    node(ax, .354, .68, .205, .29, ["Target sports", "Any product slot", f"n = {matched:,}"])
    node(ax, .607, .68, .211, .29, ["Eligible cohort", "Dispositions 1, 2, 4, 5, 8", f"n = {eligible:,}"], secondary_font=6.5)
    node(ax, .875, .80, .225, .255, ["Development", "2016–2022", f"n = {dev:,}"], NAVY, "#F0F3FA")
    node(ax, .875, .42, .225, .255, ["Temporal evaluation", "2023–2025", f"n = {ext:,}"], PURPLE, "#F4EFF6")
    node(ax, .354, .225, .228, .23, [f"Excluded  n = {excluded:,}", "Left / AMA (code 6)"], RUST, "#F9F1EE")
    for start, end in [((.212, .68), (.245, .68)), ((.465, .68), (.504, .68)), ((.354, .53), (.354, .351))]:
        arrow(ax, start, end)
    arrow(ax, (.709, .68), (.738, .68), head=False)
    arrow(ax, (.738, .42), (.738, .80), head=False)
    arrow(ax, (.738, .80), (.755, .80))
    arrow(ax, (.738, .42), (.755, .42))

    ax = fig.add_axes((0.034, 0.06, 0.932, 0.48))
    diagram(ax, "B", "Leakage scrubbing and model architecture")
    node(ax, .159, .897, .27, .14, ["Structured predictors", "Demographics, sport, ED data"], NAVY, "#F0F3FA")
    node(ax, .671, .897, .57, .14, ["Clinical narrative", "NEISS free-text injury account"])
    node(ax, .159, .674, .27, .15, ["Encode and impute", "Fit within development folds"], NAVY, "#F0F3FA")
    node(ax, .671, .674, .57, .15, ["Leakage scrubbing", "Remove disposition and downstream care cues"])
    node(ax, .504, .435, .265, .15, ["Frozen ClinicalBERT", "Mean pooling + fold-fit PCA"])
    node(ax, .839, .435, .265, .15, ["Text mechanisms", "Six rule-derived features"], PURPLE, "#F4EFF6")
    node(ax, .504, .195, .265, .151, ["Fusion-A", "Embeddings + structured", "LightGBM"])
    node(ax, .839, .195, .265, .151, ["Fusion-B", "Mechanisms + structured", "CatBoost"], PURPLE, "#F4EFF6")
    node(ax, .159, .435, .27, .15, ["Tabular-only", "Five estimators"], NAVY, "#F0F3FA")
    node(ax, .159, .195, .27, .15, ["Text-BioClinicalBERT", "ClinicalBERT last-block tuning"], RUST, "#F9F1EE")
    for x in (.159, .671):
        arrow(ax, (x, .82), (x, .759))
    # Feed cleaned text to the embedding, mechanism and text-only branches.
    arrow(ax, (.671, .592), (.671, .557), head=False)
    arrow(ax, (.504, .557), (.839, .557), head=False)
    for x in (.504, .839):
        arrow(ax, (x, .557), (x, .519))
        arrow(ax, (x, .352), (x, .278))
    arrow(ax, (.434, .591), (.335, .591), head=False, color=RUST)
    arrow(ax, (.335, .591), (.335, .195), head=False, color=RUST)
    arrow(ax, (.335, .195), (.302, .195), color=RUST)
    # The encoded structured branch feeds the tabular comparison and both fusions.
    arrow(ax, (.159, .592), (.159, .519), color=NAVY)
    arrow(ax, (.091, .592), (.091, .549), head=False, color=NAVY)
    arrow(ax, (.091, .549), (.015, .549), head=False, color=NAVY)
    arrow(ax, (.015, .549), (.015, .067), head=False, color=NAVY)
    arrow(ax, (.015, .067), (.839, .067), head=False, color=NAVY)
    for x in (.504, .839):
        arrow(ax, (x, .067), (x, .112), color=NAVY)
    note = fig.text(.5, .022, "Model fitting, Platt calibration and threshold selection used 2016–2022 data.\n"
                    "The 2023–2025 cohort was re-evaluated after the protocol was revised.",
                    fontsize=7.1, color=MUTED, ha="center", linespacing=1.25)
    check_text_margins(fig, [note])
    return fig


def discrimination():
    periods = {
        "development": pd.concat([pd.read_parquet(MODELS / f"{tag}_development_oof.parquet")
                                  for tag in ("tabular", "multimodal")], ignore_index=True),
        "external_validation": pd.read_parquet(MODELS / "external_predictions.parquet"),
    }
    stats = pd.read_csv(TABLES / "table2_model_performance.csv").set_index(["period", "model"])
    fig = figure(157)
    axes = fig.subplots(2, 2, gridspec_kw={"left": .10, "right": .947, "bottom": .185, "top": .94,
                                           "hspace": .47, "wspace": .36})
    rates = []
    headings = []
    for col, (period, predictions) in enumerate(periods.items()):
        predictions = predictions.loc[predictions.profile.eq("primary") & predictions.model.isin(MODEL_ORDER)]
        roc_ax, pr_ax = axes[:, col]
        period_label = ("Development (5-fold OOF)", "Temporal (2023–2025)")[col]
        headings.extend([panel(roc_ax, "AB"[col], f"{period_label} · ROC"),
                         panel(pr_ax, "CD"[col], f"{period_label} · PR")])
        roc_lines, pr_lines = {}, {}
        roc_ax.plot([0, 1], [0, 1], color=RULE, lw=.8, ls=":", zorder=0)
        y_reference = predictions.loc[predictions.model.eq(MODEL_ORDER[0])].set_index(ID)["outcome"].sort_index()
        if not y_reference.index.is_unique or len(y_reference) != (15259, 7808)[col]:
            raise ValueError(f"Unexpected evaluation cohort: {period}")
        folds = set(predictions.fold)
        if folds != ({1, 2, 3, 4, 5} if col == 0 else {0}):
            raise ValueError("Unexpected out-of-fold or temporal evaluation assignment")
        prevalence = float(y_reference.mean())
        rates.append(prevalence)
        pr_ax.axhline(prevalence, color=RULE, lw=.85, ls=":", zorder=0)

        for name, (color, style, _) in MODELS_STYLES.items():
            rows = predictions.loc[predictions.model.eq(name)].set_index(ID).sort_index()
            if not rows["outcome"].equals(y_reference):
                raise ValueError(f"Unpaired case rows for {period}/{name}")
            y, p = rows.outcome, rows.probability
            auroc, ap = roc_auc_score(y, p), average_precision_score(y, p)
            np.testing.assert_allclose((auroc, ap), stats.loc[(period, name), ["auroc", "auprc"]].to_numpy(dtype=float), atol=1e-10)
            fpr, tpr, _ = roc_curve(y, p)
            precision, recall, _ = precision_recall_curve(y, p)
            style_args = {"color": color, "linestyle": style, "lw": 1.7 if name == "Fusion-A" else 1.06}
            roc_lines[name], = roc_ax.plot(fpr, tpr, label=f"{name}  {auroc:.4f}", **style_args)
            pr_lines[name], = pr_ax.step(recall[::-1], precision[::-1], where="pre", label=f"{name}  {ap:.4f}", **style_args)
        for axis in (roc_ax, pr_ax):
            chart(axis)
            axis.set(xlim=(0, 1), ylim=(0, 1.015), xticks=np.arange(0, 1.01, .2), yticks=np.arange(0, 1.01, .2))
        roc_ax.set(xlabel="False-positive rate", ylabel="True-positive rate" if col == 0 else "")
        pr_ax.set(xlabel="Recall", ylabel="Precision" if col == 0 else "")
        legend(roc_ax, handles=[roc_lines[name] for name in MODEL_ORDER], loc="lower right", title="AUROC", title_fontsize=7)
        pr_ax.legend(handles=[pr_lines[name] for name in MODEL_ORDER], loc="lower left", bbox_to_anchor=(0, .043),
                     frameon=False, fontsize=6.15, borderaxespad=.35, handlelength=1.8, handletextpad=.55)
    primary = stats.loc[stats.comparison_role.eq("primary_external")].reset_index()
    if len(primary) != 1 or primary.iloc[0].model != "Fusion-A":
        raise ValueError("Primary comparison differs from the locked registry")
    result = primary.iloc[0]
    def contrast(label, suffix):
        low, high, p = [result[field + suffix] for field in ("auroc_delta_cluster_ci_low", "auroc_delta_cluster_ci_high", "auroc_delta_cluster_p")]
        return f"{label} · ΔAUROC {result['auc_delta' + suffix]:+.4f} (95% cluster CI {low:+.4f} to {high:+.4f}, p = {p:.3g})"
    fig.text(.10, .092, contrast(f"Fusion-A vs {result.reference_model}", ""), color=TEAL, fontsize=6.6, weight="bold")
    if result.reference_model != "LightGBM":
        fig.text(.10, .060, contrast("Matched LightGBM comparator", "_vs_lightgbm"), color=MUTED, fontsize=6.6)
    fig.text(.10, .025, f"PR legends report average precision. Baselines show prevalence ({rates[0]:.1%} / {rates[1]:.1%}).",
             color=MUTED, fontsize=7.1)
    check_text_margins(fig, [*headings, *fig.texts])
    return fig


def flexible_calibration(rows, psu):
    risk, y = rows.probability.to_numpy(), rows.outcome.to_numpy()
    eta = logit(np.clip(risk, 1e-7, 1 - 1e-7))
    knots = np.quantile(eta, [.05, .35, .65, .95])
    spline = CubicSpline(knots, np.eye(len(knots)), bc_type="natural")

    def basis(values):
        bounded = np.clip(values, knots[0], knots[-1])
        return spline(bounded) + (values - bounded)[:, None] * spline(bounded, 1)

    x = basis(eta)

    def objective(params):
        linear = x @ params
        err = expit(linear) - y
        return np.mean(np.logaddexp(0., linear) - y * linear), x.T @ err / len(y)

    fit = minimize(objective, knots, jac=True, method="BFGS", options={"gtol": 1e-10})
    if not fit.success and np.max(np.abs(fit.jac)) > 1e-7:
        raise RuntimeError("Flexible calibration fit failed")
    fitted = expit(x @ fit.x)
    info = x.T @ (x * (fitted * (1 - fitted))[:, None])
    score = pd.DataFrame(x * (y - fitted)[:, None]).groupby(psu).sum().to_numpy()
    inverse = np.linalg.inv(info)
    covariance = inverse @ (score.T @ score) @ inverse * len(score) / (len(score) - 1)
    ordered = np.sort(eta)
    grid = np.linspace(ordered[49], ordered[-50], 250)
    design = basis(grid)
    linear = design @ fit.x
    se = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", design, covariance, design)))
    return expit(grid), expit(linear), expit(linear - 1.96 * se), expit(linear + 1.96 * se)


def calibration_dca():
    bins = pd.read_csv(FIGURES / "g2_calibration_curve.csv")
    bins = bins.loc[bins.period.eq("external_validation") & bins.model.isin(MODEL_ORDER)]
    dca = pd.read_csv(FIGURES / "g2_dca.csv")
    dca = dca.loc[dca.period.eq("external_validation") & dca.model.isin(MODEL_ORDER)]
    stats = pd.read_csv(TABLES / "table2_model_performance.csv").set_index(["period", "model"])
    predictions = pd.read_parquet(MODELS / "external_predictions.parquet")
    predictions = predictions.loc[predictions.profile.eq("primary")]
    psu = pd.read_parquet(tab.EXT_PATH, columns=[ID, "PSU"]).set_index(ID)["PSU"]
    curves = {name: flexible_calibration(rows, psu.loc[rows[ID]].to_numpy())
              for name, rows in predictions.groupby("model") if name in MODEL_ORDER}
    fig = figure(180)
    axes = fig.subplots(2, 2, gridspec_kw={"left": .105, "right": .977, "bottom": .158, "top": .950,
                                           "hspace": .66, "wspace": .35})
    for col, limit in enumerate((1, .30)):
        ax = axes[0, col]
        panel(ax, "AB"[col], ("Temporal validation calibration", "Low-risk calibration · 0%–30%")[col])
        chart(ax)
        ax.plot([0, limit], [0, limit], color=RULE, lw=.9, ls="--", zorder=0)
        for name, (color, style, marker) in MODELS_STYLES.items():
            values = bins.loc[bins.model.eq(name)].sort_values("bin")
            std = stats.loc[("external_validation", name)]
            if (list(values.bin) != list(range(1, 11)) or values.n.sum() != std.n
                    or values.events.sum() != std.events or values.n.min() < 50):
                raise ValueError(f"Calibration bins do not reconcile for {name}")
            x, y, lower, upper = curves[name]
            ax.plot(x, y, color=color, ls=style, lw=1.5 if name == "Fusion-A" else 1.)
            if name == "Fusion-A":
                ax.fill_between(x, lower, upper, color=color, alpha=.12, linewidth=0)
            lo = np.maximum(0, values.observed - values.wilson_ci_low)
            hi = np.maximum(0, values.wilson_ci_high - values.observed)
            ax.errorbar(values.mean_predicted, values.observed, yerr=[lo, hi], color=color, ls="none",
                        marker=marker, ms=3.2, lw=1.5 if name == "Fusion-A" else 1.0, capsize=2.0,
                        elinewidth=.75, alpha=.92)
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Predicted risk", ylabel="Observed event rate" if col == 0 else "")
        ax.xaxis.set_major_locator(MultipleLocator(.2 if col == 0 else .1))
        ax.yaxis.set_major_locator(MultipleLocator(.2 if col == 0 else .1))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        if col:
            ta = stats.loc[("external_validation", "Text-BioClinicalBERT")]
            fa = stats.loc[("external_validation", "Fusion-A")]
            ax.text(.975, .035, f"Calibration-in-the-large / slope\nText-BioClinicalBERT  {ta.calibration_in_large:+.3f} / {ta.calibration_slope:.3f}"
                    f"\nFusion-A  {fa.calibration_in_large:+.3f} / {fa.calibration_slope:.3f}",
                    transform=ax.transAxes, fontsize=6.65, va="bottom", ha="right", color=INK,
                    bbox={"facecolor": "white", "edgecolor": GRID, "boxstyle": "round,pad=0.28", "alpha": .94})

    position = axes[0, 0].get_position()
    distribution = fig.add_axes((position.x0, position.y0 - .095, position.width, .045))
    reference = predictions.loc[predictions.model.eq("Fusion-A")]
    for outcome, sign, label, color in ((1, 1, "Events", RUST), (0, -1, "Non-events", NAVY)):
        counts, edges = np.histogram(reference.loc[reference.outcome.eq(outcome), "probability"], bins=np.linspace(0, 1, 51))
        distribution.vlines((edges[1:] + edges[:-1]) / 2, 0, sign * np.sqrt(counts / counts.max()), color=color, lw=1.15)
        distribution.text(1.02, sign * .48, label, ha="left", va="center", fontsize=6.3, color=color)
    distribution.axhline(0, color=RULE, lw=.6)
    distribution.set(xlim=(0, 1), ylim=(-1.1, 1.1))
    distribution.axis("off")

    defaults = dca.loc[dca.model.eq("Fusion-A")].sort_values("threshold")
    for col in range(2):
        ax = axes[1, col]
        panel(ax, "CD"[col], ("Decision curve · full scale", "Decision curve · detail")[col])
        chart(ax)
        for name, (color, style, _) in MODELS_STYLES.items():
            values = dca.loc[dca.model.eq(name)].sort_values("threshold")
            np.testing.assert_allclose(values.threshold, np.arange(1, 31) / 100)
            np.testing.assert_allclose(values.treat_all_net_benefit, defaults.treat_all_net_benefit)
            ax.plot(values.threshold, values.model_net_benefit, color=color, ls=style,
                    lw=1.7 if name == "Fusion-A" else 1.1)
        ax.plot(defaults.threshold, defaults.treat_all_net_benefit, lw=.95, color="#667582", ls="--")
        ax.plot(defaults.threshold, defaults.treat_none_net_benefit, lw=.95, color="#303A41", ls=":")
        bottom = float(defaults.treat_all_net_benefit.min()) * 1.03 if col == 0 else -.012
        ax.set(xlim=(.009, .3), ylim=(bottom, .076), xlabel="Risk threshold", ylabel="Net benefit per ED visit" if col == 0 else "")
        ax.set_xticks([.01, .05, .1, .15, .2, .25, .30])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_locator(MultipleLocator(.1 if col == 0 else .02))
    keys = [*[model_key(name) for name in MODEL_ORDER],
            Line2D([], [], color="#667582", ls="--", lw=1, label="Treat all"),
            Line2D([], [], color="#303A41", ls=":", lw=1, label="Treat none")]
    fig.legend(handles=keys, ncol=3, loc="lower center", bbox_to_anchor=(.54, .032), frameon=False,
               fontsize=7.2, columnspacing=1.9, handlelength=2.5)
    fig.text(.105, .019, "Points show risk deciles with 95% Wilson intervals. Fusion-A shading shows pointwise 95% PSU intervals.",
             color=MUTED, fontsize=7.15)
    return fig


def waterfall(ax, title, rows, case, limits, letter):
    heading = ax.annotate(f"{letter}  {title}", (-.56 if letter == "C" else 0, 1),
                          xycoords="axes fraction", xytext=(0, 7), textcoords="offset points",
                          ha="left", va="bottom", fontsize=8.15, fontweight="bold", annotation_clip=False)
    values = rows.shap_calibrated_log_odds.to_numpy()
    base = float(rows.base_log_odds.iloc[0])
    end = base + float(values.sum())
    np.testing.assert_allclose([expit(end), rows.probability.iloc[0]], case["risk"], atol=1e-8)
    positions = np.r_[base, base + np.cumsum(values)]
    names = ["Baseline", *(FEATURE_LABELS[name] for name in rows.feature), "Final score"]
    value_labels = []
    for i, change in enumerate(values, 1):
        ax.barh(i, abs(change), left=min(positions[i-1:i+1]), height=.58,
                color=RUST if change > 0 else NAVY, zorder=3)
        shown = f"{change:+.2f}" if abs(change) >= .005 else "0.00"
        value_labels.append(ax.annotate(shown, (1, i), xycoords=ax.get_yaxis_transform(), xytext=(7, 0),
                                        textcoords="offset points", va="center", ha="left", fontsize=6.8))
    for i, value in enumerate(positions):
        ax.plot([value, value], [i + .29, i + .71], color=RULE, lw=.7, zorder=2)
    ax.scatter([base, end], [0, len(values)+1], color=INK, s=14, zorder=4)
    for y, value in ((0, base), (len(values)+1, end)):
        value_labels.append(ax.annotate(f"{value:.2f}", (1, y), xycoords=ax.get_yaxis_transform(), xytext=(7, 0),
                                        textcoords="offset points", va="center", ha="left", fontsize=6.9, weight="bold"))
    ax.set(xlim=limits, ylim=(len(values)+1.65, -.65), yticks=np.arange(len(names)), yticklabels=names,
           xlabel="Calibrated log-odds")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=6.75)
    ax.xaxis.set_major_locator(MultipleLocator(1.5))
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.set_axisbelow(True)
    return [heading, *value_labels]


def text_heatmap(ax, case, tokens, norm, cmap, letter):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    heading = panel(ax, letter, f"Narrative · {case['disposition_label'].lower()} ({case['sport'].lower()})"
                    f" · full risk {case['risk']:.1%} · dev-mean ref {case['neutral_baseline_probability']:.1%}")
    heading.set_fontsize(8.1)
    labels = [heading]
    text = case["narrative_clean"]
    if "".join(tokens.span_text) != text or any(text[item.start:item.end] != item.span_text for item in tokens.itertuples()):
        raise ValueError(f"Occlusion spans differ from locked case narrative: {case[ID]}")
    font = FontProperties(family="DejaVu Sans Mono", size=7.0)
    renderer = ax.figure.canvas.get_renderer()
    width = renderer.get_text_width_height_descent("M", font, ismath=False)[0] / ax.bbox.width
    columns = int(.98 / width)
    lines, first = [], 0
    for item in tokens.itertuples():
        if item.end - first > columns and item.start > first:
            lines.append((first, item.start))
            first = item.start
        while item.end - first > columns:
            wrap = text.rfind(" ", first, first + columns)
            if wrap <= first:
                wrap = first + columns
            lines.append((first, wrap))
            first = wrap
    lines.append((first, len(text)))
    delta_y = min(.32, .82 / len(lines))
    for i, (first, last) in enumerate(lines):
        y = .79 - delta_y * i
        for item in tokens.itertuples():
            start, end = max(first, item.start), min(last, item.end)
            if start >= end:
                continue
            x = .006 + width * (start - first)
            rgb = cmap(norm(100 * item.span_shapley))
            luminance = sum(a*b for a, b in zip(to_rgb(rgb), (.2126, .7152, .0722)))
            ax.add_patch(FancyBboxPatch((x, y-delta_y*.39), (end - start - .16)*width, delta_y*.78,
                                        boxstyle="round,pad=0,rounding_size=0.008", color=rgb, lw=0, zorder=2))
            labels.append(ax.text(x, y, text[start:end], fontproperties=font, va="center",
                                  color=INK if luminance > .55 else "white", zorder=3))
    return labels


def shap_explanation():
    global_values = pd.read_csv(TABLES / "g2_shap_global.csv").sort_values("mean_abs_shap", ascending=False)
    local = pd.read_csv(TABLES / "g2_shap_local.csv", dtype={ID: str})
    tokens = pd.read_csv(TABLES / "g2_local_text_occlusion.csv", dtype={ID: str})
    cases = json.loads((EXPLANATIONS / "g2_shap_cases.json").read_text(encoding="utf-8"))
    manifest = json.loads((EXPLANATIONS / "g2_evaluation_manifest.json").read_text(encoding="utf-8"))
    cohort = pd.read_parquet(tab.EXT_PATH, columns=[ID, "y"]).set_index(ID)["y"]
    if (tuple(cases[name]["outcome"] for name in CASE_ORDER) != (1, 0) or manifest["shap"]["model"] != "Fusion-A"
            or any(cohort.get(case[ID]) != case["outcome"] for case in cases.values())):
        raise ValueError("Illustrative case outcomes do not match validation data")
    fig = figure(204)
    global_ax = fig.add_axes((.243, .752, .705, .207))
    panel(global_ax, "A", f"Global importance · Fusion-A (temporal validation, n = {manifest['shap']['external_n']:,})")
    names = global_values.feature.map(FEATURE_LABELS)
    global_ax.barh(names, global_values.mean_abs_shap, color=[TEAL] + ["#5292A0"]*(len(names)-1), height=.66)
    global_ax.invert_yaxis()
    global_ax.set(xlim=(0, max(.8, 1.14 * global_values.mean_abs_shap.max())), xlabel="Mean absolute SHAP (calibrated log-odds)")
    global_ax.spines[["left", "top", "right"]].set_visible(False)
    global_ax.grid(axis="x", color=GRID, lw=.55)
    global_ax.set_axisbelow(True)
    global_ax.tick_params(axis="y", length=0, labelsize=7.4)
    for i, value in enumerate(global_values.mean_abs_shap):
        global_ax.text(value+.014, i, f"{value:.3f}", va="center", fontsize=7, color=INK)

    differences = tokens.loc[tokens.case_type.isin(CASE_ORDER), "span_shapley"].to_numpy() * 100
    if not np.isfinite(differences).all() or max(abs(differences)) <= 0:
        raise ValueError("The locked occlusion effects require a nonzero finite color range")
    reach = float(np.ceil(max(abs(differences)) / 5) * 5)
    norm = TwoSlopeNorm(vmin=-reach, vcenter=0, vmax=reach)
    cmap = LinearSegmentedColormap.from_list("risk_change", [NAVY, "#F5F3F0", RUST])
    value_labels, narrative_labels = [], []
    for i, name in enumerate(CASE_ORDER):
        case = cases[name]
        rows = local.loc[local.case_type.eq(name) & local[ID].eq(case[ID])]
        drops = tokens.loc[tokens.case_type.eq(name) & tokens[ID].eq(case[ID])]
        if rows.empty or drops.empty:
            raise ValueError(f"Missing case-level explanation for {case[ID]}")
        np.testing.assert_allclose(drops.full_probability, case["risk"], atol=1e-10)
        np.testing.assert_allclose(drops.neutral_baseline_probability, case["neutral_baseline_probability"], atol=1e-10)
        ax = fig.add_axes(((.24, .719)[i], .385, .190, .264))
        title = (f"Observed: {case['disposition_label'].lower()}\n"
                 f"    {case['sport']} · non-routine risk {case['risk']:.1%}")
        value_labels.extend(waterfall(ax, title, rows, case, (-5.5, 1.2), "BC"[i]))
        bottom, height = ((.188, .124), (.078, .076))[i]
        text_ax = fig.add_axes((.043, bottom, .914, height))
        narrative_labels.append(text_heatmap(text_ax, case, drops, norm, cmap, "DE"[i]))

    bar = fig.add_axes((.303, .066, .407, .015))
    for lower, upper in zip(np.linspace(-reach, reach, 26)[:-1], np.linspace(-reach, reach, 26)[1:]):
        bar.add_patch(Rectangle((lower, 0), upper-lower, 1, facecolor=cmap(norm((lower+upper)/2)), linewidth=0))
    bar.set(xlim=(-reach, reach), ylim=(0, 1), yticks=[], xticks=[-reach, 0, reach])
    bar.set_xticklabels([f"−{reach:g}", "0", f"+{reach:g}"])
    bar.tick_params(labelsize=7, pad=1.8, length=2)
    bar.spines[:].set_visible(False)
    fig.text(.505, .022, "Exact coalition span Shapley value (percentage points vs development-mean embedding reference)",
             ha="center", color=MUTED, fontsize=7.15)
    check_text_margins(fig, [*value_labels, *narrative_labels[0], *narrative_labels[1], *fig.texts])
    renderer = fig.canvas.get_renderer()
    top_lower = max(label.get_window_extent(renderer).y1 for label in narrative_labels[1])
    bottom_upper = min(label.get_window_extent(renderer).y0 for label in narrative_labels[0])
    if bottom_upper - top_lower < renderer.points_to_pixels(4):
        raise ValueError("The two clinical narrative panels require more vertical space")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or FIGURES
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.0, "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": RULE, "axes.linewidth": .65, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelsize": 7.15, "ytick.labelsize": 7.15, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    output.mkdir(parents=True, exist_ok=True)
    manufacturers = {"fig1_workflow": workflow, "fig3_roc_pr": discrimination,
                     "fig4_calibration_dca": calibration_dca, "fig5_shap_explain": shap_explanation}
    with ingest.output_stage("g3-figures") as stage:
        trend = pd.read_csv(ROOT / "outputs/figures/fig2_trend_data.csv")
        ingest.plot_trends(trend, stage / "fig2_trends")
        for stem, make in manufacturers.items():
            fig = make()
            for suffix in ("png", "pdf"):
                fig.savefig(stage / f"{stem}.{suffix}", dpi=300)
            plt.close(fig)
        for path in stage.iterdir():
            path.replace(output / path.name)
            print(output / path.name)


if __name__ == "__main__":
    main()
