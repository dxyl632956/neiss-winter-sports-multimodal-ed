"""Evaluate locked models and export paired temporal validation analyses."""

import argparse
from importlib import import_module
from datetime import datetime, timezone
from math import comb
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits


tab = import_module("03_train_tabular")
ROOT, RUN, ID = tab.ROOT, tab.RUN, tab.CASE_ID
PERIODS = {"development": "Development CV", "external_validation": "Temporal validation"}
BOOTSTRAP_REPLICATES = 2000
NET_BENEFIT_THRESHOLDS = (0.05, 0.10, 0.20)
LEXICAL_PROFILE = "tfidf_svd64_lgbm"
LEXICAL_MODEL = "TF-IDF (1–2 gram, 64-D SVD) + LightGBM"
DEDUPLICATED_PROFILES = {"stratum_adjusted", "dev_2019_2022_sec_full", "dev_2019_2022_sec_stripped"}
CLUSTER_CI = "PSU cluster bootstrap (2,000 resamples)"
DELONG_CI = "Paired DeLong (case-level)"
POINT_ESTIMATE = "Point estimate (no interval)"


def placements(y, scores):
    """Case/control components of the ROC area, with midrank handling of ties."""
    case, control = scores[y == 1], scores[y == 0]
    pos, neg = np.sort(case), np.sort(control)
    wins = (np.searchsorted(neg, case, "left") + np.searchsorted(neg, case, "right")) / (2 * len(neg))
    losses = 1 - (np.searchsorted(pos, control, "left") + np.searchsorted(pos, control, "right")) / (2 * len(pos))
    return wins, losses


def delong(y, scores, reference=None):
    if min(np.sum(y == 1), np.sum(y == 0)) < 2:
        return np.nan, np.nan, np.nan, np.nan
    case, control = placements(y, scores)
    if reference is not None:
        case_ref, control_ref = placements(y, reference)
        case, control = case - case_ref, control - control_ref
    estimate = float(case.mean())
    se = np.sqrt(case.var(ddof=1) / len(case) + control.var(ddof=1) / len(control))
    low, high = estimate - 1.96 * se, estimate + 1.96 * se
    if reference is None:
        return estimate, max(0.0, low), min(1.0, high), np.nan
    p = float(2 * norm.sf(abs(estimate / se))) if se > 0 else float(estimate == 0)
    return estimate, max(-1.0, low), min(1.0, high), p


def calibration_statistics(y, probability, weight=None):
    if np.unique(y).size < 2:
        return np.nan, np.nan, np.nan
    eta = logit(np.clip(probability, 1e-7, 1 - 1e-7))
    weights = np.ones(len(y)) if weight is None else weight
    intercept_offset = brentq(lambda intercept: np.dot(weights, expit(intercept + eta) - y), -40, 40)
    if np.ptp(eta) < 1e-10:
        return np.nan, np.nan, float(intercept_offset)
    weights = weights / weights.sum()

    def objective(params):
        linear = params[0] + params[1] * eta
        loss = np.dot(weights, np.logaddexp(0.0, linear) - y * linear)
        residual = weights * (expit(linear) - y)
        gradient = np.array([residual.sum(), np.dot(residual, eta)])
        return loss, gradient

    fit = minimize(objective, [0.0, 1.0], jac=True, method="BFGS", options={"gtol": 1e-9})
    if (not fit.success and np.linalg.norm(fit.jac, ord=np.inf) > 1e-6) or np.max(np.abs(fit.x)) > 50:
        return np.nan, np.nan, float(intercept_offset)
    return float(fit.x[0]), float(fit.x[1]), float(intercept_offset)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def metrics(rows):
    y, risk = rows["outcome"].to_numpy(), rows["probability"].to_numpy()
    classified = risk >= rows["threshold"].to_numpy()
    positive = y == 1
    tp, fp = int((classified & positive).sum()), int((classified & ~positive).sum())
    tn, fn = int((~classified & ~positive).sum()), int((~classified & positive).sum())
    both = np.unique(y).size == 2
    _, low, high, _ = delong(y, risk)
    intercept, slope, citl = calibration_statistics(y, risk)
    return {"n": len(y), "events": int(positive.sum()), "prevalence": ratio(int(positive.sum()), len(y)),
            "auroc": roc_auc_score(y, risk) if both else np.nan, "auroc_ci_low": low, "auroc_ci_high": high,
            "auprc": average_precision_score(y, risk) if both else np.nan,
            "brier": brier_score_loss(y, risk) if len(y) else np.nan, "calibration_intercept": intercept,
            "calibration_slope": slope, "calibration_in_large": citl,
            "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "fnr": ratio(fn, tp + fn), "fpr": ratio(fp, tn + fp),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def compare(rows, reference, reference_name):
    matched = rows[[ID, "outcome", "probability"]].merge(reference[[ID, "outcome", "probability"]],
                                                        on=ID, suffixes=("", "_ref"), validate="one_to_one")
    if len(matched) != len(rows) or len(matched) != len(reference) or not matched.outcome.eq(matched.outcome_ref).all():
        raise ValueError("Paired comparison has mismatched participants or outcomes")
    effect, low, high, p = delong(matched.outcome.to_numpy(), matched.probability.to_numpy(), matched.probability_ref.to_numpy())
    return {"reference_model": reference_name, "auc_delta": effect, "delta_ci_low": low, "delta_ci_high": high,
            "delong_p": p}


def weighted_validation_metrics(y, prob, sample_weight):
    return {"auroc": roc_auc_score(y, prob, sample_weight=sample_weight),
            "auprc": average_precision_score(y, prob, sample_weight=sample_weight),
            "brier": brier_score_loss(y, prob, sample_weight=sample_weight)}


def bootstrap_metric_function(y, probability, include_calibration=True):
    """Pre-sort probabilities and aggregate tied ranks for each cluster draw."""
    order = np.argsort(-probability, kind="stable")
    sorted_probability = probability[order]
    labels = y[order]
    groups = np.r_[0, np.flatnonzero(np.diff(sorted_probability)) + 1]
    decision = np.column_stack([
        (probability >= threshold) * (y - (1 - y) * threshold / (1 - threshold))
        for threshold in NET_BENEFIT_THRESHOLDS
    ])
    squared_error = (y - probability) ** 2

    def calculate(weights):
        ordered = weights[order]
        hits = np.add.reduceat(ordered * labels, groups)
        misses = np.add.reduceat(ordered * (1 - labels), groups)
        tp, fp = np.cumsum(hits), np.cumsum(misses)
        auroc = np.dot(misses, tp - hits / 2) / (tp[-1] * fp[-1])
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ap = np.dot(precision, hits) / tp[-1]
        if include_calibration:
            active = weights > 0
            calibration = calibration_statistics(y[active], probability[active], weights[active])
        else:
            calibration = (np.nan, np.nan, np.nan)
        total = weights.sum()
        return (auroc, ap, np.dot(weights, squared_error) / total, *calibration, *(weights @ decision / total))

    return calculate


def cluster_bootstrap_metrics_and_contrasts(df_pred, psu_series, weight_series=None, n_boot=2000,
                                            seed=20261208, contrasts=None, include_calibration=True):
    """Resample hospitals jointly for paired model and survey-weighted intervals."""
    wide = df_pred.pivot(index=[ID, "outcome"], columns="model", values="probability")
    ids = wide.index.get_level_values(ID)
    y = wide.index.get_level_values("outcome").to_numpy(dtype=int)
    psu = psu_series.reindex(ids)
    base = np.ones(len(y)) if weight_series is None else weight_series.reindex(ids).to_numpy(dtype=float)
    if wide.isna().any().any() or not ids.is_unique or psu.isna().any() or not np.isfinite(base).all() or (base <= 0).any():
        raise ValueError("Unpaired predictions or invalid PSU/weight data")
    cluster, clusters = pd.factorize(psu, sort=True)
    if len(clusters) < 2 or np.unique(y).size != 2 or n_boot < 2:
        raise ValueError("Bootstrap requires multiple clusters, both outcomes and multiple draws")
    functions = [bootstrap_metric_function(y, wide[name].to_numpy(), include_calibration) for name in wide.columns]
    stats = ("auroc_cluster", "auprc_cluster", "brier_cluster", "cal_intercept", "cal_slope", "citl",
             "net_benefit_05", "net_benefit_10", "net_benefit_20")
    simulations = np.empty((n_boot, len(functions), len(stats)))
    observed = np.array([calculate(base) for calculate in functions])
    draw = 0
    rng = np.random.default_rng(seed)
    while draw < n_boot:
        counts = np.bincount(rng.integers(len(clusters), size=len(clusters)), minlength=len(clusters))
        weights = base * counts[cluster]
        if not weights[y == 0].any() or not weights[y == 1].any():
            continue
        simulations[draw] = [calculate(weights) for calculate in functions]
        draw += 1
    def interval(values):
        valid = values[np.isfinite(values)]
        return tuple(np.quantile(valid, [0.025, 0.975])) if valid.size else (np.nan, np.nan)

    rows = []
    for idx, name in enumerate(wide.columns):
        row = {"model": name, "kind": "performance", "clusters": len(clusters), "replicates": n_boot,
               "auroc": observed[idx, 0], "auprc": observed[idx, 1], "brier": observed[idx, 2]}
        for j, stat in enumerate(stats):
            row[f"{stat}_ci_low"], row[f"{stat}_ci_high"] = interval(simulations[:, idx, j])
            row[f"{stat}_valid_draws"] = int(np.isfinite(simulations[:, idx, j]).sum())
        rows.append(row)
    pairs = contrasts if contrasts is not None else [("Fusion-A", "XGBoost"), ("Fusion-A", "LightGBM"),
                                                     ("Fusion-A-XGB", "XGBoost")]
    for name, reference in pairs:
        first, second = wide.columns.get_loc(name), wide.columns.get_loc(reference)
        row = {"model": name, "reference_model": reference, "kind": "contrast", "clusters": len(clusters),
               "replicates": n_boot}
        for j, stat in ((0, "auroc"), (1, "auprc"), *enumerate(stats[6:], 6)):
            diff = simulations[:, first, j] - simulations[:, second, j]
            delta = observed[first, j] - observed[second, j]
            low, high = interval(diff)
            tails = min(np.count_nonzero(diff <= 0), np.count_nonzero(diff >= 0))
            se = diff.std(ddof=1)
            row.update({f"{stat}_delta": delta, f"{stat}_delta_cluster_ci_low": low,
                        f"{stat}_delta_cluster_ci_high": high, f"{stat}_delta_cluster_se": se,
                        f"{stat}_delta_cluster_p": min(1., 2 * (tails + 1) / (n_boot + 1)),
                        f"{stat}_delta_cluster_normal_p": 2 * norm.sf(abs(delta / se)) if se else float(delta == 0)})
            if j >= 6:
                row.update({f"{stat}_delta_per_1000": 1000 * delta, f"{stat}_delta_per_1000_ci_low": 1000 * low,
                            f"{stat}_delta_per_1000_ci_high": 1000 * high})
        rows.append(row)
    return pd.DataFrame(rows)


def locked_external(external, registry, multimodal, encoder, scratch):
    import torch

    text_models = [entry for entry in registry if entry["modality"] == "text"]
    finetuned = any(entry["mode"] == "fine_tuned_last_block_gpu" for entry in text_models)
    before = perf_counter()
    cache = scratch / "external_penultimate.dat" if finetuned else None
    full, hidden, masks, truncated = encoder.encode(tab.narrative(external, "primary"), cache)
    triage, _, _, triage_truncated = encoder.encode(tab.narrative(external, "triage"))
    strict, _, _, strict_truncated = encoder.encode(tab.narrative(external, "strict_triage"))
    design_cache = {}
    predictions, models = [], {}
    for entry in registry:
        profile, modality, name = (entry[key] for key in ("profile", "modality", "name"))
        if profile == "group_cv_psu":
            continue
        subset, y = tab.eligible(external, profile)
        if modality == "text":
            if entry["mode"] == "fine_tuned_last_block_gpu":
                classifier = multimodal.TextClassifier(encoder.model).to(encoder.device)
                state = torch.load(RUN / entry["file"], weights_only=True, map_location="cpu")
                classifier.load_state_dict(state)
                raw = multimodal.text_risk(classifier, hidden, masks, np.arange(len(y)), encoder.device)
            else:
                raw = joblib.load(RUN / entry["file"]).predict_proba(full)[:, 1]
        else:
            key = (profile, modality)
            if key not in design_cache:
                source = strict if profile in tab.STRICT_TEXT_PROFILES else triage if profile == "triage" else full
                embedding = source[external.index.get_indexer(subset.index)] if modality == "fusion_a" else None
                design_cache[key] = tab.design_frame(subset, profile, modality, embedding)[0]
            x = design_cache[key]
            if list(x.columns) != entry["features"] or set(x.columns) & tab.prohibited_features(profile):
                raise ValueError(f"Locked features do not match input for {name}/{profile}")
            pipeline = joblib.load(RUN / entry["file"])
            matrix = pipeline.named_steps["preprocess"].transform(x)
            estimator = pipeline.named_steps["model"]
            raw = (estimator.booster_.predict(matrix) if entry["estimator"] == "LightGBM"
                   else estimator.predict_proba(matrix)[:, 1])
            if modality.startswith("fusion") and profile == "primary":
                models[name] = pipeline, matrix
        predictions.append(tab.prediction_rows(subset, y, name, profile, 0, raw,
                                               tab.calibrated(raw, entry["platt"]), entry["threshold"]))
    if hidden is not None:
        del hidden, masks
        cache.unlink()
    return (pd.concat(predictions, ignore_index=True), models, full,
            {"seconds": round(perf_counter() - before, 3), "truncated_primary": truncated,
             "truncated_triage": triage_truncated, "truncated_strict_triage": strict_truncated})


def table2_and_folds(predictions, baseline, fusion):
    primary = predictions.loc[predictions.profile.eq("primary")]
    all_rows, fold_rows = [], []
    for period, source in primary.groupby("period", sort=False):
        baseline_predictions = source.loc[source.model.eq(baseline)]
        for name, rows in source.groupby("model", sort=False):
            record = {"period": period, "model": name, **metrics(rows)}
            record["comparison_role"] = ""
            if name != baseline:
                record.update(compare(rows, baseline_predictions, baseline))
                record["comparison_role"] = ("primary_external" if name == fusion and period == "external_validation"
                                             else "exploratory")
            all_rows.append(record)
            if period == "development":
                for fold, validation in rows.groupby("fold", sort=True):
                    fold_rows.append({"model": name, "fold": fold, "threshold": validation.threshold.iloc[0],
                                      **metrics(validation)})
    return pd.DataFrame(all_rows), pd.DataFrame(fold_rows)


def table3(predictions, metadata, baseline):
    models = {baseline, "XGBoost", "LightGBM", "Fusion-A", "Fusion-B", "Text-BioClinicalBERT", "Fusion-A-XGB"}
    filtered = predictions.loc[predictions.model.isin(models)].merge(metadata, on=ID, validate="many_to_one")
    rows = []
    for (period, profile), stage in filtered.groupby(["period", "profile"], sort=False):
        if profile == "primary":
            fields = ["Sport", "Age_Group", "Sex_Label"]
            if period == "external_validation":
                fields += ["Hospital overlap", "Sampling-frame period"]
            stage = stage.loc[~stage.model.isin(["Text-BioClinicalBERT", "Fusion-A-XGB"])]
            groups = ((field, level, stratum) for field in fields
                      for level, stratum in stage.groupby(field, sort=True))
        else:
            if profile in {"with_race", "mech_only_text"}:
                reference_models = {"Fusion-A"} if profile == "with_race" else {baseline, "LightGBM"}
                reference_rows = filtered.loc[filtered.period.eq(period) & filtered.profile.eq("primary") &
                                              filtered.model.isin(reference_models)].copy()
                if profile == "with_race":
                    reference_rows["model"] = "Fusion-A (race excluded)"
                stage = pd.concat([stage, reference_rows], ignore_index=True)
            groups = [("Sensitivity", "All eligible visits", stage)]
        for category, level, stratum in groups:
            reference = "Fusion-A (race excluded)" if profile == "with_race" else baseline
            for name, group in stratum.groupby("model", sort=False):
                result = {"period": period, "profile": profile, "analysis": category, "level": level,
                          "model": name, **metrics(group)}
                result["small_subgroup"] = min(result["events"], result["n"] - result["events"]) < 20
                for comparator in dict.fromkeys([reference, "LightGBM"]):
                    ref = stratum.loc[stratum.model.eq(comparator)]
                    if name != comparator and not ref.empty:
                        paired = compare(group, ref, comparator)
                        suffix = "" if comparator == reference else "_vs_lightgbm"
                        result.update({key + suffix: value for key, value in paired.items()})
                rows.append(result)
    return pd.DataFrame(rows)


def additional_sensitivities(predictions, metadata, sensitivities, baseline):
    rows = []
    external = predictions.loc[predictions.period.eq("external_validation") & predictions.profile.eq("primary")]
    metadata = metadata.set_index(ID)
    for name, group in external.groupby("model", sort=False):
        indexed = group.set_index(ID)
        weights = metadata.loc[indexed.index, "Weight"].to_numpy(dtype=float)
        rows.append({"period": "external_validation", "profile": "primary", "analysis": "Survey-weighted",
                     "level": "All eligible visits", "model": name, "n": len(group), "events": int(group.outcome.sum()),
                     "prevalence": np.average(group.outcome, weights=weights),
                     **weighted_validation_metrics(group.outcome, group.probability, weights)})
    comparators = list(dict.fromkeys([baseline, "LightGBM", "Fusion-A"]))
    selected = external.loc[external.model.isin(comparators)]
    for level, codes in [("Fracture (code 57)", (57,)), ("Other/not stated (code 71)", (71,)),
                         ("Internal organ injury / concussion (codes 62 and 52)", (62, 52))]:
        group = selected.loc[selected[ID].isin(metadata.index[metadata.Diagnosis.isin(codes)])]
        for name, model_rows in group.groupby("model", sort=False):
            row = {"period": "external_validation", "profile": "primary", "analysis": "Primary diagnosis",
                   "level": level, "model": name, **metrics(model_rows)}
            if name != baseline:
                row.update(compare(model_rows, group.loc[group.model.eq(baseline)], baseline))
            if name == "Fusion-A" and baseline != "LightGBM":
                paired = compare(model_rows, group.loc[group.model.eq("LightGBM")], "LightGBM")
                row.update({key + "_vs_lightgbm": value for key, value in paired.items()})
            rows.append(row)
    extra = sensitivities.loc[sensitivities.period.eq("external_validation") &
                              sensitivities.analysis.isin(["Hospital overlap", "Sampling-frame period", "Sensitivity"]) &
                              ~sensitivities.profile.isin(DEDUPLICATED_PROFILES)]
    return pd.concat([extra, pd.DataFrame(rows)], ignore_index=True)


def fairness_audit(predictions, metadata):
    external = predictions.loc[predictions.period.eq("external_validation") & predictions.profile.eq("primary") &
                               predictions.model.eq("Fusion-A")].merge(metadata, on=ID, validate="one_to_one")
    labels = {0: "Not stated", 1: "White", 2: "Black/African American", 3: "Other",
              4: "Asian", 5: "American Indian/Alaska Native", 6: "Native Hawaiian/Pacific Islander"}
    external["Recorded race"] = external.Race.map(labels).fillna("Not stated")
    counts = external["Recorded race"].value_counts()
    sparse = set(counts.index[counts < 20]) - {"Not stated", "White", "Black/African American", "Asian"}
    combined = sparse | {"Other", "American Indian/Alaska Native", "Native Hawaiian/Pacific Islander"} if sparse else set()
    external.loc[external["Recorded race"].isin(combined), "Recorded race"] = "Other/Indigenous combined"
    rows = []
    for field, label in (("Recorded race", "Recorded race"), ("Stratum", "Hospital sampling stratum")):
        for level, group in external.groupby(field, sort=True):
            row = {"analysis": label, "level": level, "model": "Fusion-A", "threshold": group.threshold.iat[0],
                   **metrics(group)}
            row["small_subgroup"] = min(row["events"], row["n"] - row["events"]) < 20
            if row["events"]:
                n = row["events"]
                rate = row["fnr"]
                scale = 1 + 1.96**2 / n
                center = (rate + 1.96**2 / (2 * n)) / scale
                radius = 1.96 * np.sqrt(rate * (1 - rate) / n + 1.96**2 / (4 * n**2)) / scale
                row["fnr_ci_low"], row["fnr_ci_high"] = max(0.0, center - radius), min(1.0, center + radius)
            row["combined_levels"] = ", ".join(sorted(combined)) if level == "Other/Indigenous combined" else ""
            rows.append(row)
    return pd.DataFrame(rows)


def curve_data(predictions):
    net_benefit, reliability = [], []
    for (period, name), frame in predictions.loc[predictions.profile.eq("primary")].groupby(["period", "model"]):
        y, p = frame.outcome.to_numpy(), frame.probability.to_numpy()
        for threshold in np.arange(1, 31) / 100:
            action = p >= threshold
            tp, fp = int(y[action].sum()), int(action.sum() - y[action].sum())
            odds = threshold / (1 - threshold)
            net_benefit.append({"period": period, "model": name, "threshold": threshold,
                                "n": len(y), "tp": tp, "fp": fp, "model_net_benefit": (tp - fp * odds) / len(y),
                                "treat_all_net_benefit": y.mean() - (1 - y.mean()) * odds,
                                "treat_none_net_benefit": 0.0})
        for idx, inside in enumerate(np.array_split(np.argsort(p, kind="stable"), 10)):
            n = len(inside)
            observed = float(y[inside].mean())
            center = (observed + 1.96**2 / (2 * n)) / (1 + 1.96**2 / n)
            radius = 1.96 * np.sqrt(observed * (1 - observed) / n + 1.96**2 / (4 * n**2)) / (1 + 1.96**2 / n)
            lower, upper = max(0.0, center - radius), min(1.0, center + radius)
            reliability.append({"period": period, "model": name, "bin": idx + 1,
                                "bin_lower": p[inside].min(), "bin_upper": p[inside].max(), "n": n,
                                "events": int(y[inside].sum()), "mean_predicted": p[inside].mean(),
                                "observed": observed, "wilson_ci_low": lower, "wilson_ci_high": upper})
    return pd.DataFrame(net_benefit), pd.DataFrame(reliability)


SPAN_BOUNDARY = re.compile(
    r"[;,:.]\s+(?=\S)|\b(?=when\b|while\b|after\b|causing\b|resulting in\b|with\b|and\b|"
    r"dx\b|into\b|onto\b|landing on\b|off of\b|against\b|from\b|at\b|during\b)", re.I
)
FUNCTION_WORDS = set("a an the was were is are be been to into with and at on from of in for or he she it his her pt".split())
DEMOGRAPHIC_PREFIX = re.compile(r"^\d{1,3}[ -]*(?:yo[fm]|yo\s+[fm]|(?:yr|year)[ -]*old)\b\s*", re.I)
AUDIT_TERMS = re.compile(r"\b(?:admit\w*|admtd|xfer\w*|dc|d/c|icu|orif|surg\w*|obs(?:'?[dt]|v|tn|erv\w*)?|expired|home|"
                         r"medevac\w*|(?:life[ -]?)?flight|trauma team|transf\w*|discharg\w*|"
                         r"released|hospitali[sz]\w*|doa|consult\w*|operative|intubat\w*|fixation)\b", re.I)


def segment_clinical_spans(text):
    internal = {match.end() for match in SPAN_BOUNDARY.finditer(text) if 0 < match.end() < len(text)}
    prefix = DEMOGRAPHIC_PREFIX.match(text)
    if prefix and prefix.end() < len(text):
        internal.add(prefix.end())
    boundaries = [0, *sorted(internal), len(text)]
    spans = []
    start = 0
    for end in boundaries[1:]:
        words = set(re.findall(r"\w+", text[start:end].lower()))
        if (len(text[start:end].strip()) >= 4 and words - FUNCTION_WORDS - {"dx"}
                and not re.fullmatch(r"\s*dx\s*:\s*fall[,; ]*", text[start:end], re.I)):
            spans.append((start, end))
            start = end
    if start < len(text):
        if spans:
            spans[-1] = (spans[-1][0], len(text))
        else:
            spans.append((0, len(text)))
    while len(spans) > 8:
        pair = min(range(len(spans) - 1), key=lambda j: spans[j + 1][1] - spans[j][0])
        spans[pair:pair + 2] = [(spans[pair][0], spans[pair + 1][1])]
    while len(spans) < 5:
        candidates = []
        for i, (first, last) in enumerate(spans):
            for space in re.finditer(r"\s+", text[first:last]):
                cut = first + space.end()
                halves = (text[first:cut], text[cut:last])
                if all(set(re.findall(r"\w+", half.lower())) - FUNCTION_WORDS - {"dx"} for half in halves):
                    score = min(len(half.strip()) for half in halves)
                    if score >= 4:
                        candidates.append((score, i, cut))
        if not candidates:
            break
        _, split, cut = max(candidates)
        first, last = spans[split]
        spans[split:split + 1] = [(first, cut), (cut, last)]
    assert "".join(text[start:end] for start, end in spans) == text
    return spans


DISPOSITIONS = {1: "Treated and released", 2: "Transferred", 4: "Admitted", 5: "Observation", 8: "Fatality"}
def exact_span_shapley(case, key, label, probability, pipeline, encoder, chosen, mean_embedding):
    text = case[tab.TEXT].iat[0]
    spans = segment_clinical_spans(text)
    size = len(spans)
    if not 5 <= size <= 8:
        raise ValueError("An illustrative narrative must support five to eight clinical spans")
    full = (1 << size) - 1
    partial = [" ".join(text[start:end].strip() for j, (start, end) in enumerate(spans) if bits & (1 << j))
               for bits in range(1, full)]
    vectors, _, _, truncated = encoder.encode(partial)
    if truncated:
        raise ValueError("A coalition unexpectedly exceeded the encoder limit")
    embeddings = np.vstack([mean_embedding, vectors])
    repeated = case.iloc[np.zeros(len(embeddings), dtype=int)].reset_index(drop=True)
    features, _ = tab.design_frame(repeated, "primary", "fusion_a", embeddings)
    matrix = pipeline.named_steps["preprocess"].transform(features)
    coalition_risks = tab.calibrated(pipeline.named_steps["model"].booster_.predict(matrix), chosen["platt"])
    risk = np.r_[coalition_risks, probability]
    phi = [sum((risk[bits | (1 << j)] - risk[bits]) / (size * comb(size - 1, bits.bit_count()))
               for bits in range(full) if not bits & (1 << j)) for j in range(size)]
    np.testing.assert_allclose(sum(phi), risk[full] - risk[0], atol=1e-6)
    return [{"case_type": label, ID: key, "span_text": text[start:end], "start": start, "end": end,
             "coalitions": full + 1, "full_probability": risk[full], "neutral_baseline_probability": risk[0],
             "span_shapley": contribution} for (start, end), contribution in zip(spans, phi, strict=True)]


def shap_exports(external, predictions, fitted_fusions, chosen, encoder, stage):
    pipeline, matrix = fitted_fusions[chosen["name"]]
    estimator = pipeline.named_steps["model"]
    transforms = pipeline.named_steps["preprocess"]
    names = list(transforms.get_feature_names_out())
    if chosen["estimator"] == "LightGBM":
        shap = estimator.booster_.predict(matrix, pred_contrib=True)
    else:
        from catboost import Pool
        shap = estimator.get_feature_importance(Pool(matrix), type="ShapValues",
                                                thread_count=estimator.get_param("thread_count"))
    platt = chosen["platt"]
    rows = predictions.loc[predictions.model.eq(chosen["name"]) & predictions.profile.eq("primary")]
    raw_log_odds = logit(np.clip(rows.probability_raw.to_numpy(), 1e-7, 1 - 1e-7))
    np.testing.assert_allclose(shap.sum(axis=1), raw_log_odds, atol=1e-5, rtol=1e-6)
    contributions = shap[:, :-1] * platt["slope"]
    expected_value = shap[:, -1] * platt["slope"] + platt["intercept"]
    np.testing.assert_allclose(expit(contributions.sum(axis=1) + expected_value), rows.probability, atol=1e-8)
    groups = []
    categories = [column for column in chosen["features"] if not column.startswith("embedding_") and column != "Age_Years"]
    for name in names:
        if name.startswith("clinical_bert__"):
            groups.append("ClinicalBERT embedding")
        elif name.startswith("numeric__"):
            groups.append("Age_Years")
        else:
            groups.append(next(column for column in categories if name.startswith(f"category__{column}_")))
    index = pd.Index(rows[ID].to_numpy(), name=ID)
    wide = pd.DataFrame(contributions, index=index, columns=names)
    grouped = wide.T.groupby(groups, sort=False).sum().T
    importance = pd.DataFrame({"feature": grouped.columns, "mean_abs_shap": grouped.abs().mean().to_numpy(),
                               "mean_shap": grouped.mean().to_numpy()}).sort_values("mean_abs_shap", ascending=False)
    detailed = pd.DataFrame({"feature": names, "feature_group": groups,
                             "mean_abs_shap": wide.abs().mean().to_numpy()}).sort_values("mean_abs_shap", ascending=False)
    wide.assign(calibrated_base_log_odds=expected_value, calibrated_probability=rows.probability.to_numpy(),
                outcome=rows.outcome.to_numpy()).reset_index().to_parquet(stage / "g2_shap_values.parquet", index=False)
    importance.to_csv(stage / "g2_shap_global.csv", index=False)
    detailed.to_csv(stage / "g2_shap_encoded_features.csv", index=False)

    source = external.set_index(ID)
    ranked = rows.set_index(ID).join(grouped["ClinicalBERT embedding"].rename("embedding_shap"))
    top_risk = ranked.nlargest(100, "probability").index
    top_embedding = ranked.loc[ranked.embedding_shap.gt(0)].nlargest(100, "embedding_shap").index
    audit = ranked.loc[top_risk.union(top_embedding), ["probability", "embedding_shap"]].copy()
    audit["top_risk"] = audit.index.isin(top_risk)
    audit["top_embedding_shap"] = audit.index.isin(top_embedding)
    audit["matched_terms"] = source.loc[audit.index, tab.TEXT].fillna("").map(
        lambda text: "|".join(sorted(set(AUDIT_TERMS.findall(text))))
    )
    audit.to_csv(stage / "high_score_leakage_recheck.csv")
    cases = export_cases(source, ranked, grouped, pd.Series(expected_value, index=index), pipeline, encoder, chosen, stage)
    return {"model": chosen["name"], "cases": list(cases.values()), "external_n": len(wide),
            "unit": "calibrated log odds", "groups": importance.head(5).to_dict("records"),
            "high_score_audit": {"n": len(audit), "screen_positive_n": int(audit.matched_terms.ne("").sum())}}


def explanation_candidates(rows, source, outcome, correct, label):
    cohort = rows.loc[rows.outcome.eq(outcome) & rows.probability.ge(rows.threshold).eq(bool(outcome) == correct)]
    if label == "typical_severe":
        cohort = cohort.loc[cohort.embedding_shap.gt(0) & source.Disposition.reindex(cohort.index).isin([2, 4])]
    median = cohort.probability.median()
    ordered = cohort.assign(distance=cohort.probability.sub(median).abs()).sort_values(["distance", ID])
    return ordered, median


def export_cases(source, scores, grouped, expected, pipeline, encoder, chosen, stage):
    cases = {}
    local_rows, text_rows, errors = [], [], []
    examples = [(1, True, "typical_severe"), (0, True, "typical_discharged"),
                (1, False, "false_negative"), (0, False, "false_positive")]
    mean = np.load(RUN / "dev_mean_embedding.npy", allow_pickle=False)
    for outcome, correct, label in examples:
        order, median = explanation_candidates(scores, source, outcome, correct, label)
        for key, pick in order.iterrows():
            text = source.at[key, tab.TEXT]
            if not 5 <= len(segment_clinical_spans(text)) <= 8:
                continue
            spans = exact_span_shapley(source.loc[[key]], key, label, float(pick.probability), pipeline, encoder,
                                      chosen, mean)
            break
        else:
            raise ValueError(f"No eligible example for {label}")
        ranked = grouped.loc[key].sort_values(key=np.abs, ascending=False)
        for feature, contribution in ranked.items():
            local_rows.append({"case_type": label, ID: key, "outcome": outcome, "feature": feature,
                               "shap_calibrated_log_odds": contribution, "probability": pick.probability,
                               "base_log_odds": expected.at[key]})
        cases[label] = {ID: key, "outcome": outcome, "risk": float(pick.probability), "threshold": float(pick.threshold),
                        "neutral_baseline_probability": float(spans[0]["neutral_baseline_probability"]),
                        "embedding_shap": float(pick.embedding_shap), "candidate_median_probability": float(median),
                        "eligible_class_n": len(order), "correct_at_locked_threshold": correct,
                        "sport": str(source.loc[key, "Sport"]),
                        "age_group": str(source.loc[key, "Age_Group"]), "narrative_clean": text,
                        "disposition_label": DISPOSITIONS[int(source.loc[key, "Disposition"])]}
        text_rows.extend(spans)
        if not correct:
            for span in spans:
                errors.append({**{field: span[field] for field in ("case_type", "full_probability", "neutral_baseline_probability", "span_text", "span_shapley")},
                               "disposition": cases[label]["disposition_label"], "threshold": pick.threshold,
                               "sport": cases[label]["sport"], "structured_shap": json.dumps({k: float(v) for k,v in ranked.items() if k != "ClinicalBERT embedding"})})
    pd.DataFrame(local_rows).to_csv(stage / "g2_shap_local.csv", index=False)
    pd.DataFrame(text_rows).to_csv(stage / "g2_local_text_occlusion.csv", index=False)
    pd.DataFrame(errors).to_csv(stage / "table_s7b_error_cases.csv", index=False)
    tab.atomic_json(cases, stage / "g2_shap_cases.json")
    return cases


def manuscript_table(frame, columns, caption, note, target):
    def format_cell(value):
        if pd.isna(value):
            return "--"
        if isinstance(value, (float, np.floating)):
            return f"{value:.3g}" if 0 < abs(value) < 0.001 else f"{value:.3f}"
        return (str(value).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
                .replace("<", r"\textless{}"))

    lines = [r"\begin{table}[htbp]", r"\centering\small", rf"\caption{{{caption}}}",
             r"\resizebox{\linewidth}{!}{% Requires graphicx", r"\begin{tabular}{" + "l" * len(columns) + r"}\hline",
             " & ".join(columns.values()) + r" \\ \hline"]
    lines += [" & ".join(map(format_cell, row)) + r" \\" for row in frame[list(columns)].itertuples(index=False, name=None)]
    lines += [r"\hline\end{tabular}}\par\smallskip", note, r"\end{table}"]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validation_metadata(development, external):
    columns = [ID, "Year", "Sport", "Age_Group", "Sex", "Diagnosis", "Race", "PSU", "Stratum", "Weight"]
    metadata = pd.concat([development[columns], external[columns]], ignore_index=True)
    metadata["Sex_Label"] = metadata.pop("Sex").map(tab.ingest.SEX_LABELS).fillna("Unknown")
    metadata["Hospital overlap"] = np.where(metadata.PSU.isin(development.PSU), "Overlapping hospitals",
                                            "Newly sampled hospitals (PSU proxy)")
    metadata["Sampling-frame period"] = np.where(metadata.Year.lt(2024), "2023 (pre-redesign frame)",
                                                   "2024–2025 (revised hospital frame)")
    return metadata


def hospital_and_secondary_analyses(predictions, development, external, encoder, full, pipeline):
    results = []
    comparators = ["XGBoost", "LightGBM", "Fusion-A"]
    indexed = external.set_index(ID)
    psu = indexed.PSU

    def summarize(rows, clusters, pairs, analysis, profile):
        result = cluster_bootstrap_metrics_and_contrasts(rows, clusters, contrasts=pairs, include_calibration=False)
        for model, reference in pairs:
            mask = result.model.eq(model) & result.reference_model.eq(reference)
            compared = compare(rows.loc[rows.model.eq(model)], rows.loc[rows.model.eq(reference)], reference)
            for key, value in compared.items():
                result.loc[mask, key] = value
        return result.assign(analysis=analysis, profile=profile, period=rows.period.iat[0],
                             n=rows[ID].nunique(), events=int(rows.drop_duplicates(ID).outcome.sum()))

    pairs = [("Fusion-A", model) for model in comparators[:2]]
    grouped = predictions.loc[predictions.profile.eq("group_cv_psu")]
    results.append(summarize(grouped, development.set_index(ID).PSU, pairs, "StratifiedGroupKFold by PSU", "group_cv_psu"))
    adjusted = predictions.loc[predictions.period.eq("external_validation") & predictions.profile.eq("stratum_adjusted") &
                               predictions.model.isin(comparators)]
    results.append(summarize(adjusted, psu, pairs, "Hospital-stratum adjusted contrasts", "stratum_adjusted"))
    temporal = predictions.loc[predictions.period.eq("external_validation")]
    for classifier, fusion in [("LightGBM", "Fusion-A"), ("XGBoost", "Fusion-A-XGB")]:
        components = [("A", "dev_2019_2022", classifier), ("B", "dev_2019_2022_sec_full", classifier),
                      ("C", "dev_2019_2022_sec_full", fusion), ("D", "dev_2019_2022_sec_stripped", fusion)]
        aligned = pd.concat([temporal.loc[temporal.profile.eq(profile) & temporal.model.eq(model)].assign(model=f"Group {group}")
                             for group, profile, model in components], ignore_index=True)
        result = summarize(aligned, psu, [("Group C", "Group B"), ("Group D", "Group B")],
                           "Secondary injury fields", "secondary_injury_ladder")
        results.append(result.assign(classifier=classifier))

    primary = temporal.loc[temporal.profile.eq("primary") & temporal.model.isin(comparators)]
    wide = primary.pivot(index=[ID, "outcome"], columns="model", values="probability").reset_index()
    wide["psu"] = wide[ID].map(psu)
    counts, values = [], []
    for _, hospital in wide.groupby("psu", sort=True):
        y = hospital.outcome
        if min(int(y.sum()), int((1-y).sum())) >= 5:
            counts.append((len(y), int(y.sum())))
            values.append([roc_auc_score(y, hospital[name]) for name in comparators])
    counts, values = np.asarray(counts), np.asarray(values)
    draws = np.random.default_rng(tab.SEED).integers(len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    weights = counts[:, 0]
    simulated = (values[draws] * weights[draws, None]).sum(axis=1) / weights[draws].sum(axis=1)[:, None]
    means = np.average(values, axis=0, weights=weights)
    rows = []
    for i, name in enumerate(comparators):
        low, high = np.quantile(simulated[:, i], [.025, .975])
        rows.append({"kind": "performance", "model": name, "auroc": means[i], "auroc_cluster_ci_low": low,
                     "auroc_cluster_ci_high": high})
    for i, reference in enumerate(comparators[:2]):
        low, high = np.quantile(simulated[:, 2] - simulated[:, i], [.025, .975])
        rows.append({"kind": "contrast", "model": "Fusion-A", "reference_model": reference, "auroc_delta": means[2] - means[i],
                     "auroc_delta_cluster_ci_low": low, "auroc_delta_cluster_ci_high": high})
    results.append(pd.DataFrame(rows).assign(analysis="Within-PSU", profile="within_psu", period="external_validation",
                                               clusters=len(values), n=weights.sum(), events=counts[:, 1].sum(), replicates=BOOTSTRAP_REPLICATES))
    train_embeddings, _, _, _ = encoder.encode(tab.narrative(development, "primary"))
    pca = pipeline.named_steps["preprocess"].named_transformers_["clinical_bert"]
    train_scores = pca.transform(pd.DataFrame(train_embeddings, columns=pca.feature_names_in_))
    fit = LogisticRegression(max_iter=1000, random_state=tab.SEED).fit(train_scores, development.Stratum)
    x = pca.transform(pd.DataFrame(full, columns=pca.feature_names_in_))
    predicted = fit.predict(x)
    labels = external.Stratum
    prior = development.Stratum.value_counts(normalize=True)
    lookup = dict(zip(fit.classes_, range(len(fit.classes_))))
    class_index = labels.map(lookup).to_numpy(dtype=int)
    log_likelihood = np.log(np.clip(fit.predict_proba(x)[np.arange(len(x)), class_index], 1e-12, 1)).sum()
    results.append(pd.DataFrame([{"analysis": "Hospital-stratum linear probe", "profile": "stratum_probe", "kind": "performance",
        "model": "Multinomial logistic regression", "period": "external_validation", "n": len(labels),
        "macro_f1": f1_score(labels, predicted, average="macro"), "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "mcfadden_pseudo_r2": 1 - log_likelihood / np.log(labels.map(prior)).sum()}]))
    return pd.concat(results, ignore_index=True)


def clinical_workload(primary, external, cluster):
    disposition = external.set_index(ID).Disposition
    rows = []
    contrasts = cluster.loc[cluster.kind.eq("contrast") & cluster.model.eq("Fusion-A")].set_index("reference_model")
    for name, group in primary.groupby("model", sort=False):
        if name not in {"Fusion-A", "XGBoost", "LightGBM"}:
            continue
        codes = group[ID].map(disposition)
        for label, threshold in [("Development Youden", group.threshold.iat[0]), *[(f"{t:.0%}", t) for t in NET_BENEFIT_THRESHOLDS]]:
            alert = group.probability.ge(threshold)
            y = group.outcome.eq(1)
            tp, fp, fn, tn = map(int, ((alert & y).sum(), (alert & ~y).sum(), (~alert & y).sum(), (~alert & ~y).sum()))
            n = len(group)
            row = {"kind": "workload", "model": name, "threshold_label": label, "threshold": threshold, "n": n,
                   "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp), "ppv": ratio(tp, tp + fp),
                   "npv": ratio(tn, tn + fn), "nne": ratio(tp + fp, tp), "alert_rate_percent": 100 * alert.mean(),
                   "alerts_per_1000": 1000 * (tp + fp) / n, "tp_per_1000": 1000 * tp / n,
                   "fp_per_1000": 1000 * fp / n, "fn_per_1000": 1000 * fn / n}
            for code, key in [(4, "admitted"), (2, "transferred"), (5, "observation"), (8, "fatality")]:
                eligible = codes.eq(code)
                row[f"{key}_n"] = int(eligible.sum())
                row[f"{key}_captured"] = int((alert & eligible).sum())
                if code != 8:
                    row[f"{key}_sensitivity"] = ratio(row[f"{key}_captured"], row[f"{key}_n"])
            rows.append(row)
    for reference, contrast in contrasts.iterrows():
        for threshold in NET_BENEFIT_THRESHOLDS:
            metric_name = f"net_benefit_{round(100 * threshold):02d}"
            rows.append({"kind": "contrast", "model": "Fusion-A", "reference_model": reference, "threshold_label": f"{threshold:.0%}",
                         "threshold": threshold, **{key: contrast[key] for key in contrast.index if key.startswith("auprc_delta")},
                         **{key.replace(metric_name, "net_benefit"): contrast[key] for key in contrast.index if key.startswith(metric_name + "_delta")}})
    return pd.DataFrame(rows)


def lexical_sensitivity(development, external, predictions, threads, stage):
    design, features = tab.design_frame(development, "primary", "tabular")
    validation, other_features = tab.design_frame(external, "primary", "tabular")
    if other_features != features:
        raise ValueError("The lexical analysis requires the locked structured feature design")
    design = design.assign(narrative=development[tab.TEXT])
    validation = validation.assign(narrative=external[tab.TEXT])
    y = development.y.to_numpy(dtype=int)
    locked_oof = pd.read_parquet(RUN / "multimodal_development_oof.parquet")
    locked_oof = locked_oof.loc[locked_oof.profile.eq("primary") & locked_oof.model.eq("Fusion-A")].set_index(ID)
    folds = locked_oof.loc[development[ID], "fold"].to_numpy(dtype=int)

    def fit(indices, _seed):
        model = tab.make_pipe("LightGBM", features, threads)
        text = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000, sublinear_tf=True)),
            ("svd", TruncatedSVD(n_components=64, random_state=tab.SEED)),
            ("scale", StandardScaler()),
        ])
        model.named_steps["preprocess"].transformers.append(("lexical", text, "narrative"))
        return model.fit(design.iloc[indices], y[indices])

    def risk(model, rows):
        return model.named_steps["model"].booster_.predict(model.named_steps["preprocess"].transform(rows))

    raw_oof, calibrated_oof, cutoffs, fold_info, platt, cutoff = tab.nested_predictions(
        folds, y, fit, lambda model, indices: risk(model, design.iloc[indices]))
    oof = tab.prediction_rows(development, y, LEXICAL_MODEL, LEXICAL_PROFILE, folds, raw_oof, calibrated_oof, cutoffs)
    model = fit(np.arange(len(y)), tab.SEED)
    model_file = stage / f"{LEXICAL_PROFILE}.joblib"
    oof_file = stage / f"{LEXICAL_PROFILE}_development_oof.parquet"
    joblib.dump(model, model_file, compress=3)
    oof.to_parquet(oof_file, index=False)
    provenance = {"features": list(design.columns), "platt": platt, "threshold": cutoff, "folds": fold_info,
                  "locked_artifacts": {p.name: tab.ingest.sha256(p) for p in (model_file, oof_file)},
                  "locked_at_utc": datetime.now(timezone.utc).isoformat()}
    tab.atomic_json(provenance, stage / "lexical_pre_scoring_lock.json")
    raw = risk(model, validation)
    scored = tab.prediction_rows(external, external.y.to_numpy(dtype=int), LEXICAL_MODEL, LEXICAL_PROFILE, 0,
                                 raw, tab.calibrated(raw, platt), cutoff)
    scored.to_parquet(stage / f"{LEXICAL_PROFILE}_temporal_predictions.parquet", index=False)
    primary = predictions.loc[predictions.profile.eq("primary") & predictions.model.isin(["LightGBM", "Fusion-A"])]
    aligned = pd.concat([primary, scored], ignore_index=True)
    pairs = [(LEXICAL_MODEL, "LightGBM"), ("Fusion-A", LEXICAL_MODEL)]
    out = cluster_bootstrap_metrics_and_contrasts(aligned, external.set_index(ID).PSU, contrasts=pairs,
                                                   include_calibration=False)
    for name, ref in pairs:
        compared = compare(aligned.loc[aligned.model.eq(name)], aligned.loc[aligned.model.eq(ref)], ref)
        mask = out.kind.eq("contrast") & out.model.eq(name) & out.reference_model.eq(ref)
        for column, value in compared.items():
            out.loc[mask, column] = value
    out = out.loc[out.kind.eq("contrast") | out.model.eq(LEXICAL_MODEL)].copy()
    return out.assign(analysis="Text representation baseline", profile=LEXICAL_PROFILE, level="Fold-fit lexical baseline",
                      period="external_validation", n=len(external), events=int(external.y.sum()))


def supplement_metadata(rows):
    rows = rows.copy()
    grouped = rows.profile.eq("group_cv_psu")
    within = rows.profile.eq("within_psu")
    rows.loc[grouped, "level"] = "Five-fold hospital-PSU grouped development OOF"
    rows.loc[within, "level"] = rows.loc[within, "clusters"].map(lambda n: f"Within-hospital AUROC ({int(n)} eligible PSUs)")
    rows.loc[rows.profile.eq("stratum_adjusted"), "level"] = "Adjustment for hospital sampling stratum"
    rows.loc[rows.profile.eq("stratum_probe"), "level"] = "Held-out hospital stratum probe"
    ladder = rows.profile.eq("secondary_injury_ladder")
    rows.loc[ladder, "level"] = rows.loc[ladder, "classifier"] + ": " + rows.loc[ladder, "model"]
    bootstrap = rows.replicates.eq(BOOTSTRAP_REPLICATES)
    delong_interval = rows[["delta_ci_low", "auroc_ci_low"]].notna().any(axis=1)
    rows["ci_type"] = np.select([bootstrap, delong_interval, rows.profile.eq("stratum_probe")],
                                [CLUSTER_CI, DELONG_CI, "Point estimate (held-out probe)"], default=POINT_ESTIMATE)
    contrast = rows.kind.eq("contrast")
    rows.loc[contrast, "level"] = (rows.loc[contrast, "level"].str.split("; paired versus ", n=1).str[0]
                                   + "; paired versus " + rows.loc[contrast, "reference_model"])
    if rows.duplicated(["analysis", "profile", "level", "model"]).any():
        raise ValueError("Duplicate supplementary sensitivity rows")
    return rows


def refresh_supplements(development, external, encoder, threads, explanations_only=False):
    manifest = json.loads((RUN / "g2_evaluation_manifest.json").read_text(encoding="utf-8"))
    if (not manifest["race_exclusion"]["primary_excludes_race"] or
            any(tab.ingest.sha256(RUN / name) != sha for name, sha in manifest["pre_external_lock_sha256"].items()) or
            tab.ingest.sha256(tab.EXT_PATH) != manifest["external_sha256"]):
        raise ValueError("Supplement refresh requires the original locked model and cohort")
    chosen = next(m for m in manifest["model_registry"] if m["profile"] == "primary" and m["name"] == "Fusion-A")
    pipeline = joblib.load(RUN / chosen["file"])
    predictions = pd.read_parquet(RUN / "external_predictions.parquet")
    validation_tables = tab.VALIDATION_OUTPUT / "tables"
    feature_map = pd.read_csv(validation_tables / "g2_shap_encoded_features.csv").set_index("feature").feature_group
    encoded = pd.read_parquet(RUN / "g2_shap_values.parquet").set_index(ID)
    grouped = encoded[feature_map.index].T.groupby(feature_map, sort=False).sum().T
    scores = predictions.loc[predictions.profile.eq("primary") & predictions.model.eq("Fusion-A")].set_index(ID)
    np.testing.assert_allclose(scores.probability, encoded.calibrated_probability.reindex(scores.index), atol=1e-10)
    scores = scores.join(grouped["ClinicalBERT embedding"].rename("embedding_shap"))
    with tab.ingest.output_stage("round3-supplement") as stage:
        export_cases(external.set_index(ID), scores, grouped, encoded.calibrated_base_log_odds,
                     pipeline, encoder, chosen, stage)
        if not explanations_only:
            lexical = lexical_sensitivity(development, external, predictions, threads, stage)
            path = validation_tables / "table_s6_additional_sensitivities.csv"
            previous = pd.read_csv(path)
            previous = previous.loc[~previous.profile.eq(LEXICAL_PROFILE) &
                                    ~(previous.analysis.eq("Sensitivity") & previous.profile.isin(DEDUPLICATED_PROFILES))]
            supplement_metadata(pd.concat([previous, lexical], ignore_index=True)).to_csv(stage / path.name, index=False)
        for artifact in stage.iterdir():
            artifact.replace((validation_tables if artifact.suffix == ".csv" else RUN) / artifact.name)
    print("Refreshed four phrase-blind examples using archived scores and encoded only their partial coalitions.", flush=True)
    if not explanations_only:
        print("Fitted and evaluated the 64-SVD lexical sensitivity using the locked development folds.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--explanations-only", action="store_true", help="Refresh examples against a completed evaluation lock")
    modes.add_argument("--full-rebuild", action="store_true", help="Rebuild the core evaluation before supplementary analyses")
    args = parser.parse_args()
    import torch

    multimodal = import_module("04_train_multimodal")
    start = perf_counter()
    torch.set_num_threads(args.threads)
    tab_manifest, multi_manifest = (json.loads((RUN / f"{tag}_manifest.json").read_text(encoding="utf-8"))
                                    for tag in ("tabular", "multimodal"))
    if {tab_manifest["development_sha256"], multi_manifest["development_sha256"]} != {tab.ingest.sha256(tab.DEV_PATH)}:
        raise RuntimeError("Development provenance changed. Refit the models before external validation.")
    for filename, content_sha in multi_manifest["checkpoint"]["sha256"].items():
        if tab.ingest.sha256(multimodal.CHECKPOINT / filename) != content_sha:
            raise RuntimeError(f"Locked checkpoint component changed: {filename}")
    device = multimodal.resolve_device(args.device)
    encoder = multimodal.ClinicalBert(multimodal.CHECKPOINT, device, args.batch_size)
    if args.explanations_only or ((RUN / "g2_evaluation_manifest.json").exists() and not args.full_rebuild):
        with threadpool_limits(limits=1):
            refresh_supplements(tab.read_cohort(tab.DEV_PATH, "development"),
                                tab.read_cohort(tab.EXT_PATH, "external_validation"),
                                encoder, args.threads, args.explanations_only)
        return
    registry = tab_manifest["models"] + multi_manifest["models"]
    locked_names = [entry["file"] for entry in registry] + [
        f"{tag}_{suffix}" for tag in ("tabular", "multimodal")
        for suffix in ("manifest.json", "development_oof.parquet")
    ]
    locked_names.append("dev_mean_embedding.npy")
    lock = {name: tab.ingest.sha256(RUN / name) for name in locked_names}
    locked_at = datetime.now(timezone.utc).isoformat()
    lock_record = {"locked_at_utc": locked_at, "development_sha256": tab.ingest.sha256(tab.DEV_PATH),
                   "pre_external_lock_sha256": lock}
    tab.atomic_json(lock_record, RUN / "pre_validation_lock.json")
    baseline, fusion = tab_manifest["selected_tabular"], multi_manifest["selected_fusion"]
    chosen = next(entry for entry in registry if entry["name"] == fusion and entry["profile"] == "primary")
    development = tab.read_cohort(tab.DEV_PATH, "development")
    external = tab.read_cohort(tab.EXT_PATH, "external_validation")
    if set(external[ID]) & set(development[ID]):
        raise RuntimeError("Case IDs overlap between development and temporal validation")

    with TemporaryDirectory(dir=ROOT, prefix=".temporal-evaluation-") as tmp, threadpool_limits(limits=1):
        scoring_at = datetime.now(timezone.utc).isoformat()
        ext, fitted, full_embeddings, inference = locked_external(external, registry, multimodal, encoder, Path(tmp))
        oof = [pd.read_parquet(RUN / f"{tag}_development_oof.parquet") for tag in ("tabular", "multimodal")]
        predictions = pd.concat([*oof, ext], ignore_index=True)
        if predictions.duplicated([ID, "model", "profile", "period"]).any():
            raise RuntimeError("Duplicate evaluation predictions")
        for (_, profile, period), group in predictions.groupby(["model", "profile", "period"]):
            source = development if period == "development" else external
            expected, y = tab.eligible(source, profile)
            labels = pd.Series(y, index=expected[ID])
            if set(group[ID]) != set(labels.index) or not np.array_equal(group.outcome, labels.loc[group[ID]]):
                raise RuntimeError("Evaluation predictions do not match the locked outcome cohort")
        metadata = validation_metadata(development, external)
        performance, folds = table2_and_folds(predictions, baseline, fusion)
        sensitivities = table3(predictions, metadata, baseline)
        additional = additional_sensitivities(predictions, metadata, sensitivities, baseline)
        fairness = fairness_audit(predictions, metadata)
        dca, reliability = curve_data(predictions)
        primary_validation = ext.loc[ext.profile.eq("primary")]
        race_oof = multi_manifest["race_exclusion_development"]
        race_validation = {profile: tab.score_order(ext.loc[ext.profile.eq(profile) & ext.model.eq("Fusion-A")])[0]
                           for profile in ("primary", "with_race")}
        race_delta = race_validation["primary"] - race_validation["with_race"]
        decision = {"primary_excludes_race": True, "policy": "Feature set specified for revision before refitting",
                    "development": race_oof,
                    "temporal": {**race_validation, "auc_delta": race_delta}}
        tab.atomic_json(decision, RUN / "race_exclusion_decision.json")
        print(f"Race-exclusion AUROC change: OOF {race_oof['auc_delta']:+.8f}, temporal {race_delta:+.8f}.", flush=True)
        pairs = list(dict.fromkeys([(fusion, baseline), (fusion, "LightGBM"), ("Fusion-A-XGB", "XGBoost")]))
        print("Resampling hospital PSUs under both cluster definitions", flush=True)
        psu = external.set_index(ID)["PSU"]
        frame_psu = external.set_index(ID).apply(lambda row: f"{int(row.Year >= 2024)}:{row.PSU}", axis=1)
        cluster = cluster_bootstrap_metrics_and_contrasts(primary_validation, psu, contrasts=pairs)
        sensitivity_cluster = cluster_bootstrap_metrics_and_contrasts(primary_validation, frame_psu, contrasts=pairs,
                                                                      include_calibration=False)
        cluster["cluster_definition"] = "PSU"
        sensitivity_cluster["cluster_definition"] = "Sampling frame × PSU"
        cluster_summary = cluster.loc[cluster.kind.eq("performance")].filter(regex=r"^model$|_ci_(?:low|high)$")
        cluster_summary = cluster_summary.dropna(axis=1, how="all").assign(period="external_validation")
        performance = performance.merge(cluster_summary, on=["period", "model"], how="left", validate="one_to_one")
        for model, reference in pairs:
            compared = compare(primary_validation.loc[primary_validation.model.eq(model)],
                               primary_validation.loc[primary_validation.model.eq(reference)], reference)
            key = (cluster.model.eq(model) & cluster.reference_model.eq(reference))
            frame_key = (sensitivity_cluster.model.eq(model) & sensitivity_cluster.reference_model.eq(reference))
            for metric, estimate in compared.items():
                cluster.loc[key, metric] = estimate
                sensitivity_cluster.loc[frame_key, metric] = estimate
            suffix = "_vs_lightgbm" if model == fusion and reference == "LightGBM" and reference != baseline else ""
            mask = performance.period.eq("external_validation") & performance.model.eq(model)
            for column in ["auc_delta", "delta_ci_low", "delta_ci_high", "delong_p", *[c for c in cluster if "_delta_cluster_" in c]]:
                performance.loc[mask, column + suffix] = cluster.loc[key, column].iat[0]

        print("Evaluating hospital-grouped and secondary-injury contrasts", flush=True)
        extra = hospital_and_secondary_analyses(predictions, development, external, encoder, full_embeddings, fitted[fusion][0])
        additional = additional.loc[additional.profile.ne("with_race") | additional.model.eq("Fusion-A")]
        additional = pd.concat([additional, extra], ignore_index=True)
        workload = clinical_workload(primary_validation, external, cluster)
        sensitivities = sensitivities.loc[sensitivities.profile.ne("with_race")].copy()
        with tab.ingest.output_stage("validation-results") as stage:
            shap = shap_exports(external, ext, fitted, chosen, encoder, stage)
            for name, frame in {"table2_model_performance": performance, "g2_development_fold_metrics": folds,
                                "table2_cluster_bootstrap_ci": pd.concat([cluster, sensitivity_cluster], ignore_index=True),
                                "table_s5_fairness_hospital_strata": fairness,
                                "table_s6_additional_sensitivities": additional,
                                "table_s7a_workload_thresholds": workload,
                                "table3_subgroups_sensitivity": sensitivities, "g2_dca": dca,
                                "g2_calibration_curve": reliability}.items():
                frame.to_csv(stage / f"{name}.csv", index=False)
            ext.to_parquet(stage / "external_predictions.parquet", index=False)
            pretty = performance.assign(period=performance.period.map(PERIODS))
            manuscript_table(pretty, {"period": "Evaluation", "model": "Model", "auroc": "AUROC", "auprc": "AP",
                                      "brier": "Brier", "calibration_intercept": "Intercept", "calibration_slope": "Slope",
                                      "sensitivity": "Sensitivity", "specificity": "Specificity", "f1": "F1", "delong_p": "DeLong $p$"},
                             "Development and temporal validation performance.",
                             f"The primary temporal validation comparison was {fusion} versus {baseline}.",
                             stage / "table2_model_performance.tex")
            pretty3 = sensitivities.loc[sensitivities.model.isin([baseline, fusion]) &
                                        (sensitivities.profile.ne("primary") | sensitivities.period.eq("external_validation"))].copy()
            pretty3["period"] = pretty3.period.map(PERIODS)
            pretty3["profile"] = pretty3.profile.str.replace("_", " ")
            manuscript_table(pretty3, {"period": "Evaluation", "profile": "Analysis", "level": "Group", "model": "Model",
                                       "n": "$n$", "events": "Events", "auroc": "AUROC", "auprc": "AP", "brier": "Brier"},
                             "Subgroup and sensitivity analyses for the development-selected models.",
                             "The complete CSV includes both fusion strategies, confidence intervals, and small-group indicators.",
                             stage / "table3_subgroups_sensitivity.tex")
            primary = performance.loc[performance.comparison_role.eq("primary_external")].iloc[0]
            if any(tab.ingest.sha256(RUN / name) != checksum for name, checksum in lock.items()):
                raise RuntimeError("A development artifact changed after the external evaluation lock")
            summary = {"selected_tabular": baseline, "selected_fusion": fusion, "external_sha256": tab.ingest.sha256(tab.EXT_PATH),
                       "pre_external_lock_sha256": lock,
                       "locked_at_utc": locked_at, "temporal_scoring_started_at_utc": scoring_at,
                       "primary_external_comparison": {key: float(primary[key]) for key in ("auc_delta", "delta_ci_low", "delta_ci_high", "delong_p")},
                       "race_exclusion": decision,
                       "cluster_bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "clusters": int(psu.nunique()),
                                             "frame_clusters": int(frame_psu.nunique()),
                                             "overlap_psus": int(psu.isin(development.PSU).groupby(psu).first().sum()),
                                             "new_psus": int(external.loc[~external.PSU.isin(development.PSU), "PSU"].nunique())},
                       "shap": {key: value for key, value in shap.items() if key != "cases"},
                       "external_inference": inference, "model_registry": registry,
                       "seconds": round(perf_counter() - start, 3)}
            tab.atomic_json(summary, stage / "g2_evaluation_manifest.json")
            for file in stage.iterdir():
                bucket = (RUN if file.suffix in (".json", ".parquet") else tab.VALIDATION_OUTPUT / "figures"
                          if file.name in ("g2_dca.csv", "g2_calibration_curve.csv") else tab.VALIDATION_OUTPUT / "docs"
                          if file.name == "high_score_leakage_recheck.csv" else tab.VALIDATION_OUTPUT / "tables")
                bucket.mkdir(exist_ok=True, parents=True)
                file.replace(bucket / file.name)
    print(f"Temporal validation: {fusion} vs {baseline}, delta AUROC {primary.auc_delta:+.5f}, p={primary.delong_p:.6g}", flush=True)
    with threadpool_limits(limits=1):
        refresh_supplements(development, external, encoder, args.threads)


if __name__ == "__main__":
    main()
