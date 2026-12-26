"""Fit the structured comparators and calibration on NEISS development cases."""

import argparse
import json
import os
from importlib import import_module
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ingest = import_module("01_ingest_clean")
scrub = import_module("02_leakage_scrub")
ROOT = ingest.ROOT
LEGACY_RUN = ROOT / "outputs/models/g2"
RUN = Path(os.environ.get("NEISS_MODEL_DIR", ROOT / "outputs/models/revision"))
VALIDATION_OUTPUT = RUN / "validation"
DEV_PATH = ROOT / "data/processed/neiss_development.parquet"
EXT_PATH = ROOT / "data/processed/neiss_external_validation.parquet"
CASE_ID = ingest.ID
SEED = 20261208
SECONDARY_PROFILES = {"dev_2019_2022_sec_full", "dev_2019_2022_sec_stripped"}
LATE_PROFILES = {"dev_2019_2022", *SECONDARY_PROFILES}
PROFILES = ("primary", "with_race", "stratum_adjusted", "group_cv_psu", "strict", "admission_only", "triage",
            "strict_triage", "strict_triage_no_bp", "mech_only_text", "dev_2019_2022", *sorted(SECONDARY_PROFILES))
TRIAGE_PROFILES = {"triage", "strict_triage", "strict_triage_no_bp"}
STRICT_TEXT_PROFILES = {"strict_triage", "strict_triage_no_bp", "mech_only_text", "dev_2019_2022_sec_stripped"}
TABULAR = ("LR", "RF", "XGBoost", "LightGBM", "CatBoost")
FORBIDDEN = {"ID", "Date", CASE_ID, "Treatment_Date", "Year", "Split", "Disposition", "y", "y_strict",
             "Weight", "Stratum", "PSU", "Race"}
DEMOGRAPHIC = ["Sex", "Sport", "Body_Part"]
MECHANISMS = ["collision_fixed_object", "collision_person", "jump_or_terrain_park", "high_speed_fall",
              "helmet_use_reported", "loc_reported"]
TEXT = "Narrative_1_clean"


def read_cohort(path, split):
    frame = pd.read_parquet(path).sort_values(CASE_ID, kind="stable").reset_index(drop=True)
    years = (2016, 2022) if split == "development" else (2023, 2025)
    if (frame.empty or not frame[CASE_ID].is_unique or not frame["Split"].eq(split).all()
            or not frame["Year"].between(*years).all() or set(frame["y"]) != {0, 1}):
        raise ValueError(f"Invalid temporal partition: {path}")
    return frame


def fold_numbers(development, grouped=False):
    if not development["Split"].eq("development").all():
        raise ValueError("Cross-validation is restricted to development cases")
    assignment = np.full(len(development), -1, dtype=np.int8)
    splitter = StratifiedGroupKFold if grouped else StratifiedKFold
    groups = development["PSU"] if grouped else None
    for fold, (train, validation) in enumerate(splitter(5, shuffle=True, random_state=SEED)
                                               .split(development, development["y"], groups), 1):
        if grouped and set(groups.iloc[train]) & set(groups.iloc[validation]):
            raise ValueError("A development PSU appears in both fit and validation")
        assignment[validation] = fold
    return assignment


def eligible(frame, profile):
    subset = frame.loc[frame["y_strict"].notna()] if profile == "strict" else frame
    if profile == "admission_only":
        subset = frame.loc[frame.Disposition.isin([1, 4, 8])]
        return subset, subset.Disposition.isin([4, 8]).to_numpy(dtype=np.int8)
    if profile in LATE_PROFILES and frame["Split"].eq("development").all():
        subset = frame.loc[frame["Year"].between(2019, 2022)]
    outcome = "y_strict" if profile == "strict" else "y"
    return subset, subset[outcome].to_numpy(dtype=np.int8)


def narrative(frame, profile):
    text = frame[TEXT].fillna("")
    if profile in TRIAGE_PROFILES | STRICT_TEXT_PROFILES:
        text = text.map(lambda value: scrub.scrub_pre_diagnostic(value, strict=profile in STRICT_TEXT_PROFILES))
    return text


def prohibited_features(profile):
    exception = {"with_race": "Race", "stratum_adjusted": "Stratum"}.get(profile)
    return FORBIDDEN - {exception}


def design_frame(frame, profile, modality, embeddings=None):
    if profile not in PROFILES or modality not in ("tabular", "fusion_a", "fusion_b"):
        raise ValueError(f"Unsupported design {profile}/{modality}")
    categorical = list(DEMOGRAPHIC)
    if profile == "with_race":
        categorical.insert(1, "Race")
    if profile == "stratum_adjusted":
        categorical.append("Stratum")
    if profile == "strict_triage_no_bp":
        categorical.remove("Body_Part")
    if profile not in TRIAGE_PROFILES:
        categorical += ["Diagnosis", "Location", "Month"]
    secondary = ["Body_Part_2", "Diagnosis_2"] if profile in SECONDARY_PROFILES else []
    categorical += secondary
    numeric = ["Age_Years"]
    if set(categorical + numeric) & prohibited_features(profile):
        raise ValueError("Prohibited input in the feature allowlist")
    result = frame[categorical].astype("string").fillna("missing").astype(str)
    for field in secondary:
        result[field] = result[field].replace("missing", "none")
    result = result.assign(Age_Years=frame["Age_Years"].to_numpy(dtype=float, na_value=np.nan))
    text_features = []
    if modality == "fusion_b":
        if profile in TRIAGE_PROFILES | STRICT_TEXT_PROFILES:
            extracted = pd.DataFrame([scrub.mechanisms(text) for text in narrative(frame, profile)], index=frame.index)
        else:
            extracted = frame[MECHANISMS]
        result = pd.concat([result, extracted[MECHANISMS].astype("string").fillna("unknown").astype(str)], axis=1)
        categorical += MECHANISMS
    if modality == "fusion_a":
        if embeddings is None or len(embeddings) != len(frame):
            raise ValueError("Fusion A embedding rows do not align with clinical inputs")
        text_features = [f"embedding_{idx:03d}" for idx in range(embeddings.shape[1])]
        result = pd.concat([result, pd.DataFrame(embeddings, index=frame.index, columns=text_features)], axis=1)
    return result, (categorical, numeric, text_features)


def make_pipe(model, features, threads):
    categorical, numeric, text_features = features
    transform = [
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("numeric", Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                              ("scale", StandardScaler())]), numeric),
    ]
    if text_features:
        transform += [("clinical_bert", Pipeline([("scale", StandardScaler()),
                                                   ("pca", PCA(64, svd_solver="randomized", random_state=SEED))]),
                       text_features)]
    if model == "LR":
        estimator = LogisticRegression(C=0.5, max_iter=500)
    elif model == "RF":
        estimator = RandomForestClassifier(n_estimators=240, min_samples_leaf=8, max_features=0.6,
                                           n_jobs=threads, random_state=SEED)
    elif model == "XGBoost":
        from xgboost import XGBClassifier
        estimator = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.035, min_child_weight=5,
                                  subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                                  n_jobs=threads, random_state=SEED, eval_metric="logloss")
    elif model == "LightGBM":
        from lightgbm import LGBMClassifier
        estimator = LGBMClassifier(n_estimators=320, learning_rate=0.035, num_leaves=15, min_child_samples=40,
                                   colsample_bytree=0.8, reg_lambda=1.0, deterministic=True, force_col_wise=True,
                                   verbosity=-1, n_jobs=threads, random_state=SEED)
    elif model == "CatBoost":
        from catboost import CatBoostClassifier
        estimator = CatBoostClassifier(iterations=350, depth=5, learning_rate=0.04, thread_count=threads,
                                       random_seed=SEED, verbose=False, allow_writing_files=False)
    else:
        raise ValueError(f"Unknown model: {model}")
    return Pipeline([("preprocess", ColumnTransformer(transform)), ("model", estimator)])


def fit_platt(raw, y):
    # The fixed weak penalty avoids infinite coefficients under separation.
    logits = logit(np.clip(raw, 1e-7, 1 - 1e-7)).reshape(-1, 1)
    fit = LogisticRegression(C=1000.0, max_iter=500).fit(logits, y)
    return {"slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}


def calibrated(raw, calibration):
    return expit(calibration["intercept"] + calibration["slope"] * logit(np.clip(raw, 1e-7, 1 - 1e-7)))


def threshold_youden(y, risk):
    fpr, tpr, thresholds = roc_curve(y, risk, drop_intermediate=False)
    keep = np.flatnonzero(np.isfinite(thresholds) & (tpr > 0))
    return float(thresholds[keep[np.argmax((tpr - fpr)[keep])]])


def nested_predictions(folds, y, fit, predict, groups=None):
    """Cross-fit probabilities and decision thresholds without the outer fold labels.

    Within each outer training set, train on 82% and calibrate on a disjoint 18%.
    For the final estimator, fit on all development cases and Platt-fit from OOF scores.
    """
    raw = np.full(len(y), np.nan)
    risk, threshold = raw.copy(), raw.copy()
    fold_details = []
    for fold in range(1, 6):
        validate = np.flatnonzero(folds == fold)
        train = np.flatnonzero(folds != fold)
        if groups is None:
            subtrain, calibration = train_test_split(train, test_size=0.18, stratify=y[train], random_state=SEED + fold)
        else:
            splits = GroupShuffleSplit(n_splits=64, test_size=.18, random_state=SEED + fold)
            candidates = [(train[a], train[b]) for a, b in splits.split(train, y[train], groups[train])
                          if len(set(y[train[a]])) == len(set(y[train[b]])) == 2]
            subtrain, calibration = min(candidates, key=lambda pair: abs(len(pair[1]) / len(train) - .18)
                                        + abs(y[pair[1]].mean() - y[train].mean()))
            assert not (set(groups[subtrain]) & set(groups[calibration]) or set(groups[train]) & set(groups[validate]))
        model = fit(subtrain, SEED + fold)
        calibration_raw = predict(model, calibration)
        platt = fit_platt(calibration_raw, y[calibration])
        raw[validate] = predict(model, validate)
        risk[validate] = calibrated(raw[validate], platt)
        cutoff = threshold_youden(y[calibration], calibrated(calibration_raw, platt))
        threshold[validate] = cutoff
        fold_details.append({"fold": fold, "n_fit": len(subtrain), "n_calibration": len(calibration),
                             "n_validation": len(validate), "threshold": cutoff, "platt": platt})
        if groups is not None:
            fold_details[-1]["psus"] = {key: sorted(map(str, set(groups[indices]))) for key, indices in
                                       (("fit", subtrain), ("calibration", calibration), ("validation", validate))}
    if not np.isfinite(np.column_stack((raw, risk, threshold))).all():
        raise ValueError("Incomplete development out-of-fold predictions")
    final_calibration = fit_platt(raw, y)
    return (raw, risk, threshold, fold_details, final_calibration,
            threshold_youden(y, risk))


def prediction_rows(frame, y, name, profile, fold, raw, risk, threshold):
    return pd.DataFrame({CASE_ID: frame[CASE_ID].to_numpy(), "outcome": y, "model": name, "profile": profile,
                         "period": frame["Split"].iloc[0], "fold": fold, "probability_raw": raw,
                         "probability": risk, "threshold": threshold})


def atomic_json(payload, target):
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(target)


def atomic_parquet(frame, target):
    temp = target.with_suffix(".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(target)


def score_order(rows):
    return (roc_auc_score(rows["outcome"], rows["probability"]),
            average_precision_score(rows["outcome"], rows["probability"]))


def fit_classical(development, profile, name, model_name, modality, threads, embeddings=None):
    start = perf_counter()
    subset, y = eligible(development, profile)
    grouped = profile == "group_cv_psu"
    folds = fold_numbers(subset, grouped) if grouped or profile in LATE_PROFILES else subset["Fold"].to_numpy()
    x, features = design_frame(subset, profile, modality, embeddings)

    def fit(indices, _seed):
        return make_pipe(model_name, features, threads).fit(x.iloc[indices], y[indices])

    def predict(model, indices):
        transformed = model.named_steps["preprocess"].transform(x.iloc[indices])
        estimator = model.named_steps["model"]
        return (estimator.booster_.predict(transformed) if model_name == "LightGBM"
                else estimator.predict_proba(transformed)[:, 1])

    groups = subset.PSU.to_numpy() if grouped else None
    raw, risk, cutoffs, fold_details, platt, cutoff = nested_predictions(folds, y, fit, predict, groups)
    pipeline = fit(np.arange(len(y)), SEED)
    filename = f"{profile}_{name}.joblib"
    target = RUN / filename
    stage = target.with_suffix(".tmp")
    joblib.dump(pipeline, stage, compress=3)
    stage.replace(target)
    rows = prediction_rows(subset, y, name, profile, folds, raw, risk, cutoffs)
    auc, ap = score_order(rows)
    info = {"name": name, "profile": profile, "estimator": model_name, "modality": modality,
            "file": filename, "features": list(x.columns), "n_development": len(y), "positives": int(y.sum()),
            "platt": platt, "threshold": cutoff, "folds": fold_details, "cv_auroc": auc, "cv_auprc": ap,
            "seconds": round(perf_counter() - start, 3)}
    if modality == "fusion_a" and profile == "primary" and name == "Fusion-A":
        pca = pipeline.named_steps["preprocess"].named_transformers_["clinical_bert"].named_steps["pca"]
        info["pca_explained_variance_ratio"] = float(pca.explained_variance_ratio_.sum())
    print(f"{profile:7} {name:15} OOF AUROC {auc:.5f} AP {ap:.5f} ({info['seconds']:.1f}s)", flush=True)
    return rows, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits

    start = perf_counter()
    RUN.mkdir(parents=True, exist_ok=True)
    development = read_cohort(DEV_PATH, "development")
    development["Fold"] = fold_numbers(development)
    tables, records = [], []
    with threadpool_limits(limits=args.threads):
        for name in TABULAR:
            rows, info = fit_classical(development, "primary", name, name, "tabular", args.threads)
            tables.append(rows)
            records.append(info)
        best = max(records, key=lambda entry: (entry["cv_auroc"], entry["cv_auprc"]))["name"]
        for profile in PROFILES:
            if profile in {"primary", "mech_only_text"}:
                continue
            candidates = (best, "LightGBM", "XGBoost")
            for name in dict.fromkeys(candidates):
                rows, info = fit_classical(development, profile, name, name, "tabular", args.threads)
                tables.append(rows)
                records.append(info)
    atomic_parquet(pd.concat(tables, ignore_index=True), RUN / "tabular_development_oof.parquet")
    atomic_json({"development_sha256": ingest.sha256(DEV_PATH), "seed": SEED, "selected_tabular": best,
                 "seconds": round(perf_counter() - start, 3), "models": records}, RUN / "tabular_manifest.json")


if __name__ == "__main__":
    main()
