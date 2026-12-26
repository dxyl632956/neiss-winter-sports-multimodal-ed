"""Assemble the submission tables and document the cohort and leakage audits."""

from importlib import import_module
import json
import shutil

import pandas as pd


ingest = import_module("01_ingest_clean")
ROOT = ingest.ROOT
TABLES = ROOT / "outputs/tables"
PERIODS = {"development": (2016, 2022), "external_validation": (2023, 2025)}
RACE = {
    0: "Not stated", 1: "White", 2: "Black/African American", 3: "Other",
    4: "Asian", 5: "American Indian/Alaska Native", 6: "Native Hawaiian/Pacific Islander",
}
MECHANISMS = {
    "collision_fixed_object": "Fixed-object collision",
    "collision_person": "Person collision",
    "jump_or_terrain_park": "Jump or terrain park",
    "high_speed_fall": "High-speed fall",
    "helmet_use_reported": "Helmet use",
    "loc_reported": "Loss of consciousness",
}


def one_period(split, years, ingestion, performance):
    start, end = years
    cohort = pd.read_parquet(ROOT / f"data/processed/neiss_{split}.parquet")
    audit = ingestion.loc[ingestion["year"].between(start, end)]
    reference = performance.loc[performance["period"].eq(split)]
    n = len(cohort)
    events = int(cohort["y"].sum())
    observation = cohort["Disposition"].eq(5)
    if (set(cohort["Year"]) != set(range(start, end + 1))
            or not cohort["Split"].eq(split).all() or not cohort[ingest.ID].is_unique
            or (n, events) != (audit["eligible_n"].sum(), audit["severe_n"].sum())
            or reference.empty or not reference["n"].eq(n).all() or not reference["events"].eq(events).all()
            or not cohort["y_strict"].isna().eq(observation).all()):
        raise ValueError(f"{split}: inconsistent cohort or published denominators")
    rows = []

    def count(section, characteristic, level, numerator, denominator=n, note=""):
        rows.append({
            "section": section, "characteristic": characteristic, "level": level, "note": note,
            f"{split}_n": int(numerator), f"{split}_denominator": int(denominator),
            f"{split}_percent": 100 * numerator / denominator,
        })

    def distribution(characteristic, values, levels):
        if not values.isin(levels).all():
            raise ValueError(f"{split}: unclassified values for {characteristic}")
        for level in levels:
            count("Distribution", characteristic, level, values.eq(level).sum())

    count("Cohort and outcomes", "Eligible ED visits", "All", n)
    count("Cohort and outcomes", "Primary non-routine disposition", "Event", events)
    for code, label in {1: "Discharged", 2: "Transferred", 4: "Admitted",
                        5: "Observation", 8: "Fatality"}.items():
        count("Cohort and outcomes", "Disposition", label, cohort["Disposition"].eq(code).sum())
    count("Cohort and outcomes", "Non-routine disposition excluding observation", "Event", cohort["y_strict"].sum(),
          int((~observation).sum()), "Denominator excludes observation.")

    distribution("Sport", cohort["Sport"], ingest.PRODUCTS.values())
    distribution("Age group (years)", cohort["Age_Group"], ingest.AGE_LABELS)
    distribution("Sex", cohort["Sex"].map(ingest.SEX_LABELS).fillna("Unknown"), ingest.SEX_LABELS.values())
    distribution("Recorded race", cohort["Race"].map(RACE).fillna("Not stated"), RACE.values())
    body = {code: label for label, codes in ingest.BODY_REGIONS.items() for code in codes}
    distribution("Primary body region", cohort["Body_Part"].map(body).fillna("Other or unspecified"),
                 ingest.BODY_REGIONS)
    diagnosis = {**ingest.DIAGNOSIS_LABELS, 71: "Other/not stated (code 71)"}
    distribution("Primary diagnosis", cohort["Diagnosis"].map(diagnosis).fillna("Other specific codes"),
                 (*diagnosis.values(), "Other specific codes"))
    distribution("Injury location", cohort["Location"].map(ingest.LOCATION_LABELS).fillna("Unknown"),
                 ingest.LOCATION_LABELS.values())
    distribution("Treatment month", cohort["Month"], range(1, 13))
    distribution("Season", cohort["Season"], ingest.SEASONS)
    distribution("Hospital sampling stratum", cohort["Stratum"], ("C", "S", "M", "L", "V"))
    for field, label in MECHANISMS.items():
        levels = {1: "Affirmative", 0: "Explicitly negative" if field.endswith("_reported") else "No match"}
        distribution(label, cohort[field].map(levels).fillna("Indeterminate or unrecorded"),
                     (*levels.values(), "Indeterminate or unrecorded"))

    missing = {
        "Age (years)": cohort["Age_Years"].isna(),
        "Sex": cohort["Sex"].isna() | cohort["Sex"].eq(0),
        "Recorded race": cohort["Race"].isna() | cohort["Race"].eq(0),
        "Sport": cohort["Sport"].isna(),
        "Primary body part": cohort["Body_Part"].isna() | cohort["Body_Part"].eq(87),
        "Primary diagnosis": cohort["Diagnosis"].isna(),
        "Injury location": cohort["Location"].isna() | cohort["Location"].eq(0),
        "Treatment month": cohort["Month"].isna(),
        "Cleaned narrative": cohort["Narrative_1_clean"].fillna("").str.strip().eq(""),
        **{label: cohort[field].isna() for field, label in MECHANISMS.items()},
    }
    for label, mask in missing.items():
        note = ""
        if label == "Primary diagnosis":
            note = "Counts blank values only. Code 71 combines other with not stated and is tabulated above."
        if label in ("Helmet use", "Loss of consciousness"):
            note = "No unambiguous affirmative or negative statement in the cleaned narrative."
        count("Missing or unknown", label, "Missing or unknown", mask.sum(), note=note)
    count("Missing or unknown", "Original narrative", "Blank", audit["raw_narrative_blank_n"].sum())
    for label, field in {"Hispanic ethnicity": "Hispanic", "Alcohol involvement": "Alcohol",
                         "Drug involvement": "Drug", "Secondary body part": "Body_Part_2",
                         "Secondary diagnosis": "Diagnosis_2", "Third product slot": "Product_3"}.items():
        note = ("Not a predictor. Includes years where the field was unavailable and records with no entry. "
                "A blank secondary injury or product slot can indicate that it did not apply.")
        count("Supplemental archive fields", label, "Blank or unavailable", cohort[field].isna().sum(), note=note)
        if field == "Hispanic":
            count("Supplemental archive fields", label, "Archive code 0 or 3", cohort[field].isin((0, 3)).sum(),
                  note="Not a predictor. Archive code 0 and manual code 3 are reported separately from null.")
    return pd.DataFrame(rows), set(cohort[ingest.ID])


def audit_summary(ingestion):
    sample = pd.read_csv(ROOT / "docs/leakage_audit_sample.csv")
    log = pd.read_csv(ROOT / "docs/leakage_scrub_log.csv")
    if (not sample[ingest.ID].is_unique or not log[ingest.ID].is_unique
            or len(log) != ingestion["eligible_n"].sum()
            or not sample[ingest.ID].isin(log[ingest.ID]).all()):
        raise ValueError("Leakage audit IDs do not reconcile with the cleaning log")
    rows = []
    for split in (*PERIODS, "overall"):
        group = sample if split == "overall" else sample.loc[sample["Split"].eq(split)]
        full = log if split == "overall" else log.loc[log["Split"].eq(split)]
        statuses = group["review_status"]
        rows.append({"period": split, "audit_n": len(group), "audit_events": int(group["y"].sum()),
                     "audit_non_events": int(group["y"].eq(0).sum()),
                     "initial_pass": int(statuses.eq("pass").sum()),
                     "initial_pass_with_fix": int(statuses.eq("pass_with_fix").sum()),
                     "other_or_unreviewed": int((~statuses.isin(("pass", "pass_with_fix"))).sum()),
                     "changed_since_reviewed_snapshot": int(group["reviewed_text_matches_current"].eq("no").sum()),
                     "sample_redacted_current": int(group["scrub_rules"].notna().sum()),
                     "sample_clean_blank_current": int(group["clean_blank"].sum()),
                     "cohort_n": len(full), "cohort_redacted_current": int(full["redacted"].sum()),
                     "cohort_clean_blank_current": int(full["clean_blank"].sum())})
    return pd.DataFrame(rows)


def collect_revision_outputs():
    tab = import_module("03_train_tabular")
    manifest = json.loads((tab.RUN / "g2_evaluation_manifest.json").read_text(encoding="utf-8"))
    if not manifest["race_exclusion"]["primary_excludes_race"]:
        raise ValueError("Submission outputs must use the race-excluded primary model")
    primary = tab.VALIDATION_OUTPUT / "tables"
    figures = tab.VALIDATION_OUTPUT / "figures"
    names = ("table2_model_performance", "g2_development_fold_metrics", "g2_shap_global", "g2_shap_local",
             "g2_shap_encoded_features", "g2_local_text_occlusion", "table_s7a_workload_thresholds", "table_s7b_error_cases")
    for name in names:
        shutil.copyfile(primary / f"{name}.csv", TABLES / f"{name}.csv")
    strata = pd.read_csv(primary / "table3_subgroups_sensitivity.csv").assign(feature_set="Race excluded")
    strata.to_csv(TABLES / "table3_subgroups_sensitivity.csv", index=False)
    for name in ("table2_cluster_bootstrap_ci", "table_s5_fairness_hospital_strata", "table_s6_additional_sensitivities"):
        table = pd.read_csv(primary / f"{name}.csv").copy()
        table["feature_set"] = "Race excluded"
        if "profile" in table:
            table.loc[table.profile.eq("with_race"), "feature_set"] = "Recorded race included (sensitivity)"
        table.to_csv(TABLES / f"{name}.csv", index=False)

    evaluation = import_module("05_evaluate_explain")
    performance = pd.read_csv(TABLES / "table2_model_performance.csv")
    performance["period"] = performance.period.map(evaluation.PERIODS)
    evaluation.manuscript_table(performance, {"period": "Evaluation", "model": "Model", "auroc": "AUROC", "auprc": "AP",
        "brier": "Brier", "calibration_intercept": "Intercept", "calibration_slope": "Slope", "delong_p": "DeLong $p$"},
        "Development and temporal validation performance.", "Clustered intervals and paired tests are in the corresponding CSV.",
        TABLES / "table2_model_performance.tex")
    strata["period"] = strata.period.map(evaluation.PERIODS)
    strata["profile"] = strata.profile.str.replace("_", " ")
    evaluation.manuscript_table(strata, {"period": "Evaluation", "profile": "Analysis", "level": "Group", "model": "Model",
        "n": "$n$", "events": "Events", "auroc": "AUROC", "auprc": "AP", "brier": "Brier"},
        "Subgroup and sensitivity analyses.", "The source CSV reports feature set, interval estimates and subgroup size flags.",
        TABLES / "table3_subgroups_sensitivity.tex")

    for stem in ("fig1_workflow", "fig2_trends", "fig3_roc_pr", "fig4_calibration_dca", "fig5_shap_explain"):
        for suffix in ("png", "pdf"):
            name = f"{stem}.{suffix}"
            shutil.copyfile(figures / name, ROOT / "outputs/figures" / name)
    for old, new in (("fig1_workflow", "Fig1_study_flow"), ("fig5_shap_explain", "Fig5_shap_interpretability")):
        for extension in ("png", "pdf"):
            shutil.copyfile(figures / f"{old}.{extension}", ROOT / "outputs/figures" / f"{new}.{extension}")
    for name in ("g2_dca.csv", "g2_calibration_curve.csv"):
        shutil.copyfile(figures / name, ROOT / "outputs/figures" / name)
    audit = tab.VALIDATION_OUTPUT / "docs"
    shutil.copyfile(audit / "high_score_leakage_recheck.csv", ROOT / "docs/high_score_leakage_recheck.csv")


def main():
    collect_revision_outputs()
    ingestion = pd.read_csv(ROOT / "docs/g1_ingestion_audit.csv")
    performance = pd.read_csv(TABLES / "table2_model_performance.csv")
    (dev, dev_ids), (ext, ext_ids) = (
        one_period(split, years, ingestion, performance) for split, years in PERIODS.items()
    )
    if dev_ids & ext_ids:
        raise ValueError("Case identifiers overlap between periods")
    key = ["section", "characteristic", "level", "note"]
    comparison = dev.merge(ext, on=key, how="left", validate="one_to_one", sort=False)
    if len(comparison) != len(dev) or len(comparison) != len(ext) or comparison.isna().any().any():
        raise ValueError("Cohort features could not be paired")
    summary = audit_summary(ingestion)
    comparison.to_csv(TABLES / "table_s1_split_comparison.csv", index=False, float_format="%.8f")
    summary.to_csv(TABLES / "table_s2_leakage_audit_summary.csv", index=False)
    print(f"Exported {len(comparison)} paired characteristics and {len(summary)} audit rows")


if __name__ == "__main__":
    main()
