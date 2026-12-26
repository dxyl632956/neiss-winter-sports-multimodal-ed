"""Check the analysis lock, numerical evidence, prototype, figures and Word exports."""

import argparse
from datetime import datetime
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from docx import Document
from lxml import etree
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.metrics import roc_auc_score

from submission_results import LEXICAL_MODEL, MANUSCRIPT, ROOT, TABLES, paragraphs, updated_source


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_lock(run):
    record = run_manifest(run / "g2_evaluation_manifest.json")
    assert all(checksum(run / name) == expected for name, expected in record["pre_external_lock_sha256"].items())
    assert record["external_sha256"] == checksum(ROOT / "data/processed/neiss_external_validation.parquet")
    for key in ("tabular", "multimodal"):
        metadata = run_manifest(run / f"{key}_manifest.json")
        assert metadata["development_sha256"] == checksum(ROOT / "data/processed/neiss_development.parquet")
    return record


def word_text(path):
    with ZipFile(path) as archive:
        xml = etree.fromstring(archive.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    return "\n".join("".join(node.xpath(".//w:t/text()", namespaces=ns))
                     for node in xml.xpath("//w:p", namespaces=ns))


def assert_clean_word(path):
    track_tags = ("ins", "del", "moveFrom", "moveTo", "pPrChange", "rPrChange", "tblPrChange",
                  "trPrChange", "tcPrChange", "sectPrChange", "commentRangeStart", "commentRangeEnd", "commentReference")
    word_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert not any(name.startswith("word/comments") for name in archive.namelist()), path
        tags = {f"{{{word_ns}}}{tag}" for tag in track_tags}
        for name in archive.namelist():
            if name.startswith("word/") and name.endswith(".xml"):
                assert not any(node.tag in tags for node in etree.fromstring(archive.read(name)).iter()), (path, name)


def verify_app():
    sys.path.insert(0, str(ROOT / "app"))
    app = import_module("streamlit_app")
    bundle = app.load_locked_model()
    assert "Race" not in bundle[2]["features"]
    example = app.EXAMPLE
    fields = {"Age_Years": example["age"], "Sport": example["sport"], "Sex": example["sex"],
              "Body_Part": example["body_part"], "Diagnosis": example["diagnosis"],
              "Location": example["location"], "Month": example["month"]}
    assert "race" not in example and "Recorded race" not in (ROOT / "app/streamlit_app.py").read_text(encoding="utf-8")
    for predictors, narrative in ((fields, example["narrative"]), ({**fields, "Age_Years": None}, example["narrative"]),
                                  (fields, "Fell onto ice and struck her wrist.")):
        scored = app.score_visit(bundle, predictors, narrative)
        assert "Recorded race" not in scored["contributions"] and not scored["truncated"]
        np.testing.assert_allclose(scored["risk"], 1 / (1 + np.exp(-scored["base_log_odds"] - sum(scored["contributions"].values()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx-dir", type=Path, default=MANUSCRIPT / "revised")
    args = parser.parse_args()
    run = ROOT / "outputs/models/revision"
    manifest = run_manifest(run / "g2_evaluation_manifest.json")
    tab = import_module("03_train_tabular")
    evaluate = import_module("05_evaluate_explain")
    decision = manifest["race_exclusion"]
    assert decision["primary_excludes_race"]
    for model in manifest["model_registry"]:
        if "features" in model:
            assert ("Race" in model["features"]) == (model["profile"] == "with_race")
            assert ("Stratum" in model["features"]) == (model["profile"] == "stratum_adjusted")
            if model["profile"] == "strict_triage_no_bp":
                assert set(model["features"]) - {f"embedding_{i:03d}" for i in range(768)} == {"Age_Years", "Sex", "Sport"}
    perf = pd.read_csv(TABLES / "table2_model_performance.csv")
    strata = pd.read_csv(TABLES / "table3_subgroups_sensitivity.csv")
    assert strata.feature_set.eq("Race excluded").all() and "with_race" not in set(strata.profile)
    for period, field, path in (("development", "development", run / "multimodal_development_oof.parquet"),
                                 ("temporal", "external_validation", run / "external_predictions.parquet")):
        scores = pd.read_parquet(path)
        for profile in ("primary", "with_race"):
            rows = scores.loc[scores.model.eq("Fusion-A") & scores.profile.eq(profile)]
            auc = roc_auc_score(rows.outcome, rows.probability)
            np.testing.assert_allclose(auc, decision[period][profile], atol=1e-12)
            if profile == "primary":
                published = perf.loc[perf.period.eq(field) & perf.model.eq("Fusion-A"), "auroc"].item()
                np.testing.assert_allclose(auc, published, atol=1e-12)
    verify_app()
    main_doc, supplement = (args.docx_dir / name for name in ("BMC_Submission_Manuscript.docx", "Additional_file_1.docx"))
    manuscript_text, supplement_text = map(word_text, (main_doc, supplement))
    table3 = next(t for t in Document(main_doc).tables if t.cell(0, 0).text == "Group")
    labels = [row.cells[0].text for row in table3.rows]
    assert 20 <= len(labels) <= 40 and "Unknown" not in labels
    age = labels.index("Age (years)") + 1
    assert labels[age:age + 6] == ["< 10", "10-17", "18-34", "35-49", "50-64", "65+"]
    assert all(row.cells[3].text not in ("", "—") for row in list(table3.rows)[1:] if len(set(cell.text for cell in row.cells)) > 1)
    assert not any("‡" in label for label in labels)
    assert ("† indicates fewer than 20 visits" in manuscript_text) == any("†" in label for label in labels)
    print("1. Race-excluded primary model, matched Table 3 and headless prototype passed.")

    formats = pd.read_csv(TABLES / "table_s2c_narrative_length_dx_stats.csv")
    assert formats.truncated_n.eq(0).all() and formats.encoder_token_limit.ge(160).all()
    assert import_module("04_train_multimodal").MAX_TOKENS >= 160 and manifest["external_inference"]["truncated_primary"] == 0
    for word in ("obstacle", "obstruction"):
        text = f"skier hit an {word} on trail"
        assert tab.scrub.scrub(text)[0] == text
    print("2. Zero truncation and obstacle rule passed.")

    extra = pd.read_csv(TABLES / "table_s6_additional_sensitivities.csv")
    assert set(extra.analysis) >= {"StratifiedGroupKFold by PSU", "Hospital-stratum adjusted contrasts", "Within-PSU", "Hospital-stratum linear probe"}
    for model in manifest["model_registry"]:
        if model["profile"] == "group_cv_psu":
            for fold in model["folds"]:
                fit, calibrate, validate = (set(fold["psus"][key]) for key in ("fit", "calibration", "validation"))
                assert not (fit & calibrate or fit & validate or calibrate & validate)
    grouped = extra.loc[extra.profile.eq("group_cv_psu")]
    assert grouped.period.eq("development").all() and grouped.replicates.eq(2000).all()
    assert grouped.ci_type.eq(evaluate.CLUSTER_CI).all()
    print("3. Grouped hospital fits, within-hospital discrimination, stratum probe and PSU intervals passed.")

    for classifier, rows in extra.loc[extra.profile.eq("secondary_injury_ladder")].groupby("classifier"):
        assert classifier in {"XGBoost", "LightGBM"}
        assert set(rows.loc[rows.kind.eq("performance"), "model"]) == {"Group A", "Group B", "Group C", "Group D"}
        paired = rows.loc[rows.kind.eq("contrast")]
        assert set(paired.model) == {"Group C", "Group D"} and paired.reference_model.eq("Group B").all()
        assert paired[["auroc_delta_cluster_ci_low", "auroc_delta_cluster_ci_high", "auprc_delta_cluster_ci_low", "auprc_delta_cluster_ci_high"]].notna().all().all()
    assert extra.loc[extra.profile.eq("secondary_injury_ladder"), "classifier"].nunique() == 2
    assert set(strata.profile) >= {"admission_only", "strict_triage_no_bp"}
    print("4. A–D matched-classifier comparisons, admission-only and earliest inputs passed.")

    spans = pd.read_csv(TABLES / "g2_local_text_occlusion.csv")
    assert spans.case_type.nunique() == 4
    for _, case in spans.groupby("case_type"):
        assert 5 <= len(case) <= 8 and case.coalitions.eq(2 ** len(case)).all()
        error = abs(case.span_shapley.sum() - (case.full_probability.iat[0] - case.neutral_baseline_probability.iat[0]))
        assert error < 1e-6
    s7 = pd.read_csv(TABLES / "table_s7a_workload_thresholds.csv")
    load = s7.loc[s7.kind.eq("workload")]
    assert len(load) == 12 and set(load.threshold_label) == {"Development Youden", "5%", "10%", "20%"}
    assert load[["admitted_n", "transferred_n", "observation_n", "fatality_n"]].eq([458, 106, 29, 2]).all().all()
    np.testing.assert_allclose(load.alerts_per_1000, load.tp_per_1000 + load.fp_per_1000)
    clinical = s7.loc[s7.kind.eq("contrast")]
    assert len(clinical) == 6 and clinical[["auprc_delta_cluster_ci_low", "auprc_delta_cluster_ci_high",
                                           "net_benefit_delta_per_1000_ci_low", "net_benefit_delta_per_1000_ci_high"]].notna().all().all()
    errors = pd.read_csv(TABLES / "table_s7b_error_cases.csv")
    assert set(errors.case_type) == {"false_positive", "false_negative"}
    assert errors.loc[errors.case_type.eq("false_positive"), "disposition"].eq("Treated and released").all()
    assert (errors.full_probability.ge(errors.threshold) == errors.case_type.eq("false_positive")).all()
    print("5. Exact Shapley additivity, workload, component capture and threshold contrasts passed.")

    forbidden = r"temporal\s+external\s+validation|external\s+cohort|ClinicalBERT text"
    for text in (manuscript_text, supplement_text, (MANUSCRIPT / "cover_letter.md").read_text(encoding="utf-8")):
        assert not re.search(forbidden, text, re.I)
    for text in (manuscript_text, supplement_text):
        assert not re.search(r"\bG[1-4]\b|\bg[12]_|\b\d{9}\b", text)
    draft = (MANUSCRIPT / "manuscript_draft.md").read_text(encoding="utf-8")
    assert "Triage" not in draft.split("## Keywords", 1)[1].split("## Background", 1)[0]
    for phrase in ("POST_WORKUP_DIAG_RE", "S2d. Processing and validation lock timeline", "Age: Unknown", "Sex: Unknown", "Supplementary Table S7"):
        assert phrase in supplement_text, phrase
    assert "4,020 = 3,607 + 413" in manuscript_text
    assert re.search(r"(?m)^6\.[ \t]*[^\n]*NEISS Coding Manual", manuscript_text) and "Non-Trauma" not in manuscript_text
    print("6. Model naming, terminology, identifier screening and coding reference passed.")

    figures = ROOT / "outputs/figures"
    expected = {"fig1_workflow": ["Dispositions", "1, 2, 4, 5, 8", "15,259", "7,808", "re-evaluated", "protocol was revised"],
                "fig2_trends": ["Mean annual ED visits", "Non-routine disposition"],
                "fig3_roc_pr": ["95% cluster CI", "Text-BioClinicalBERT"],
                "fig4_calibration_dca": ["Text-BioClinicalBERT", "Temporal validation calibration"],
                "fig5_shap_explain": ["Exact coalition span Shapley value", "treated and released"]}
    figure_text = {}
    for file, required in expected.items():
        assert (figures / f"{file}.png").stat().st_size > 0
        text = " ".join(" ".join(page.extract_text().split()) for page in PdfReader(figures / f"{file}.pdf").pages)
        text = re.sub(r"\bT\s+ext-BioClinicalBERT\b", "Text-BioClinicalBERT", text)
        figure_text[file] = text
        assert all(token in text for token in required), (file, required, text)
        assert "Recorded race" not in text and "[MASK]" not in text
        if file == "fig3_roc_pr":
            assert len(re.findall(r"Fusion-A\s+0\.\d{4}\b", text)) == 4
    reliability = pd.read_csv(figures / "g2_calibration_curve.csv").query('period == "external_validation"')
    assert reliability.n.min() >= 50 and reliability.groupby("model").bin.nunique().eq(10).all()
    for primary_name, delivery_name in (("fig1_workflow", "Fig1_study_flow"), ("fig5_shap_explain", "Fig5_shap_interpretability")):
        for extension in ("png", "pdf"):
            assert checksum(figures / f"{primary_name}.{extension}") == checksum(figures / f"{delivery_name}.{extension}")
    print("7. Figure content and delivery copies passed. Visual inspection is separate.")

    results = paragraphs()
    for name in ("manuscript_draft.md", "supplementary_material.md", "cover_letter.md"):
        content = (MANUSCRIPT / name).read_text(encoding="utf-8")
        assert updated_source(content, results) == content, name
    print("8. Generated numeric claims match the source artifacts.")

    for revised in (main_doc, supplement):
        assert_clean_word(revised)
        sha = checksum(revised)
        for folder in (MANUSCRIPT, ROOT / "outputs/submission"):
            copy = folder / revised.name
            assert checksum(copy) == sha, copy
            assert word_text(copy) == word_text(revised)

    lock = model_lock(run)
    archived = run_manifest(run / "pre_validation_lock.json")
    assert archived["pre_external_lock_sha256"] == lock["pre_external_lock_sha256"]
    assert archived["locked_at_utc"] == lock["locked_at_utc"]
    assert datetime.fromisoformat(lock["locked_at_utc"]) <= datetime.fromisoformat(lock["temporal_scoring_started_at_utc"])
    for name, sha in run_manifest(run / "multimodal_manifest.json")["checkpoint"]["sha256"].items():
        assert checksum(run / "Bio_ClinicalBERT" / name) == sha
    print("9. Word XML, comments, tracked edits, byte-identical copies, and primary artifact hashes passed.")

    cases = run_manifest(run / "g2_shap_cases.json")
    source = tab.read_cohort(tab.EXT_PATH, "external_validation").set_index(evaluate.ID)
    saved = pd.read_parquet(run / "g2_shap_values.parquet").set_index(evaluate.ID)
    feature_map = pd.read_csv(TABLES / "g2_shap_encoded_features.csv")
    cols = feature_map.loc[feature_map.feature_group.eq("ClinicalBERT embedding"), "feature"]
    embedding = saved[cols].sum(axis=1)
    scored = pd.read_parquet(run / "external_predictions.parquet")
    locked = scored.loc[scored.profile.eq("primary") & scored.model.eq("Fusion-A")].set_index(evaluate.ID)
    for label, outcome, correctly_classified in (("typical_severe", 1, True), ("typical_discharged", 0, True),
                                                 ("false_negative", 1, False), ("false_positive", 0, False)):
        record = cases[label]
        candidates = locked.loc[locked.outcome.eq(outcome) &
                                locked.probability.ge(locked.threshold).eq(bool(outcome) == correctly_classified)]
        if label == "typical_severe":
            candidates = candidates.loc[embedding.reindex(candidates.index).gt(0) &
                                        source.Disposition.reindex(candidates.index).isin([2, 4])]
            assert record["embedding_shap"] > 0
        median = candidates.probability.median()
        order = candidates.assign(distance=candidates.probability.sub(median).abs()).sort_values(["distance", evaluate.ID])
        winner = next(key for key in order.index if 5 <= len(evaluate.segment_clinical_spans(source.at[key, tab.TEXT])) <= 8)
        assert str(winner) == str(record[evaluate.ID])
        np.testing.assert_allclose([median, locked.at[winner, "probability"]],
                                   [record["candidate_median_probability"], record["risk"]], atol=1e-12)
        detail = spans.loc[spans.case_type.eq(label)]
        np.testing.assert_allclose(detail.full_probability, record["risk"], atol=1e-12)
        np.testing.assert_allclose(detail.neutral_baseline_probability, record["neutral_baseline_probability"], atol=1e-12)
        if correctly_classified:
            figure = figure_text["fig5_shap_explain"]
            assert f"full risk {record['risk']:.1%}" in figure and f"dev-mean ref {record['neutral_baseline_probability']:.1%}" in figure
            assert f"{record['risk']:.1%} and {record['neutral_baseline_probability']:.1%} ({record['disposition_label'].lower()})" in manuscript_text
    print("10. Phrase-blind median case selection and Fig. 5 dual risk labels passed.")

    sport = strata.loc[strata.profile.eq("primary") & strata.period.eq("external_validation") &
                      strata.analysis.eq("Sport") & strata.model.eq("Fusion-A")].set_index("level")
    inside = []
    outside = []
    for name, row in sport.iterrows():
        covers = [row["delta_ci_low" + suffix] <= 0 <= row["delta_ci_high" + suffix] for suffix in ("", "_vs_lightgbm")]
        assert covers[0] == covers[1]
        (inside if all(covers) else outside).append(name.lower())
    assert set(inside) == {"ice skating", "ice hockey"} and set(outside) == {"snow skiing", "snowboarding"}
    for phrase, names in (("included zero", inside), ("excluded zero", outside)):
        match = re.search(rf"{phrase} for ([a-z ,]+)\.", manuscript_text)
        assert match and set(match[1].split(", ")) == set(names)
    print("11. Sport subgroup prose agrees with both paired confidence intervals.")

    raw = r"\b(?:group_cv_psu|within_psu|dev_2019_2022_sec_stripped|tfidf_svd64_lgbm)\b"
    assert not re.search(raw, supplement_text)
    keys = ["analysis", "profile", "level", "model"]
    assert not extra.duplicated(keys).any()
    supp_tables = Document(supplement).tables
    sensitivities = [t for t in supp_tables if t.cell(0, 0).text == "Analysis group"]
    assert len(sensitivities) == 4
    assert "Group D + " not in supplement_text and "Group D vs Group B" in supplement_text
    workload_table = next(t for t in supp_tables if len(t.columns) == 6 and t.cell(0, 0).text == "Model"
                          and t.cell(0, 1).text == "Threshold")
    for row in workload_table.rows[1:]:
        detected = row.cells[-1].text
        assert all(label in detected for label in ("Adm: ", "; \nXfer: ", "; \nObs: ", "; \nDeath: "))
    print("12. S6 unique rows and descriptive labels, and S7 component separators passed.")

    lexical = extra.loc[extra.profile.eq("tfidf_svd64_lgbm")]
    assert len(lexical) == 3 and lexical.ci_type.eq(evaluate.CLUSTER_CI).all()
    assert LEXICAL_MODEL in supplement_text
    assert lexical.loc[lexical.kind.eq("contrast"), ["auc_delta", "delta_ci_low", "delta_ci_high",
                      "auroc_delta_cluster_ci_low", "auroc_delta_cluster_ci_high"]].notna().all().all()
    pre_scoring = run_manifest(run / "lexical_pre_scoring_lock.json")
    assert "Race" not in pre_scoring["features"]
    assert all(checksum(run / name) == sha for name, sha in pre_scoring["locked_artifacts"].items())
    lexical_oof = pd.read_parquet(run / "tfidf_svd64_lgbm_development_oof.parquet").set_index(evaluate.ID)
    primary_oof = pd.read_parquet(run / "multimodal_development_oof.parquet")
    primary_oof = primary_oof.loc[primary_oof.profile.eq("primary") & primary_oof.model.eq("Fusion-A")].set_index(evaluate.ID)
    pd.testing.assert_series_equal(lexical_oof.fold.sort_index(), primary_oof.fold.sort_index(), check_dtype=False)
    print("13. Lexical baseline, paired comparisons and locked fold alignment passed.")

    s4 = [t for t in supp_tables if t.cell(0, 0).text == "Group" and t.cell(0, 2).text == "Prevalence"]
    assert len(s4) == 2
    oldest = next(row for row in s4[1].rows if row.cells[0].text == "65+")
    assert oldest.cells[2].text == "20.1%" and oldest.cells[7].text == "0.986 / 0.389"
    assert "5.83%" in s4[1].cell(0, 7).text
    print("14. S4 temporal and development threshold metrics passed.")

    abstract = manuscript_text.split("\nAbstract\n", 1)[1].split("\nKeywords\n", 1)[0]
    assert "after initial assessment" not in abstract and "may help calibrate severity comparisons" not in abstract
    assert "lowest temporal validation Brier score" not in manuscript_text
    assert "Hurt et al. examined factors associated with inpatient admission after winter-sport musculoskeletal injury [2]" in manuscript_text
    assert "Hurt et al. examined factors associated with inpatient admission after winter-sport musculoskeletal injury [1, 2, 3, 4]" not in manuscript_text
    assert not re.search(r"Observed: (?:non-)?severe", figure_text["fig5_shap_explain"] + manuscript_text, re.I)
    print("15. Archival framing, selection claims, citation attribution and disposition terminology passed.")


if __name__ == "__main__":
    main()
