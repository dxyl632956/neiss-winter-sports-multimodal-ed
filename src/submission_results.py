"""Populate evidence paragraphs in the Markdown submission from evaluated results."""

import csv
from decimal import Decimal
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs/tables"
MANUSCRIPT = ROOT / "manuscript"
PERIOD = "external_validation"
LEXICAL_MODEL = "TF-IDF (1–2 gram, 64-D SVD) + LightGBM"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def select(rows, **criteria):
    matches = [row for row in rows if all(row.get(key) == value for key, value in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one evidence row for {criteria}, found {len(matches)}")
    return matches[0]


def number(row, key, places=4, sign=False):
    return format(float(row[key]), f"{'+' if sign else ''}.{places}f").replace("-", "−")


def count(row, key):
    value = Decimal(row[key])
    if value != value.to_integral_value():
        raise ValueError(f"Expected an integral count for {key}, found {value}")
    return f"{int(value):,}"


def p(row, key="delong_p"):
    return f"{float(row[key]):.3g}"


def ci(row, lo, hi, places=4):
    return f"{number(row, lo, places)} to {number(row, hi, places)}"


def paragraphs():
    performance = read_rows(TABLES / "table2_model_performance.csv")
    subgroup = read_rows(TABLES / "table3_subgroups_sensitivity.csv")
    extra = read_rows(TABLES / "table_s6_additional_sensitivities.csv")
    inference = read_rows(TABLES / "table2_cluster_bootstrap_ci.csv")
    dca = read_rows(ROOT / "outputs/figures/g2_dca.csv")
    model_root = ROOT / "outputs/models/revision"
    candidate = json.loads((model_root / "g2_evaluation_manifest.json").read_text(encoding="utf-8"))
    decision = candidate["race_exclusion"]
    if not decision["primary_excludes_race"]:
        raise ValueError("Submission requires the single race-excluded primary model")
    featured = "Race excluded"
    case_examples = json.loads((model_root / "g2_shap_cases.json").read_text(encoding="utf-8"))
    primary = select(performance, comparison_role="primary_external")
    baseline = primary["reference_model"]
    structured = select(performance, period=PERIOD, model=baseline)
    development = select(performance, period="development", model="Fusion-A")
    development_ref = select(performance, period="development", model=baseline)
    fusion_b = select(performance, period=PERIOD, model="Fusion-B")
    fusion_xgb = select(performance, period=PERIOD, model="Fusion-A-XGB")
    structured_lgbm = select(performance, period=PERIOD, model="LightGBM")
    text = select(performance, period=PERIOD, model="Text-BioClinicalBERT")
    main_ci, matched, frame_ci = (select(inference, kind="contrast", feature_set=featured, model="Fusion-A",
        reference_model=ref, cluster_definition=cluster) for ref, cluster in (
        (baseline, "PSU"), ("LightGBM", "PSU"), (baseline, "Sampling frame × PSU")))
    matched_xgb = select(inference, kind="contrast", feature_set="Race excluded", model="Fusion-A-XGB",
                         reference_model="XGBoost", cluster_definition="PSU")
    sport_rows = [(name, select(subgroup, period=PERIOD, analysis="Sport", level=name, model="Fusion-A"))
                  for name in ("Snow skiing", "Ice skating", "Ice hockey", "Snowboarding")]
    skiing = sport_rows[0][1]
    def covers_zero(row, suffix=""):
        return float(row["delta_ci_low" + suffix]) <= 0 <= float(row["delta_ci_high" + suffix])

    sports_exclude = [name.lower() for name, row in sport_rows if not any(covers_zero(row, suffix) for suffix in ("", "_vs_lightgbm"))]
    sports_include = [name.lower() for name, row in sport_rows if all(covers_zero(row, suffix) for suffix in ("", "_vs_lightgbm"))]
    sports_mixed = [name.lower() for name, _ in sport_rows if name.lower() not in sports_exclude + sports_include]
    sport_intervals = " ".join(
        f"The paired DeLong 95% CIs {statement} for {', '.join(names)}."
        for statement, names in (("versus both XGBoost and LightGBM excluded zero", sports_exclude),
                                 ("versus both XGBoost and LightGBM included zero", sports_include),
                                 ("differed in whether they included zero by comparator", sports_mixed)) if names
    )
    nearest_name, nearest = min(((name.lower(), float(row["delta_ci_low"])) for name, row in sport_rows
                                 if float(row["delta_ci_low"]) > 0), key=lambda item: item[1], default=("", 0.0))
    if 0 < nearest < .001:
        sport_intervals += f" The lower bound for {nearest_name} versus XGBoost was close to zero ({nearest:.4f})."
    sport_intervals += " These subgroup comparisons were exploratory and used unadjusted intervals."
    old = select(subgroup, period=PERIOD, analysis="Age_Group", level="65+", model="Fusion-A")
    hospital_new, hospital_overlap = (select(extra, analysis="Hospital overlap", level=level, model="Fusion-A",
        feature_set=featured) for level in ("Newly sampled hospitals (PSU proxy)", "Overlapping hospitals"))
    year_23, years_24_25 = (select(extra, analysis="Sampling-frame period", level=level, model="Fusion-A",
        feature_set=featured) for level in ("2023 (pre-redesign frame)", "2024–2025 (revised hospital frame)"))
    fracture, other, organ = (select(extra, analysis="Primary diagnosis", level=level, model="Fusion-A",
        feature_set=featured) for level in ("Fracture (code 57)", "Other/not stated (code 71)",
                                         "Internal organ injury / concussion (codes 62 and 52)"))
    strict, triage, strict_triage, mechanisms, late_development = (
        select(subgroup, period=PERIOD, profile=profile, model="Fusion-A")
        for profile in ("strict", "triage", "strict_triage", "mech_only_text", "dev_2019_2022"))
    late_text = select(subgroup, period=PERIOD, profile="dev_2019_2022", model="Text-BioClinicalBERT")
    weighted, weighted_ref = (select(extra, analysis="Survey-weighted", model=model, feature_set=featured)
                              for model in ("Fusion-A", baseline))
    race_free_full = select(read_rows(model_root / "validation/tables/table2_model_performance.csv"),
                            period=PERIOD, model="Fusion-A")
    audits = read_rows(TABLES / "table_s2_leakage_audit_summary.csv")
    audit = select(audits, period="overall")
    rules = read_rows(TABLES / "table_s2d_locking_and_rule_audit.csv")[0]
    fits = json.loads((model_root / "multimodal_manifest.json").read_text(encoding="utf-8"))["models"]
    primary_fit = select(fits, profile="primary", name="Fusion-A")
    fairness = select(read_rows(TABLES / "table_s5_fairness_hospital_strata.csv"), level="Black/African American")
    race_missing = select(read_rows(TABLES / "table_s1_split_comparison.csv"), characteristic="Recorded race", level="Not stated")
    high_scores = read_rows(ROOT / "docs/high_score_leakage_recheck.csv")
    matches = sum(bool(row["matched_terms"]) for row in high_scores)
    formats = read_rows(TABLES / "table_s2c_narrative_length_dx_stats.csv")
    national = read_rows(TABLES / "table1_baseline.csv")
    all_visits = select(national, outcome_group="Overall", characteristic="Total")
    severe_visits = select(national, outcome_group="Severe outcome", characteristic="Total")
    skiing_national = select(national, outcome_group="Severe outcome", characteristic="Sport", level="Snow skiing")
    annual = read_rows(ROOT / "outputs/figures/fig2_trend_data.csv")
    visits_19, visits_20 = (select(annual, period="Annual", level=year, series="ED visits") for year in ("2019", "2020"))
    severe_19, severe_20 = (select(annual, period="Annual", level=year, series="Severe outcome") for year in ("2019", "2020"))
    ingestion = read_rows(ROOT / "docs/g1_ingestion_audit.csv")
    median_chars = ", ".join(number(row, "characters_median", 0) for row in formats)
    dx_rates = ", ".join(f"{number(row, 'dx_percent', 1)}%" for row in formats)
    net = {model: ", ".join(number(next(row for row in dca if row["period"] == PERIOD and row["model"] == model
        and abs(float(row["threshold"]) - threshold) < 1e-8), "model_net_benefit", 5) for threshold in (.05, .10, .20))
        for model in ("Fusion-A", baseline)}

    def cluster_sentence(row):
        return (f"ΔAUROC {number(row, 'auroc_delta', 5, True)}, DeLong *p* = {p(row)}, hospital-clustered 95% CI "
                f"{ci(row, 'auroc_delta_cluster_ci_low', 'auroc_delta_cluster_ci_high', 5)}, bootstrap *p* = {p(row, 'auroc_delta_cluster_p')}")

    def paired(row, name="auroc", places=4):
        return (f"{number(row, name + '_delta', places, True)} (95% CI "
                f"{ci(row, name + '_delta_cluster_ci_low', name + '_delta_cluster_ci_high', places)})")

    group_xgb, group_lgbm = (select(extra, profile="group_cv_psu", kind="contrast", reference_model=model)
                             for model in ("XGBoost", "LightGBM"))
    within, adjusted = (select(extra, profile=profile, kind="contrast", reference_model="XGBoost")
                        for profile in ("within_psu", "stratum_adjusted"))
    probe = select(extra, profile="stratum_probe")
    ladder = {(classifier, group): select(extra, profile="secondary_injury_ladder", classifier=classifier,
              model=f"Group {group}", kind="contrast") for classifier in ("LightGBM", "XGBoost") for group in ("C", "D")}
    late_c = ladder["LightGBM", "C"]
    earliest, inpatient = (select(subgroup, period=PERIOD, profile=profile, model="Fusion-A")
                           for profile in ("strict_triage_no_bp", "admission_only"))
    workload = read_rows(TABLES / "table_s7a_workload_thresholds.csv")
    alerts = select(workload, kind="workload", model="Fusion-A", threshold_label="Development Youden")
    alerts_20 = select(workload, kind="workload", model="Fusion-A", threshold_label="20%")
    nb_20 = [select(workload, kind="contrast", reference_model=model, threshold_label="20%")
             for model in ("XGBoost", "LightGBM")]
    race_included = select(extra, profile="with_race", model="Fusion-A")
    lexical = select(extra, analysis="Text representation baseline", kind="performance", model=LEXICAL_MODEL)
    lexical_vs_lgbm = select(extra, analysis="Text representation baseline", kind="contrast",
                              model=LEXICAL_MODEL, reference_model="LightGBM")
    fusion_vs_lexical = select(extra, analysis="Text representation baseline", kind="contrast",
                               model="Fusion-A", reference_model=LEXICAL_MODEL)
    case_event, case_routine = (case_examples[key] for key in ("typical_severe", "typical_discharged"))
    lexical_result = (
        f"The {LEXICAL_MODEL} model reached temporal AUROC {number(lexical, 'auroc')} "
        f"(PSU 95% CI {ci(lexical, 'auroc_cluster_ci_low', 'auroc_cluster_ci_high')}). The ΔAUROC versus "
        f"structured LightGBM was {number(lexical_vs_lgbm, 'auc_delta', 4, True)} "
        f"(paired DeLong 95% CI {ci(lexical_vs_lgbm, 'delta_ci_low', 'delta_ci_high')}). "
        f"Fusion-A versus the lexical model yielded ΔAUROC {number(fusion_vs_lexical, 'auc_delta', 4, True)} "
        f"(paired DeLong 95% CI {ci(fusion_vs_lexical, 'delta_ci_low', 'delta_ci_high')}, PSU 95% CI "
        f"{ci(fusion_vs_lexical, 'auroc_delta_cluster_ci_low', 'auroc_delta_cluster_ci_high')}; "
        "Additional file 1, Supplementary Table S6)."
    )
    low, high = (float(fusion_vs_lexical[f"auroc_delta_cluster_ci_{bound}"]) for bound in ("low", "high"))
    if low > 0:
        contextual = "The contextual embedding improved discrimination beyond the compressed lexical features in this evaluation."
    elif high < 0:
        contextual = "The compressed lexical model had the higher AUROC in this evaluation."
    else:
        contextual = "The hospital-cluster interval for the contextual-versus-lexical contrast included zero."
    lexical_interpretation = (
        "Compared with coded variables alone, the lexical model yielded a small positive ΔAUROC with an interval spanning zero. "
        + contextual
    )
    errors = read_rows(TABLES / "table_s7b_error_cases.csv")
    def strongest_span(label):
        rows = [r for r in errors if r["case_type"] == label]
        return max(rows, key=lambda row: abs(float(row["span_shapley"])))["span_text"].strip(" ,.;")
    benefit = []
    for ref in ("XGBoost", "LightGBM"):
        values = []
        for t in ("5%", "10%", "20%"):
            row = select(workload, kind="contrast", reference_model=ref, threshold_label=t)
            values.append(f"{t}: {number(row, 'net_benefit_delta_per_1000', 2, True)} (95% CI "
                          f"{ci(row, 'net_benefit_delta_per_1000_ci_low', 'net_benefit_delta_per_1000_ci_high', 2)})")
        benefit.append(f"versus {ref}, " + ", ".join(values))
    hospital_amounts = candidate["cluster_bootstrap"]
    audit_table = ["| Audit measure | Development | Temporal validation | Total |", "| --- | --- | --- | --- |"]
    for key, label in (("audit_n", "Narratives sampled"), ("audit_events", "Sampled events"), ("audit_non_events", "Sampled non-events"),
                       ("initial_pass", "Initial pass"), ("initial_pass_with_fix", "Initial pass with requested fix"),
                       ("other_or_unreviewed", "Other status or unreviewed"), ("changed_since_reviewed_snapshot", "Text changed since review snapshot"),
                       ("sample_redacted_current", "Sampled narratives triggering final scrubber"),
                       ("sample_clean_blank_current", "Sampled narratives blank after final scrubbing"),
                       ("cohort_n", "All eligible narratives"), ("cohort_redacted_current", "Eligible narratives triggering final scrubber"),
                       ("cohort_clean_blank_current", "Eligible narratives blank after final scrubbing")):
        audit_table.append("| " + " | ".join([label, *(row[key] for row in audits)]) + " |")

    advanced = (
        f"In hospital-grouped development validation, the observed differences favored Fusion-A by {paired(group_xgb)} versus XGBoost "
        f"and {paired(group_lgbm)} versus LightGBM. In temporal validation, the within-PSU difference versus XGBoost was "
        f"{paired(within)} across {count(within, 'clusters')} eligible clusters. With hospital size and type included in both models, "
        f"the difference versus XGBoost was {paired(adjusted)}. The text-only hospital-stratum probe achieved macro-F1 "
        f"{number(probe, 'macro_f1', 3)} and balanced accuracy {number(probe, 'balanced_accuracy', 3)}. These comparisons "
        "test how much of the observed text increment depends on hospital mix or recorded hospital size. Public PSU codes "
        "do not identify individual coders.\n\n"
        "After adding secondary diagnosis and body part, " + " ".join(
            f"{classifier} yielded C versus B ΔAUROC {paired(ladder[classifier, 'C'])} and ΔAP {paired(ladder[classifier, 'C'], 'auprc')}. "
            f"After removing diagnostic and imaging terms, D versus B yielded ΔAUROC {paired(ladder[classifier, 'D'])} and ΔAP "
            f"{paired(ladder[classifier, 'D'], 'auprc')}." for classifier in ("LightGBM", "XGBoost")) +
        f" With age, sex and sport as the only coded inputs, the strict narrative model yielded AUROC {number(earliest, 'auroc')} "
        f"and ΔAUROC {number(earliest, 'auc_delta', 4, True)} versus XGBoost. For admission or fatality only, Fusion-A yielded "
        f"AUROC {number(inpatient, 'auroc')} and ΔAUROC {number(inpatient, 'auc_delta', 4, True)} versus XGBoost."
    )

    utility = (f"At the development Youden threshold, Fusion-A generated {number(alerts, 'alerts_per_1000', 1)} alerts per 1,000 visits, "
        f"including {number(alerts, 'tp_per_1000', 1)} true positives and {number(alerts, 'fp_per_1000', 1)} false positives. It missed "
        f"{number(alerts, 'fn_per_1000', 1)} events per 1,000 visits. It captured " + ", ".join(
            f"{count(alerts, key + '_captured')}/{count(alerts, key + '_n')} {label} ({float(alerts[key + '_sensitivity']):.1%})"
            for key, label in (("admitted", "admissions"), ("transferred", "transfers"), ("observation", "observation visits"))) +
        f", and {count(alerts, 'fatality_captured')}/{count(alerts, 'fatality_n')} fatalities. The paired ΔAP was {paired(main_ci, 'auprc')} "
        f"versus XGBoost and {paired(matched, 'auprc')} versus LightGBM. Added net true positives per 1,000 visits were " +
        " and ".join(benefit) + ". Supplementary Table S7 gives threshold-specific workload and predictive values.")

    clinical_sensitivity = (
        f"Fusion-A achieved an AUROC of {number(strict, 'auroc')} after excluding visits that ended in observation "
        f"and {number(triage, 'auroc')} after truncating narratives at the DX marker. In the strict pre-diagnostic refit "
        f"Fusion-A achieved an AUROC of {number(strict_triage, 'auroc')} and exceeded the "
        f"corresponding structured model by {number(strict_triage, 'auc_delta', 4, True)}. "
        "In a separate analysis, we retained the coded diagnosis and removed recognized diagnostic "
        "and imaging terms from the narrative. The remaining description of injury mechanism and symptoms preserved about "
        f"half the gain in discrimination seen with the full narrative (ΔAUROC {number(mechanisms, 'auc_delta', 4, True)}, "
        f"DeLong *p* = {p(mechanisms)}, compared with {number(race_free_full, 'auc_delta', 4, True)} for the full narrative). "
        "Across the coded diagnosis subgroups, the largest gain was in visits coded for internal organ injury or concussion "
        f"(codes 62 and 52, ΔAUROC {number(organ, 'auc_delta', 4, True)}, DeLong *p* = {p(organ)}). The estimates also favored "
        f"Fusion-A for fracture (ΔAUROC {number(fracture, 'auc_delta', 4, True)}, DeLong *p* = {p(fracture)}) and other or "
        f"unspecified diagnosis (ΔAUROC {number(other, 'auc_delta', 4, True)}, DeLong *p* = {p(other)}). Both estimates "
        "had limited precision, and their confidence intervals included zero."
    )

    return {
        "abstract_methods": (
            f"We analyzed {count(all_visits, 'n')} archived US NEISS ED visits for snow skiing, snowboarding, ice skating, and ice hockey, "
            f"developing models with stratified fivefold cross-validation and Platt calibration in 2016–2022 "
            f"({count(development, 'n')} visits, {count(development, 'events')} events) and re-evaluating the 2023–2025 temporal cohort "
            f"({count(primary, 'n')} visits, {count(primary, 'events')} events). Non-routine disposition comprised admission, transfer, "
            "observation, or fatality versus treated-and-released discharge. The primary LightGBM fusion model (Fusion-A) combined 64 principal "
            "components of frozen Bio_ClinicalBERT embeddings with seven coded predictors (age, sex, sport, primary body part, primary diagnosis, "
            "injury location, and treatment month, excluding recorded race), compared against coded-only models using paired DeLong tests and "
            "2,000 hospital PSU bootstrap resamples."
        ),
        "abstract": (
            f"Fusion-A achieved temporal AUROC {number(primary, 'auroc')} (hospital PSU 95% CI "
            f"{ci(primary, 'auroc_cluster_ci_low', 'auroc_cluster_ci_high')}), AP {number(primary, 'auprc')}, and Brier score "
            f"{number(primary, 'brier', 5)}. ΔAUROC was {paired(main_ci)} versus XGBoost (AUROC {number(structured, 'auroc')}) "
            f"and {paired(matched)} versus LightGBM (AUROC {number(structured_lgbm, 'auroc')}). Within-PSU ΔAUROC was {paired(within)} "
            f"versus XGBoost, and stratum-adjusted ΔAUROC was {number(adjusted, 'auroc_delta', 4, True)} versus XGBoost. "
            f"With admission or fatality as the outcome, AUROC was {number(inpatient, 'auroc')} and ΔAUROC "
            f"was {number(inpatient, 'auc_delta', 4, True)} versus XGBoost. In grouped development validation, ΔAUROC was {paired(group_xgb)} versus XGBoost and "
            f"{paired(group_lgbm)} versus LightGBM. The new PSU-code subset had {count(hospital_new, 'events')} events "
            f"(ΔAUROC {number(hospital_new, 'auc_delta', 4, True)} versus XGBoost, DeLong 95% CI "
            f"{ci(hospital_new, 'delta_ci_low', 'delta_ci_high')}). With secondary diagnosis and body part held fixed, ΔAUROC "
            f"was {paired(late_c)} versus structured LightGBM. AUROC was {number(mechanisms, 'auroc')} with diagnostic and "
            f"imaging terms removed from the narrative. Strict pre-diagnostic AUROC was {number(strict_triage, 'auroc')} "
            f"and fell to {number(earliest, 'auroc')} when primary body part was also withheld."
        ),
        "narratives": f"The cleaner redacted {count(audit, 'cohort_redacted_current')} of {count(audit, 'cohort_n')} narratives ({100*int(audit['cohort_redacted_current'])/int(audit['cohort_n']):.2f}%). Median cleaned lengths were {median_chars} characters in 2016–2018, 2019–2022, and 2023–2025, respectively. The corresponding DX-marker rates were {dx_rates}. The high-score review flagged {matches} of {len(high_scores)} narratives under the expanded term screen (Supplementary Table S2).",
        "cohort": f"Of {sum(int(row['raw_n']) for row in ingestion):,} NEISS records, {sum(int(row['product_match_n']) for row in ingestion):,} matched an eligible sport and {sum(int(row['excluded_6_n']) for row in ingestion):,} were excluded, all coded as leaving before completion of care or against medical advice. The analytic cohort comprised {count(all_visits, 'n')} visits and {count(severe_visits, 'n')} non-routine dispositions (Fig. 1 and Table 1). The development cohort had {count(development, 'events')} events among {count(development, 'n')} visits ({float(development['prevalence']):.2%}). Temporal validation had {count(primary, 'events')} events among {count(primary, 'n')} visits ({float(primary['prevalence']):.2%}). A total of {count(rules, 'multi_sport_n')} visits ({number(rules, 'multi_sport_percent', 2)}%) carried at least two distinct target product codes. The snowshoe search matched {count(rules, 'snowshoe_n')} of {count(rules, 'skiing_n')} code-3283 visits ({number(rules, 'snowshoe_percent', 2)}%).",
        "national": f"The cumulative 10-year weighted national estimate (2016–2025) was {float(all_visits['estimate']):,.0f} eligible emergency department visits (95% CI {float(all_visits['ci_low']):,.0f} to {float(all_visits['ci_high']):,.0f}), including {float(severe_visits['estimate']):,.0f} non-routine dispositions (95% CI {float(severe_visits['ci_low']):,.0f} to {float(severe_visits['ci_high']):,.0f}). Across 2016–2025, snow skiing accounted for {number(skiing_national, 'percent', 1)}% of weighted non-routine dispositions (design-based 95% CI {number(skiing_national, 'percent_ci_low', 1)}% to {number(skiing_national, 'percent_ci_high', 1)}%). CPSC instability criteria flagged the weighted skiing numerator (CV {float(skiing_national['cv']):.1%}). Concentration of skiing visits within the hospital sample can widen design-based intervals (Table 1). Winter contributed the largest share of the cumulative 2016–2025 seasonal totals. Fig. 2 shows mean annual visits by season. Annual estimates fell from {float(visits_19['estimate']):,.0f} visits in 2019 to {float(visits_20['estimate']):,.0f} in 2020, while the estimated non-routine disposition proportion rose from {number(severe_19, 'percent', 2)}% to {number(severe_20, 'percent', 2)}%. This comparison is descriptive and the 2020 non-routine estimate was flagged as unstable (Fig. 2).",
        "performance": f"Development AUROC was {number(development, 'auroc')} for Fusion-A and {number(development_ref, 'auroc')} for {baseline}. On temporal validation the corresponding values were {number(primary, 'auroc')} and {number(structured, 'auroc')}, with AP of {number(primary, 'auprc')} and {number(structured, 'auprc')}. The paired Fusion-A contrast against {baseline} was {cluster_sentence(main_ci)}. The matched LightGBM contrast was {cluster_sentence(matched)}. Grouping PSUs by sampling-frame period yielded a primary interval of {ci(frame_ci, 'auroc_delta_cluster_ci_low', 'auroc_delta_cluster_ci_high', 5)}. In the matched replication, Fusion-A-XGB improved on structured XGBoost ({cluster_sentence(matched_xgb)}). Fusion-B yielded an AUROC of {number(fusion_b, 'auroc')} (Table 2 and Fig. 3).\n\nFusion-A had a Brier score of {number(primary, 'brier', 5)}, joint calibration intercept of {number(primary, 'calibration_intercept', 3)}, slope of {number(primary, 'calibration_slope', 3)}, and calibration-in-the-large of {number(primary, 'calibration_in_large', 3, True)}. For the text-only model the calibration-in-the-large was {number(text, 'calibration_in_large', 3, True)}, indicating average underprediction. Fusion-A sensitivity and specificity were {float(primary['sensitivity']):.1%} and {float(primary['specificity']):.1%}. Net benefits at 5%, 10%, and 20% were {net['Fusion-A']} for Fusion-A and {net[baseline]} for {baseline} (Fig. 4).",
        "sensitivities": f"Non-routine disposition rates were {', '.join(f'{float(row["prevalence"]):.2%} for {name.lower()} ({row["events"]}/{count(row, "n")})' for name, row in sport_rows)}. Exploratory Fusion-A AUROC differences were {', '.join(f'{number(row, "auc_delta", 4, True)} for {name.lower()}' for name, row in sport_rows)}. {sport_intervals} For visits aged 65 years or older, prevalence was {float(old['prevalence']):.1%}, sensitivity was {float(old['sensitivity']):.1%} and specificity was {float(old['specificity']):.1%} at the locked development threshold (Table 3; Additional file 1, Supplementary Table S4).\n\nThe {hospital_amounts['new_psus']} newly observed PSU codes covered {count(hospital_new, 'n')} visits and {count(hospital_new, 'events')} events. In this subset, Fusion-A AUROC was {number(hospital_new, 'auroc')} and the difference from {baseline} was {number(hospital_new, 'auc_delta', 4, True)} (95% CI {ci(hospital_new, 'delta_ci_low', 'delta_ci_high')}). In the {hospital_amounts['overlap_psus']} overlapping PSUs ({count(hospital_overlap, 'n')} visits), the difference was {number(hospital_overlap, 'auc_delta', 4, True)}. It was {number(year_23, 'auc_delta', 4, True)} in 2023 and {number(years_24_25, 'auc_delta', 4, True)} in 2024–2025. Survey-weighted AUROCs were {number(weighted, 'auroc')} for Fusion-A and {number(weighted_ref, 'auroc')} for {baseline}.\n\n{clinical_sensitivity}\n\nAfter refitting on 2019–2022 alone, Fusion-A reached a temporal AUROC of {number(late_development, 'auroc')}. Text-only calibration-in-the-large changed from {number(text, 'calibration_in_large', 3, True)} to {number(late_text, 'calibration_in_large', 3, True)}, with a temporal AUROC of {number(late_text, 'auroc')}. The sensitivity model including recorded race had a temporal AUROC of {number(race_included, 'auroc')} (Additional file 1, Supplementary Table S6).\n\n{lexical_result}",
        "explanations": (
            "Primary diagnosis, the ClinicalBERT embedding and primary body part had the highest mean absolute grouped SHAP "
            "contributions (Fig. 5). For the two illustrative visits, the full-narrative and development-mean embedding reference "
            f"risks were {case_event['risk']:.1%} and {case_event['neutral_baseline_probability']:.1%} "
            f"({case_event['disposition_label'].lower()}) and {case_routine['risk']:.1%} and "
            f"{case_routine['neutral_baseline_probability']:.1%} ({case_routine['disposition_label'].lower()}). "
            "Supplementary Table S7b shows attributions for the median-ranked false-negative and false-positive examples. "
            "The research prototype presents the locked estimates and grouped contributions for reproducibility."
        ),
        "discussion_main": (
            f"Adding a clinical narrative embedding improved discrimination in the archived temporal cohort. Fusion-A's Brier "
            f"score ({number(primary, 'brier', 5)}) was lower than each single-modality model and close to the exploratory "
            f"matched-XGBoost fusion model ({number(fusion_xgb, 'brier', 5)}). The incremental discrimination was modest."
        ),
        "discussion_robustness": (
            f"The hospital-grouped development estimates ({paired(group_lgbm)} versus LightGBM and {paired(group_xgb)} versus "
            f"XGBoost) and the {count(hospital_new, 'events')}-event new PSU-code subset were imprecise. The within-PSU "
            f"({paired(within)} versus XGBoost) and stratum-adjusted ({paired(adjusted)} versus XGBoost) results suggest "
            f"the narrative carried information within hospitals as well as across them. The stratum probe had balanced "
            f"accuracy {number(probe, 'balanced_accuracy', 3)} and McFadden pseudo-R² {number(probe, 'mcfadden_pseudo_r2', 3)}. "
            "These analyses cannot separate injury acuity from all differences in local documentation and disposition practice. "
            "Use at a new site would require local validation and assessment of calibration.\n\n"
            f"The admission-or-fatality sensitivity retained a gain (AUROC {number(inpatient, 'auroc')}, ΔAUROC "
            f"{number(inpatient, 'auc_delta', 4, True)} versus XGBoost) after transfers and observation were removed. "
            "Full narrative text improved AUROC with both classifiers after adding secondary injury fields. Removing diagnostic "
            f"and imaging terms reduced the increments (LightGBM {paired(ladder['LightGBM', 'D'])}; XGBoost "
            f"{paired(ladder['XGBoost', 'D'])}). {lexical_interpretation}\n\n"
            f"At the development Youden threshold ({float(alerts['threshold']):.2%}), Fusion-A would alert on "
            f"{number(alerts, 'alerts_per_1000', 1)} visits per 1,000, requiring {number(alerts, 'nne', 2)} reviews per true event "
            f"detected, with {float(alerts['sensitivity']):.1%} composite sensitivity. At 20%, it would alert on "
            f"{number(alerts_20, 'alerts_per_1000', 1)} visits per 1,000, with {float(alerts_20['sensitivity']):.1%} sensitivity. "
            f"Incremental net benefit at 20% was {number(nb_20[0], 'net_benefit_delta_per_1000', 2, True)} versus XGBoost and "
            f"{number(nb_20[1], 'net_benefit_delta_per_1000', 2, True)} versus LightGBM per 1,000 visits. The corresponding "
            "intervals at 5% and 10% included zero. In Supplementary Table S7b, influential archival spans included "
            f"“{strongest_span('false_negative')}” in the missed event and “{strongest_span('false_positive')}” in the false alert. "
            "These examples illustrate heterogeneous documentation and model errors. Phrase attributions describe prediction changes."
        ),
        "advanced": advanced,
        "utility": utility,
        "rule_audit": f"Tightening the observation abbreviation rules changed {rules['changed_n']} narratives and reduced the number redacted from {rules['previous_redacted']} to {rules['current_redacted']}. The prior broad pattern matched non-observation words in {rules['old_obs_false_hit_records']} records. It matched {', '.join(f'{key} ({value})' for key, value in json.loads(rules['old_obs_false_hit_terms']).items())}. The update changed {rules['changed_audit_n']} of the original {audit['audit_n']} audited narratives. At the {formats[0]['encoder_token_limit']}-token limit, no narratives were truncated. The full cohort contained {rules['multi_sport_n']} multi-sport product conflicts ({number(rules, 'multi_sport_percent', 2)}%). Snowshoe wording appeared in {rules['snowshoe_n']} of {rules['skiing_n']} code-3283 visits.",
        "audit_counts": "\n".join(audit_table),
        "model_params": f"The 64 components retained {float(primary_fit['pca_explained_variance_ratio']):.1%} of development embedding variance. The locked calibration was logit(p) = {primary_fit['platt']['intercept']:.8f} + {primary_fit['platt']['slope']:.8f} × logit(raw p). The development Youden threshold was {primary_fit['threshold']:.7f}. The empty clinical-span coalition uses the mean development embedding. The lock includes the SHA-256 of that vector.",
        "fairness_discussion": f"Recorded race was left out of the primary model because the recorded category can reflect access, referral or coding practices, and was unrecorded for {number(race_missing, 'development_percent', 1)}% of development and {number(race_missing, 'external_validation_percent', 1)}% of validation visits. In the validation audit, the Black/African American group had {count(fairness, 'events')} events and a false-negative rate of {float(fairness['fnr']):.1%} at the locked threshold (Wilson 95% CI {float(fairness['fnr_ci_low']):.1%}–{float(fairness['fnr_ci_high']):.1%}). The small event count limits precision. The results warrant separate assessment of subgroup calibration and missed events before decisions about use.",
        "high_score_audit": f"The additional high-score screen covered {len(high_scores)} distinct temporal validation narratives. The expanded word list matched {matches} of those records. The scope of this check was limited to recognizable disposition and treatment wording in the screened records.",
        "cover": (
            f"We analyzed {count(audit, 'cohort_n')} archived emergency visits associated with snow skiing, snowboarding, ice "
            "skating, and ice hockey in the US National Electronic Injury Surveillance System. We asked how much free-text "
            "narratives add to retrospective comparison of disposition patterns and risk adjustment for injury surveillance. "
            "This study is relevant to surveillance epidemiologists, winter-venue medical and ski-patrol teams studying downstream "
            "care, and emergency medicine researchers.\n\n"
            "Models and calibration were fitted in 2016–2022, and the previously examined 2023–2025 cohort was re-evaluated "
            "under the revised protocol. Sensitivity analyses tested reduced diagnostic text and coded inputs, hospital grouping "
            "and stratum, richer secondary injury coding, and a matched lexical baseline. Fusion-A improved on "
            f"{baseline} ({cluster_sentence(main_ci)}). The preserved within-hospital signal and uncertain grouped-hospital "
            "contrasts motivate further validation for new hospitals. The study addresses archival surveillance and the "
            "requirements for subsequent prospective evaluation."
        ),
    }


def updated_source(source, replacements):
    for key, value in replacements.items():
        if f"<!-- evidence:{key} -->" not in source:
            continue
        source, changed = re.subn(rf"(<!-- evidence:{key} -->).*?(<!-- /evidence:{key} -->)",
                                  lambda match: f"{match[1]}\n{value}\n{match[2]}", source, flags=re.S)
        if changed != 1:
            raise ValueError(f"Invalid evidence block for {key}")
    return source


def refresh_sources():
    replacements = paragraphs()
    for name in ("manuscript_draft.md", "supplementary_material.md", "cover_letter.md"):
        path = MANUSCRIPT / name
        text = path.read_text(encoding="utf-8")
        path.write_text(updated_source(text, replacements), encoding="utf-8")
