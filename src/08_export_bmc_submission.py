"""Build the editable BMC manuscript and Additional file 1 from project sources."""

import argparse
from collections import defaultdict
import csv
import json
from decimal import Decimal
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Inches, Pt, RGBColor

from submission_results import count, refresh_sources


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "manuscript"
TABLES = ROOT / "outputs/tables"
INLINE = re.compile(
    r"(?P<todo>\[AUTHOR_TODO(?::[^\]]*)?\])|"
    r"\[(?P<label>[^\]]+)\]\((?P<url>[^)]+)\)|"
    r"\*\*(?P<bold>[^*]+)\*\*|\*(?P<italic>[^*]+)\*|"
    r"`(?P<code>[^`]+)`"
)
MODEL_LABELS = {"LR": "Logistic regression", "RF": "Random forest"}
PERIODS = {"development": "Development, 2016–2022", "external_validation": "Temporal validation, 2023–2025"}
AGE_ORDER = ("< 10", "10-17", "18-34", "35-49", "50-64", "65+")


def element(parent, name, **attributes):
    item = OxmlElement(f"w:{name}")
    for key, value in attributes.items():
        item.set(qn(f"w:{key}"), str(value))
    parent.append(item)
    return item


def text_style(style, family="Times New Roman", size=12):
    style.font.name = family
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor.from_string("000000")
    fonts = style.element.get_or_add_rPr().rFonts
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn(f"w:{key}"), None)
    for key in ("eastAsia", "cs"):
        fonts.set(qn(f"w:{key}"), family)


def document(title, primary):
    doc = Document()
    doc.core_properties.title = title
    doc.core_properties.subject = "Research article" if primary else "Supplementary material"
    doc.core_properties.author = ""
    doc.core_properties.comments = ""
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    section.footer_distance = Inches(.52)
    if primary:
        # Word displays continuous line numbering in the margin. Table cells suppress it.
        number = element(section._sectPr, "lnNumType", countBy=1, start=0, restart="continuous")
        section._sectPr.pgMar.addnext(number)

    for name in ("Normal", "Title", "Heading 1", "Heading 2", "Caption", "Footer"):
        text_style(doc.styles[name])
    normal = doc.styles["Normal"].paragraph_format
    normal.line_spacing = 2.0 if primary else 1.15
    normal.space_after = Pt(5)
    for name, size in (("Title", 16), ("Heading 1", 14), ("Heading 2", 12)):
        style = doc.styles[name]
        text_style(style, size=size)
        style.font.bold = True
        style.font.italic = False
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.line_spacing = 1.16
        style.paragraph_format.space_before = Pt(9 if name != "Title" else 0)
        style.paragraph_format.space_after = Pt(5)
        for border in style.element.xpath("./w:pPr/w:pBdr"):
            border.getparent().remove(border)
    for name, family, size in (("BMC Table", "Times New Roman", 9.5),
                               ("BMC Table Note", "Times New Roman", 10),
                               ("BMC Code", "Courier New", 8),
                               ("BMC Reference", "Times New Roman", 12)):
        style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        text_style(style, family, size)
        style.paragraph_format.space_after = Pt(0 if name in ("BMC Table", "BMC Code") else 5)
        style.paragraph_format.line_spacing = 2.0 if name == "BMC Reference" and primary else 1.08
    ref = doc.styles["BMC Reference"].paragraph_format
    ref.left_indent = Inches(.35)
    ref.first_line_indent = Inches(-.35)
    ref.keep_together = True
    doc.styles["BMC Reference"].paragraph_format.tab_stops.add_tab_stop(Inches(.35))
    if primary:
        doc.styles["BMC Table"].paragraph_format.line_spacing = 1.02
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Page ")
    field = element(footer._p, "fldSimple", instr="PAGE")
    element(element(field, "r"), "t").text = "1"
    return doc


def hyperlink(paragraph, label, url):
    relation = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = element(paragraph._p, "hyperlink")
    link.set(qn("r:id"), relation)
    run = element(link, "r")
    element(element(run, "rPr"), "color", val="000000")
    element(run, "t").text = label


def inlines(paragraph, value):
    start = 0
    for match in INLINE.finditer(value):
        paragraph.add_run(value[start:match.start()])
        kind = match.lastgroup
        if kind == "url":
            label, url = match.group("label", "url")
            if url.startswith(("https://", "http://")):
                hyperlink(paragraph, label, url)
            elif url.startswith(("../src/", "../docs/", "../outputs/", "../app/")):
                name = Path(url).name
                paragraph.add_run(label if re.search(r"\bg[1-4](?:\b|_)", url, re.I) else f"{label} ({name})")
            else:
                paragraph.add_run(label)
        else:
            run = paragraph.add_run(match[kind])
            if kind == "todo":
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif kind == "code":
                run.font.name = "Courier New"
            else:
                setattr(run, kind, True)
        start = match.end()
    paragraph.add_run(value[start:])


def paragraph(doc, value, style=None):
    result = doc.add_paragraph(style=style)
    inlines(result, value)
    return result


def three_line_table(doc, columns, rows, widths, numeric=(), size=9.5):
    table = doc.add_table(rows=1, cols=len(columns))
    table.autofit = False
    borders = element(table._tbl.tblPr, "tblBorders")
    for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
        outer = side in ("top", "bottom")
        element(borders, side, val="single" if outer else "nil", sz=8 if outer else 0, color="000000")
    margins = element(table._tbl.tblPr, "tblCellMar")
    for side, value in (("top", 26), ("bottom", 26), ("left", 42), ("right", 42)):
        element(margins, side, w=value, type="dxa")
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)

    def write(row, values, head=False):
        properties = row._tr.get_or_add_trPr()
        element(properties, "cantSplit")
        if len(values) == 1 and not head:
            row.cells[0].merge(row.cells[-1])
            cells = [row.cells[0]]
        else:
            cells = row.cells
            for cell, width in zip(cells, widths):
                cell.width = Inches(width)
        for index, (cell, value) in enumerate(zip(cells, values)):
            p = cell.paragraphs[0]
            p.style = "BMC Table"
            p.paragraph_format.keep_with_next = head or len(values) == 1
            element(p._p.get_or_add_pPr(), "suppressLineNumbers")
            if index in numeric:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            inlines(p, str(value))
            for run in p.runs:
                run.font.size = Pt(size)
                if head or len(values) == 1:
                    run.bold = True
            if head:
                cell_borders = element(cell._tc.get_or_add_tcPr(), "tcBorders")
                element(cell_borders, "bottom", val="single", sz=5, color="000000")
        if head:
            element(properties, "tblHeader")

    write(table.rows[0], columns, head=True)
    for values in rows:
        write(table.add_row(), values)
    return table


def csv_rows(name):
    with (TABLES / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metric(row, key, places):
    value = row.get(key)
    return format(Decimal(value), f".{places}f").replace("-", "−") if value else "—"


def interval(row, low, high, places):
    if not row.get(low):
        return "—"
    return f"{metric(row, low, places)}–{metric(row, high, places)}"


def p_value(row, key="delong_p"):
    value = row.get(key)
    return format(Decimal(value), ".3g") if value else "—"


def table1(doc):
    groups = ("Overall", "Discharged", "Severe outcome")
    nodes = defaultdict(dict)
    for row in csv_rows("table1_baseline.csv"):
        nodes[row["characteristic"], row["level"]][row["outcome_group"]] = row
    rows, previous = [], "Total"
    for (characteristic, label), group in nodes.items():
        if characteristic != previous:
            rows.append((characteristic,))
        values = []
        for outcome in groups:
            record = group[outcome]
            if int(record["n"]) == 0:
                values.append("0 / —")
                continue
            marker = "†" if record["stability_flags"] else ""
            est = metric(record, "estimate", 0)
            ci = interval(record, "ci_low", "ci_high", 0)
            values.append(f"{record['n']} / {est}{marker}\n({ci})")
        rows.append((label, *values))
        previous = characteristic
    three_line_table(doc, ("Characteristic", "Overall", "Discharged", "Non-routine disposition"), rows, (2.05, 1.48, 1.48, 1.49), numeric=(1, 2, 3))
    paragraph(doc, "Cells show sample count / cumulative 10-year weighted national estimate (2016–2025; 95% CI). Non-routine disposition "
              "includes transfer, admission, observation, and fatality. † indicates an unstable CPSC estimate. "
              "A dash indicates an empty domain.", "BMC Table Note")
    lumped = int(nodes["Primary diagnosis", "Other or unspecified"]["Overall"]["n"])
    code_71 = next(r for r in csv_rows("table_s1_split_comparison.csv") if r["level"] == "Other/not stated (code 71)")
    known = sum(int(code_71[f"{period}_n"]) for period in PERIODS)
    paragraph(doc, f"The primary diagnosis category ‘Other or unspecified’ ({lumped:,} = {known:,} + {lumped - known:,}) combines "
              f"NEISS code 71 (‘other/not stated,’ n = {known:,}) with infrequent specific diagnosis codes (n = {lumped - known:,}), "
              "which are reported separately in Additional file 1, Supplementary Table S1.", "BMC Table Note")


def table2(doc):
    rows = []
    source = csv_rows("table2_model_performance.csv")
    for period in PERIODS:
        models = [row for row in source if row["period"] == period]
        cohort = models[0]
        rows.append((f"{PERIODS[period]} ({cohort['n']} visits, {cohort['events']} events)",))
        for row in models:
            ci = interval(row, "auroc_ci_low", "auroc_ci_high", 4)
            pair = lambda a, b, p: f"{metric(row, a, p)} / \n{metric(row, b, p)}"
            rows.append((MODEL_LABELS.get(row["model"], row["model"]), f"{metric(row, 'auroc', 4)} \n({ci})",
                         metric(row, "auprc", 4), metric(row, "brier", 5),
                         pair("calibration_intercept", "calibration_slope", 3),
                         pair("sensitivity", "specificity", 3), metric(row, "f1", 3),
                         pair("ppv", "npv", 3), p_value(row)))
    three_line_table(doc, ("Model", "AUROC \n(95% CI)", "AP", "Brier", "Cal. intercept / slope",
                          "Sensitivity / \nspecificity", "F1", "PPV / \nNPV", "DeLong \np"),
                     rows, (1.16, 1.01, .47, .51, .82, .81, .45, .54, .73),
                     numeric=tuple(range(1, 9)))
    primary = next(row for row in source if row["comparison_role"] == "primary_external")
    bootstrap = csv_rows("table2_cluster_bootstrap_ci.csv")
    clusters = [row for row in bootstrap if row["cluster_definition"] == "PSU" and row["kind"] == "contrast"]
    paragraph(doc, "Table 2, continued. Paired contrasts in temporal validation", "Heading 2")
    three_line_table(doc, ("Comparison", "ΔAUC", "DeLong CI", "DeLong p", "PSU AUC CI", "PSU p", "ΔAP", "PSU AP CI", "PSU p"),
        [(f"{row['model']} vs {row['reference_model']}", metric(row, "auroc_delta", 4), interval(row, "delta_ci_low", "delta_ci_high", 4),
          p_value(row), interval(row, "auroc_delta_cluster_ci_low", "auroc_delta_cluster_ci_high", 4), p_value(row, "auroc_delta_cluster_p"),
          metric(row, "auprc_delta", 4), interval(row, "auprc_delta_cluster_ci_low", "auprc_delta_cluster_ci_high", 4),
          p_value(row, "auprc_delta_cluster_p")) for row in clusters], (1.15, .51, .86, .57, .87, .53, .46, 1.02, .53),
        numeric=tuple(range(1, 9)), size=8.5)
    paragraph(doc, "Development results use out-of-fold predictions. AP, average precision. AUROC, area under the "
              "receiver operating characteristic curve. Cal., logistic calibration. PPV and NPV, positive and "
              "negative predictive values. Single-model AUROC 95% CIs in the upper rows are case-level DeLong intervals; "
              f"DeLong p values in the model rows are two-sided and paired against {primary['reference_model']}. "
              "The revision protocol specified Fusion-A (LightGBM) as the primary multimodal estimator. Development out-of-fold "
              f"AUROC selected the primary structured comparator ({primary['reference_model']}). Fusion-A-XGB was an exploratory "
              "matched-XGBoost fusion replication. The matched LightGBM contrast held the classifier fixed. "
              "Hospital-level PSU intervals and tests (reported in the text, the continued contrast panel, and table2_cluster_bootstrap_ci.csv) "
              "use 2,000 paired PSU bootstrap resamples. The CSV also gives intervals for AP, Brier, calibration and net benefit.", "BMC Table Note")


PROFILE_LABELS = {
    "strict": "Excluding observation", "triage": "Pre-diagnostic (DX truncated)",
    "strict_triage": "Strict pre-diagnostic", "strict_triage_no_bp": "Earliest inputs (excluding primary body part)",
    "mech_only_text": "Narrative with diagnostic and imaging terms removed",
    "dev_2019_2022": "2019–2022 same-format development",
    "dev_2019_2022_sec_full": "2019–2022 + secondary injury fields (Group C vs B)",
    "admission_only": "Excluding transfers and observation (admission/fatality only)",
    "stratum_adjusted": "Hospital-stratum adjusted",
}


def table3(doc):
    rows = []
    categories = {"Sport": "Sport", "Age_Group": "Age (years)", "Sex_Label": "Recorded sex",
                  "Hospital overlap": "Hospital PSU overlap", "Sampling-frame period": "Sampling-frame period",
                  "Sensitivity": "Sensitivity analyses"}
    groups = defaultdict(dict)
    for row in csv_rows("table3_subgroups_sensitivity.csv"):
        if row["period"] == "external_validation" and row["level"] != "Unknown" and row["profile"] in {"primary", *PROFILE_LABELS}:
            groups[row["analysis"], row["profile"], row["level"]][row["model"]] = row
    has_small = False
    for section, label in categories.items():
        rows.append((label,))
        section_rows = [(key, models) for key, models in groups.items() if key[0] == section]
        if section == "Age_Group":
            section_rows.sort(key=lambda item: AGE_ORDER.index(item[0][2]))
        for (_, profile, level), models in section_rows:
            fusion = models["Fusion-A"]
            values = [metric(models[model], "auroc", 4) for model in ("XGBoost", "LightGBM", "Fusion-A")]
            if "—" in values or fusion["feature_set"] != "Race excluded":
                raise ValueError(f"Unmatched Table 3 models for {profile}/{level}")
            title = PROFILE_LABELS.get(profile, level)
            if fusion["small_subgroup"] == "True":
                title += "†"
                has_small = True
            contrasts = [f"{metric(fusion, 'auc_delta' + suffix, 4)} \n{interval(fusion, 'delta_ci_low' + suffix, 'delta_ci_high' + suffix, 4)}"
                         for suffix in ("", "_vs_lightgbm")]
            rows.append((title, f"{fusion['n']} / {fusion['events']}", *values, metric(fusion, "auprc", 4), *contrasts))
    three_line_table(doc, ("Group", "Visits / \nevents", "XGBoost \nAUROC", "LightGBM \nAUROC", "Fusion-A \nAUROC",
                           "AP*", "ΔAUC vs XGB \n(95% CI)", "ΔAUC vs LGBM \n(95% CI)"), rows,
                     (1.42, .66, .66, .68, .64, .45, 1.0, .99), numeric=tuple(range(1, 8)), size=8.5)
    note = ("Temporal validation, 2023–2025. *AP is for Fusion-A. Paired CIs use DeLong's method. The group with secondary "
            "injury fields compares LightGBM fusion with the structured comparators. The XGBoost-matched fusion replication "
            "appears in Supplementary Table S6. Supplementary Table S4 gives unknown age and sex and development estimates.")
    if has_small:
        note += " † indicates fewer than 20 visits in the smaller outcome class."
    paragraph(doc, note, "BMC Table Note")


def supplementary_csv_table(doc, key):
    if key == "S2c":
        source = csv_rows("table_s2c_narrative_length_dx_stats.csv")
        spread = lambda row, field: f"{metric(row, field + '_median', 0)} ({metric(row, field + '_q1', 0)}–{metric(row, field + '_q3', 0)})"
        percent = lambda row, field: f"{row[field + '_n']} ({metric(row, field + '_percent', 2)}%)"
        rows = [(r["period"], r["n"], spread(r, "characters"), spread(r, "wordpieces"), percent(r, "truncated"),
                 percent(r, "dx"), percent(r, "diagnosis_imaging")) for r in source]
        three_line_table(doc, ("Period", "Visits", "Characters \nmedian (IQR)", "WordPieces \nmedian (IQR)",
                               "Truncated", "DX marker", "Diagnosis / \nimaging"), rows,
                         (1.70, .48, .89, .90, .79, .79, .95), numeric=tuple(range(1, 7)))
    elif key == "S4":
        groups = {"Sport": "Sport", "Age_Group": "Age (years)", "Sex_Label": "Recorded sex",
                  "Hospital overlap": "Hospital overlap", "Sampling-frame period": "Sampling-frame period"}
        cutoff = next(row for row in csv_rows("table_s7a_workload_thresholds.csv")
                      if row["model"] == "Fusion-A" and row["threshold_label"] == "Development Youden")
        for period, label in PERIODS.items():
            paragraph(doc, label, "Heading 2")
            rows = []
            data = [row for row in csv_rows("table3_subgroups_sensitivity.csv")
                    if row["period"] == period and row["profile"] == "primary" and row["model"] == "Fusion-A"]
            for field, group in groups.items():
                subset = [row for row in data if row["analysis"] == field]
                if not subset:
                    continue
                if field == "Age_Group":
                    subset.sort(key=lambda row: (*AGE_ORDER, "Unknown").index(row["level"]))
                rows.append((group,))
                for row in subset:
                    name = ({"Age_Group": "Age: Unknown", "Sex_Label": "Sex: Unknown"}.get(field, row["level"])
                            if row["level"] == "Unknown" else row["level"])
                    estimate = metric(row, "auroc", 4)
                    limits = interval(row, "auroc_ci_low", "auroc_ci_high", 4)
                    auc = estimate if limits == "—" else f"{estimate} \n({limits})"
                    count_pair = f"{count(row, 'n')} / {count(row, 'events')}"
                    prevalence = f"{float(row['prevalence']):.1%}"
                    rows.append((name, count_pair, prevalence, auc, metric(row, "auprc", 4), metric(row, "brier", 4),
                                 metric(row, "calibration_slope", 3),
                                 f"{metric(row, 'sensitivity', 3)} / {metric(row, 'specificity', 3)}"))
            threshold = f"{float(cutoff['threshold']):.2%}" if period == "external_validation" else "fold cutoff"
            three_line_table(doc, ("Group", "Visits / events", "Prevalence", "AUROC (95% CI)", "AP", "Brier", "Cal. slope",
                                   f"Sens. / Spec.\n({threshold})"), rows, (1.65, .76, .65, 1.13, .48, .56, .55, .72),
                             numeric=tuple(range(1, 8)), size=8.7)
    elif key == "S5":
        rows, previous, has_small = [], None, False
        for row in csv_rows("table_s5_fairness_hospital_strata.csv"):
            title = (row["feature_set"], row["analysis"])
            if title != previous:
                rows.append((f"{title[0]}, {title[1].lower()}",))
                previous = title
            level = row["level"]
            if row.get("small_subgroup") == "True":
                level += "†"
                has_small = True
            rows.append((level, f"{row['n']} / {row['events']}", metric(row, "auroc", 4), metric(row, "auprc", 4),
                         metric(row, "brier", 4), metric(row, "calibration_in_large", 3), metric(row, "fpr", 3), metric(row, "fnr", 3)))
        three_line_table(doc, ("Stratum", "Visits / events", "AUROC", "AP", "Brier", "CITL", "FPR", "FNR"), rows,
                         (1.6, 1.0, .65, .65, .65, .65, .65, .65), numeric=tuple(range(1, 8)))
        if has_small:
            paragraph(doc, "† indicates fewer than 20 visits in the smaller outcome class.", "BMC Table Note")
    elif key == "S6":
        data = csv_rows("table_s6_additional_sensitivities.csv")
        sections = (
            ("S6a. Hospital-cluster generalizability, within-hospital discrimination, and stratum audit",
             ("StratifiedGroupKFold by PSU", "Hospital overlap", "Sampling-frame period", "Within-PSU",
              "Hospital-stratum adjusted contrasts", "Hospital-stratum linear probe")),
            ("S6b. Secondary injury fields in 2019–2022 development and 2023–2025 validation", ("Secondary injury fields",)),
            ("S6c. Outcome, input timing, text representation, race inclusion, and survey weighting",
             ("Sensitivity", "Text representation baseline", "Survey-weighted")),
            ("S6d. Primary diagnosis subgroups in temporal validation", ("Primary diagnosis",)),
        )
        ladder_labels = {"Group A": "Structured without secondary fields", "Group B": "Structured + secondary injury fields",
                         "Group C": "Group B + full narrative embedding",
                         "Group D": "Group B + diagnostic and imaging terms removed from text"}
        for heading, analyses in sections:
            paragraph(doc, heading, "Heading 2")
            rows = []
            for analysis in analyses:
                section = [row for row in data if row["analysis"] == analysis]
                rows.append((analysis,))
                for row in section:
                    profile = row["profile"]
                    model = MODEL_LABELS.get(row["model"], row["model"])
                    contrast = row["kind"] == "contrast"
                    if profile == "stratum_probe":
                        rows.append((f"Held-out probe: macro-F1 {metric(row, 'macro_f1', 3)}, balanced accuracy "
                                     f"{metric(row, 'balanced_accuracy', 3)}, McFadden pseudo-R² "
                                     f"{metric(row, 'mcfadden_pseudo_r2', 3)}. Point estimates.",))
                        continue
                    label = PROFILE_LABELS.get(profile, row["level"].partition("; paired versus ")[0])
                    if profile == "secondary_injury_ladder":
                        label = f"{row['classifier']}: {ladder_labels[row['model']]}"
                    elif profile == "with_race":
                        label = "Including recorded race (vs primary race-excluded Fusion-A)"
                    if contrast:
                        model = f"{model} vs {row['reference_model']}"
                    clustered = row["ci_type"].startswith("PSU cluster")
                    auc = metric(row, "auroc_delta" if contrast else "auroc", 4)
                    ap = metric(row, "auprc_delta" if contrast else "auprc", 4)
                    auc_ci = interval(row, "auroc_delta_cluster_ci_low" if contrast else "auroc_cluster_ci_low",
                                      "auroc_delta_cluster_ci_high" if contrast else "auroc_cluster_ci_high", 4) if clustered else interval(
                                      row, "auroc_ci_low", "auroc_ci_high", 4)
                    ap_ci = interval(row, "auprc_delta_cluster_ci_low", "auprc_delta_cluster_ci_high", 4) if contrast else "—"
                    case_ci = interval(row, "delta_ci_low", "delta_ci_high", 4)
                    if not contrast and case_ci != "—":
                        case_ci = f"{metric(row, 'auc_delta', 4)} \n({case_ci})"
                    rows.append((label, model, f"{count(row, 'n')} / {count(row, 'events')}",
                                 auc if auc_ci == "—" else f"{auc} \n({auc_ci})",
                                 ap if ap_ci == "—" else f"{ap} \n({ap_ci})", metric(row, "brier", 4),
                                 case_ci, p_value(row), "PSU" if clustered else "DeLong" if row["ci_type"].startswith("Paired") else "Point"))
            three_line_table(doc, ("Analysis group", "Model / contrast", "Visits / events", "AUC / ΔAUC (95% CI)", "AP / ΔAP",
                                   "Brier", "Paired DeLong ΔAUC CI", "DeLong p", "AUC CI"),
                             rows, (1.33, 1.16, .66, .95, .73, .40, .76, .51, .46), numeric=tuple(range(2, 9)), size=8.15)
        paragraph(doc, "PSU intervals use 2,000 hospital-cluster bootstrap resamples. For grouped development they resample "
                  "hospital PSUs on pooled out-of-fold predictions. DeLong intervals are case-level. The separate DeLong "
                  "column shows paired ΔAUROC intervals. Point rows have no interval.", "BMC Table Note")
    elif key == "S7":
        paragraph(doc, "S7a. Threshold workload and detected non-routine dispositions", "Heading 2")
        data = csv_rows("table_s7a_workload_thresholds.csv")
        rows = []
        for row in (r for r in data if r["kind"] == "workload"):
            rates = " / ".join(metric(row, field, 3) for field in ("sensitivity", "specificity", "ppv", "npv"))
            disposition = "; \n".join(
                f"{label}: {count(row, field + '_captured')}/{count(row, field + '_n')} ({float(row[field + '_sensitivity']):.1%})"
                for field, label in (("admitted", "Adm"), ("transferred", "Xfer"), ("observation", "Obs"))
            ) + f"; \nDeath: {count(row, 'fatality_captured')}/{count(row, 'fatality_n')}"
            workload = " / ".join(metric(row, field + "_per_1000", 1) for field in ("alerts", "tp", "fp", "fn"))
            rows.append((row["model"], f"{row['threshold_label']} ({100*float(row['threshold']):.2f}%)" if row["threshold_label"].startswith("Development") else row["threshold_label"], rates, workload,
                         f"{metric(row, 'alert_rate_percent', 1)}% / {metric(row, 'nne', 1)}", disposition))
        three_line_table(doc, ("Model", "Threshold", "Sens / spec / PPV / NPV", "Alerts / TP / FP / FN per 1,000", "Alert rate / NNE", "Admit / transfer / observation / fatality"), rows,
                         (.69, .85, 1.16, 1.33, .77, 1.70), size=8.5)
        paragraph(doc, "Paired AP and net benefit differences with hospital PSU 95% CIs", "Heading 2")
        rows = [(r["reference_model"], r["threshold_label"], metric(r, "auprc_delta", 4), interval(r, "auprc_delta_cluster_ci_low", "auprc_delta_cluster_ci_high", 4),
                 metric(r, "net_benefit_delta_per_1000", 2), interval(r, "net_benefit_delta_per_1000_ci_low", "net_benefit_delta_per_1000_ci_high", 2))
                for r in data if r["kind"] == "contrast"]
        three_line_table(doc, ("Fusion-A versus", "Threshold", "ΔAP", "95% CI", "ΔNB per 1,000", "95% CI"), rows,
                         (1.16, .73, .72, 1.16, 1.31, 1.42), numeric=tuple(range(1, 6)))
        paragraph(doc, "S7b. Illustrative model errors (median predicted-risk false negative and false positive)", "Heading 2")
        errors = csv_rows("table_s7b_error_cases.csv")
        for label in ("false_negative", "false_positive"):
            cases = [r for r in errors if r["case_type"] == label]
            case = cases[0]
            structured = json.loads(case["structured_shap"])
            strongest = sorted(structured, key=lambda name: abs(structured[name]), reverse=True)[:3]
            terms = ", ".join(f"{name.replace('_', ' ')} {structured[name]:+.3f}" for name in strongest)
            paragraph(doc, f"{label.replace('_', ' ').capitalize()}. {case['disposition']}. Risk {float(case['full_probability']):.1%}, "
                      f"development-mean embedding reference risk {float(case['neutral_baseline_probability']):.1%}, cutoff {float(case['threshold']):.1%}. "
                      f"Largest structured contributions in calibrated log-odds: {terms}.")
            three_line_table(doc, ("Clinical span", "Shapley contribution (percentage points)"),
                             [(r["span_text"].strip(), f"{100*float(r['span_shapley']):+.2f}") for r in cases], (4.75, 1.75), numeric=(1,))
    elif key == "S2d":
        m = json.loads((ROOT / "outputs/models/revision/g2_evaluation_manifest.json").read_text(encoding="utf-8"))
        a = csv_rows("table_s2d_locking_and_rule_audit.csv")[0]
        rows = [("Initial narrative review", "Original stratified audit archived with 200 decisions. Exact review time was unrecorded."),
                ("Historical text-preservation fixes", "Two injury-introducing admission or transfer phrases were preserved. Three conjunction cases were also corrected."),
                ("Revision feature policy", "Recorded race was removed from the primary design before revision refitting. Earlier temporal analyses informed the revision."),
                ("Observation-rule rebuild", a["timestamp_utc"]), ("Pre-scoring revision artifact integrity SHA-256 checksums", m["locked_at_utc"]),
                ("Start of temporal scoring", m["temporal_scoring_started_at_utc"])]
        three_line_table(doc, ("Stage", "Record"), rows, (2.1, 4.4))


def emit_markdown(doc, source, primary=False):
    lines = source.splitlines()
    index, in_references = 0, False
    while index < len(lines):
        line = lines[index]
        index += 1
        if (match := re.fullmatch(r"<!-- csv-table:(\w+) -->", line)):
            supplementary_csv_table(doc, match[1])
            continue
        if not line or line.startswith("<!--"):
            continue
        if line.startswith("```"):
            while not lines[index].startswith("```"):
                doc.add_paragraph(lines[index], style="BMC Code")
                index += 1
            index += 1
            continue
        if line.startswith("|"):
            block = [line]
            while index < len(lines) and lines[index].startswith("|"):
                block.append(lines[index])
                index += 1
            columns, _, *rows = [[cell.strip() for cell in item.strip("|").split("|")] for item in block]
            if columns[0] == "Item":
                widths = (.36, .4, 1.1, 2.72, 1.92) if len(columns) == 5 else (.38, 1.62, 2.85, 1.65)
            else:
                widths = {2: (1.42, 5.08), 4: (1.57, 1.58, 1.66, 1.69)}[len(columns)]
            numeric = (2, 3) if columns[0] == "Characteristic" else ()
            three_line_table(doc, columns, rows, widths, numeric=numeric)
            continue
        if line.startswith("#"):
            hashes, title = line.split(" ", 1)
            in_references = title == "References"
            paragraph(doc, title, {"#": "Title", "##": "Heading 1", "###": "Heading 2"}[hashes])
            continue
        if primary and (match := re.match(r"\*\*Table ([123])\. ([^*]+)\*\*", line)):
            number, title = match.groups()
            paragraph(doc, f"Table {number}. {title.rstrip('.')}", "Heading 2")
            (table1, table2, table3)[int(number) - 1](doc)
            continue
        if primary:
            line = re.sub(r"\s+\[(?:Figure file|Additional file 1)\]\([^)]+\)", "", line)
        if in_references:
            paragraph(doc, re.sub(r"^(\d+)\. ", r"\1.\t", line), "BMC Reference")
            continue
        entry = paragraph(doc, line)
        if re.fullmatch(r"\*\*.+\*\*", line):
            entry.paragraph_format.keep_with_next = True


def replace_docx(destination, write):
    with NamedTemporaryFile(dir=destination.parent, suffix=".docx.tmp", delete=False) as stage:
        temp = Path(stage.name)
    try:
        write(temp)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    revised = MANUSCRIPT / "revised"
    parser.add_argument("--output-dir", type=Path, default=revised)
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    refresh_sources()
    documents = (
        ("manuscript_draft.md", "BMC_Submission_Manuscript.docx", True),
        ("supplementary_material.md", "Additional_file_1.docx", False),
        ("cover_letter.md", "Cover_Letter.docx", False),
    )
    for name, target, primary in documents:
        source = (MANUSCRIPT / name).read_text(encoding="utf-8")
        doc = document(source.splitlines()[0].removeprefix("# "), primary)
        emit_markdown(doc, source, primary)
        replace_docx(output / target, doc.save)
        print(f"Wrote {output / target}")

    cover_clean = "\n\n".join(
        re.sub(r"\*([^*]+)\*", r"\1", line)
        for line in (MANUSCRIPT / "cover_letter.md").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith(("# ", "<!--"))
    ) + "\n"
    (output / "Cover_Letter.txt").write_text(cover_clean, encoding="utf-8")

    if output == revised.resolve():
        blocked = []
        for folder in (MANUSCRIPT, ROOT / "outputs/submission"):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "Cover_Letter.txt").write_text(cover_clean, encoding="utf-8")
            for _, target, _ in documents:
                destination = folder / target
                try:
                    replace_docx(destination, lambda temp: shutil.copyfile(output / target, temp))
                except PermissionError as error:
                    blocked.append(f"{destination}: {error.strerror} (Windows error {getattr(error, 'winerror', None)})")
                else:
                    print(f"Synced {destination}")
        if blocked:
            parser.exit(1, "Submission synchronization incomplete. Close any open Word copy and retry.\n"
                        + "\n".join(blocked) + "\n")


if __name__ == "__main__":
    main()
