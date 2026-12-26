"""Build the G1 NEISS cohort and its design-weighted descriptive outputs.

Run with Python 3.11+ and pandas, numpy, pyarrow, and matplotlib installed.
The default input is ten complete, unfiltered public-use annual archives.
"""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import re
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
YEARS = tuple(range(2016, 2026))
ID = "CPSC_Case_Number"
PRODUCTS = {3283: "Snow skiing", 5031: "Snowboarding", 3255: "Ice skating", 1279: "Ice hockey"}
PRODUCT_FIELDS = ["Product_1", "Product_2", "Product_3"]
SEVERE = (2, 4, 5, 8)
DESIGN = ["Year", "Stratum", "PSU"]
SEASONS = {"Winter": (12, 1, 2), "Spring": (3, 4, 5), "Summer": (6, 7, 8), "Fall": (9, 10, 11)}
AGE_LABELS = ["< 10", "10-17", "18-34", "35-49", "50-64", "65+", "Unknown"]
SEX_LABELS = {1: "Male", 2: "Female", 0: "Unknown"}
LOCATION_LABELS = {
    0: "Unknown", 1: "Home", 2: "Farm/ranch", 4: "Street/highway", 5: "Other public property",
    6: "Mobile home", 7: "Industrial", 8: "School", 9: "Recreation/sports",
}
BODY_REGIONS = {
    "Head or face": (75, 76, 77, 88, 94), "Neck": (89,), "Torso or pelvis": (31, 38, 79),
    "Upper extremity": (30, 32, 33, 34, 80, 82, 92), "Lower extremity": (35, 36, 37, 81, 83, 93),
    "Other or unspecified": (0, 84, 85, 87),
}
DIAGNOSIS_LABELS = {
    52: "Concussion", 53: "Contusion or abrasion", 55: "Dislocation", 57: "Fracture",
    59: "Laceration", 62: "Internal organ injury", 64: "Strain or sprain",
}
REQUIRED = {ID, "Treatment_Date", "Age", "Sex", "Race", "Body_Part", "Diagnosis", "Disposition",
            "Location", "Product_1", "Product_2", "Weight", "Stratum", "PSU", "Narrative_1"}
POST_2018 = {"Product_3", "Body_Part_2", "Diagnosis_2", "Hispanic", "Alcohol", "Drug"}
STRUCTURED_CODES = ("Age", "Sex", "Race", "Body_Part", "Diagnosis", "Disposition", "Location",
                    "Fire_Involvement", *PRODUCT_FIELDS, "Body_Part_2", "Diagnosis_2",
                    "Hispanic", "Alcohol", "Drug")
HEADER_ALIASES = {"caseid": ID, "cpsccase": ID, "narrative": "Narrative_1",
                  "treatdate": "Treatment_Date", "alcoholinvolved": "Alcohol",
                  "druginvolved": "Drug", "ethnicity": "Hispanic"}
HEADER_ALIASES.update({re.sub(r"\W|_", "", key).lower(): key
                       for key in REQUIRED | POST_2018 | {"Fire_Involvement"}})


def annual_files(raw_dir):
    paths = {}
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".tsv", ".txt"}:
            continue
        years = set(re.findall(r"(?<!\d)20\d{2}(?!\d)", path.relative_to(raw_dir).as_posix()))
        if len(years) != 1:
            raise ValueError(f"Expected a single treatment year in the archive path: {path.name}")
        year = int(years.pop())
        if year in YEARS:
            if year in paths:
                raise ValueError(f"Multiple inputs for {year}: {paths[year].name} and {path.name}")
            paths[year] = path
    missing = sorted(set(YEARS) - paths.keys())
    if missing:
        raise ValueError(f"Missing full annual NEISS archives in {raw_dir}: {missing}")
    return paths


def read_archive(path, fields):
    def rename(column):
        return HEADER_ALIASES.get(re.sub(r"\W|_", "", column).lower())

    for encoding in ("utf-8-sig", "cp1252"):
        try:
            if path.suffix.lower() != ".csv":
                return read_tsv(path, encoding, fields, rename)
            with path.open(encoding=encoding, newline="") as stream:
                header = [rename(value) for value in next(csv.reader(stream))]
                selected = [value for value in header if value in fields]
                if len(set(selected)) != len(selected):
                    raise ValueError(f"Ambiguous column aliases in {path.name}")
                stream.seek(0)
                frame = pd.read_csv(stream, dtype="string", keep_default_na=False,
                                    usecols=lambda column: rename(column) in fields)
                return frame.rename(columns=rename)
        except UnicodeDecodeError:
            if encoding == "cp1252":
                raise


def read_tsv(path, encoding, fields, rename):
    """CPSC TSV rows use literal tabs/newlines within some public narratives."""
    with path.open(encoding=encoding, newline="") as stream:
        header = [rename(value) for value in next(csv.reader(stream, delimiter="\t"))]
        selected = [(idx, name) for idx, name in enumerate(header) if name in fields]
        columns = {name: [] for _, name in selected}
        if len(columns) != len(selected):
            raise ValueError(f"Ambiguous column aliases in {path.name}")
        width = len(header)
        narrative = header.index("Narrative_1") if "Narrative_1" in header else None
        case_column = header.index(ID) if ID in header else None
        repaired = 0
        for line_number, line in enumerate(stream, 2):
            parts = line.rstrip("\r\n").split("\t")
            if not any(parts):
                continue
            if len(parts) != width:
                repaired += 1
                if narrative is None or case_column is None or not parts[case_column].strip('"').isdigit():
                    raise ValueError(f"{path.name}:{line_number}: malformed TSV case record")
                quoted_parts = next(csv.reader([line], delimiter="\t"))
                if len(quoted_parts) == width:
                    parts = quoted_parts
                elif len(parts) == narrative + 1:
                    continuation = next(stream, "").rstrip("\r\n").split("\t")
                    # A new case ID cannot be mistaken for the continuation of a narrative.
                    if len(continuation) != width - narrative or continuation[0].strip('"').isdigit():
                        raise ValueError(f"{path.name}:{line_number}: truncated or misaligned TSV narrative")
                    parts[-1] += " " + continuation[0]
                    parts.extend(continuation[1:])
                elif len(parts) > width:
                    end = narrative + 1 + len(parts) - width
                    parts[narrative:end] = [" ".join(parts[narrative:end])]
                else:
                    raise ValueError(f"{path.name}:{line_number}: unsupported TSV field count")
            for idx, name in selected:
                value = parts[idx]
                if value.startswith('"') and value.endswith('"') and len(value) > 1:
                    value = value[1:-1].replace('""', '"')
                columns[name].append(value)
    frame = pd.DataFrame(columns, dtype="string")
    frame.attrs["repaired_tsv_records"] = repaired
    return frame


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def output_stage(prefix):
    stage = ROOT / f".{prefix}-{uuid4().hex}"
    stage.mkdir()
    try:
        yield stage
    finally:
        for file in stage.iterdir():
            file.unlink()
        stage.rmdir()


def numeric_code(values):
    return pd.to_numeric(values.str.strip().replace("", pd.NA), errors="raise").astype("Int16")


def load_year(year, path):
    raw = read_archive(path, REQUIRED | POST_2018 | {"Fire_Involvement"})
    required = REQUIRED | (POST_2018 if year >= 2019 else set())
    if missing := required - set(raw.columns):
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")

    dates = pd.to_datetime(raw["Treatment_Date"].str.strip(), format="mixed", errors="raise")
    expected_dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    if not dates.dt.year.eq(year).all() or not expected_dates.isin(dates).all():
        raise ValueError(f"{path.name}: expected date coverage on every day of {year}")
    raw["Treatment_Date"] = dates
    raw["Year"] = year
    raw[ID] = raw[ID].str.strip()
    if not raw[ID].str.fullmatch(r"\d+").all() or raw[ID].duplicated().any():
        raise ValueError(f"{path.name}: missing, malformed, or duplicate case IDs")
    for column in STRUCTURED_CODES:
        raw[column] = (numeric_code(raw[column]) if column in raw
                       else pd.Series(pd.NA, index=raw.index, dtype="Int16"))
    if year < 2019:
        # Legacy TSVs may carry placeholder zeros for fields unavailable at collection.
        for column in POST_2018 - {"Product_3"}:
            raw[column] = pd.Series(pd.NA, index=raw.index, dtype="Int16")
    raw[PRODUCT_FIELDS] = raw[PRODUCT_FIELDS].mask(raw[PRODUCT_FIELDS].eq(0).fillna(False))
    raw["Weight"] = pd.to_numeric(raw["Weight"].str.strip().replace("", pd.NA), errors="raise").astype(float)
    raw["Stratum"] = raw["Stratum"].str.strip().str.upper().replace("", pd.NA)
    raw["PSU"] = raw["PSU"].str.strip().replace("", pd.NA)
    valid_design = (raw["Weight"].gt(0) & np.isfinite(raw["Weight"])
                    & raw["Stratum"].notna() & raw["PSU"].notna())
    roster = raw.loc[valid_design, DESIGN].drop_duplicates().reset_index(drop=True)
    if roster.empty or roster.duplicated(["PSU"]).any() or roster.groupby("Stratum").size().min() < 2:
        raise ValueError(f"{path.name}: invalid PSU roster or a stratum has fewer than two PSUs")

    hits = raw[PRODUCT_FIELDS].isin(tuple(PRODUCTS))
    sports = raw.loc[hits.any(axis=1)].copy()
    eligible = sports["Disposition"].isin((1, *SEVERE))
    cohort = sports.loc[eligible].copy()
    if not valid_design.loc[cohort.index].all():
        raise ValueError(f"{path.name}: eligible records are missing valid design information")
    first_sport = cohort[PRODUCT_FIELDS].where(hits.loc[cohort.index]).bfill(axis=1).iloc[:, 0]
    cohort["Sport_Code"] = first_sport.astype("int16")
    cohort["Sport"] = first_sport.map(PRODUCTS).astype("string")
    cohort["Multiple_Target_Sports"] = (
        cohort[PRODUCT_FIELDS].where(hits.loc[cohort.index]).nunique(axis=1).gt(1)
    )
    cohort["y"] = cohort["Disposition"].isin(SEVERE).astype("int8")
    cohort["y_strict"] = cohort["y"].astype("Int8").mask(cohort["Disposition"].eq(5))
    cohort["Split"] = "development" if year <= 2022 else "external_validation"
    cohort["Month"] = cohort["Treatment_Date"].dt.month.astype("int8")
    cohort["Season"] = cohort["Month"].map({m: s for s, months in SEASONS.items() for m in months})
    age = cohort["Age"]
    age_years = age.where(age.between(2, 115)).astype("Float64")
    months = age.between(201, 223).fillna(False)
    age_years.loc[months] = (age.loc[months] - 200) / 12
    cohort["Age_Years"] = age_years
    cohort["Age_Group"] = pd.cut(age_years, [0, 10, 18, 35, 50, 65, np.inf], right=False,
                                 labels=AGE_LABELS[:-1]).astype("string").fillna("Unknown")

    audit = {"year": year, "raw_n": len(raw), "raw_invalid_design_n": int((~valid_design).sum()),
             "repaired_tsv_records": raw.attrs.get("repaired_tsv_records", 0),
             "psu_n": len(roster), "stratum_n": roster["Stratum"].nunique(), "product_match_n": len(sports),
             "excluded_6_n": int(sports["Disposition"].eq(6).sum()),
             "excluded_9_n": int(sports["Disposition"].eq(9).sum()),
             "excluded_other_or_missing_n": int((~sports["Disposition"].isin((1, 6, 9, *SEVERE))).sum()),
             "eligible_n": len(cohort), "severe_n": int(cohort["y"].sum()),
             "admitted_n": int(cohort["Disposition"].eq(4).sum()),
             "observation_n": int(cohort["Disposition"].eq(5).sum()),
             "strict_severe_n": int(cohort["y_strict"].sum()),
             "multiple_target_sports_n": int(cohort["Multiple_Target_Sports"].sum()),
             "product3_only_n": int((~hits.loc[cohort.index, PRODUCT_FIELDS[:2]].any(axis=1)).sum()),
             "age_missing_n": int(age_years.isna().sum()),
             "raw_narrative_blank_n": int(cohort["Narrative_1"].str.strip().eq("").sum()),
             "source_bytes": path.stat().st_size, "sha256": sha256(path)}
    return cohort.drop(columns="Narrative_1"), roster, audit, raw[ID].to_numpy()


class SurveyDesign:
    """Stratified hospital-cluster linearization with a full annual PSU roster.

    Multi-year covariance uses the same public hospital PSU ID across years.
    Center PSU contributions within each year's own strata before linking years.
    """

    def __init__(self, roster):
        self.index = pd.MultiIndex.from_frame(roster[DESIGN])
        self.strata = ["Year", "Stratum"]
        self.stratum_n = roster.groupby(self.strata)["PSU"].size().reindex(self.index.droplevel("PSU"))
        self.scale = np.sqrt(self.stratum_n.to_numpy() / (self.stratum_n.to_numpy() - 1))

    def cluster_totals(self, domain):
        return domain.groupby(DESIGN)["Weight"].sum().reindex(self.index, fill_value=0.0)

    def standard_error(self, scores):
        centered = scores - scores.groupby(level=self.strata).transform("mean")
        return float(np.linalg.norm((centered * self.scale).groupby(level="PSU").sum()))

    def total(self, domain):
        counts = self.cluster_totals(domain)
        estimate = float(counts.sum())
        se = self.standard_error(counts)
        cv = se / estimate if estimate > 0 else np.nan
        flags = [reason for test, reason in ((len(domain) < 20, "n_lt_20"),
                 (estimate < 1200, "estimate_lt_1200"), (cv > 0.33, "cv_gt_0.33")) if test]
        return {"n": len(domain), "estimate": estimate, "se": se, "cv": cv,
                "ci_low": max(0.0, estimate - 1.96 * se), "ci_high": estimate + 1.96 * se,
                "stability_flags": "|".join(flags)}

    def proportion(self, numerator, denominator):
        x = self.cluster_totals(denominator)
        y = self.cluster_totals(numerator)
        if not x.sum():
            return {key: np.nan for key in ("percent", "percent_se", "percent_ci_low", "percent_ci_high")}
        ratio = y.sum() / x.sum()
        se = self.standard_error((y - ratio * x) / x.sum())
        return {"percent": 100 * ratio, "percent_se": 100 * se,
                "percent_ci_low": 100 * max(0, ratio - 1.96 * se),
                "percent_ci_high": 100 * min(1, ratio + 1.96 * se)}


def table1(cohort, design):
    body_labels = {code: region for region, codes in BODY_REGIONS.items() for code in codes}
    cohort = cohort.assign(Sex_Label=cohort["Sex"].map(SEX_LABELS).fillna("Unknown"),
                           Location_Label=cohort["Location"].map(LOCATION_LABELS).fillna("Unknown"),
                           Body_Region=cohort["Body_Part"].map(body_labels).fillna("Other or unspecified"),
                           Diagnosis_Group=cohort["Diagnosis"].map(DIAGNOSIS_LABELS).fillna("Other or unspecified"))
    groups = {"Overall": cohort, "Discharged": cohort[cohort["y"].eq(0)],
              "Severe outcome": cohort[cohort["y"].eq(1)]}
    sections = [("Sport", "Sport", PRODUCTS.values()), ("Age group (years)", "Age_Group", AGE_LABELS),
                ("Sex", "Sex_Label", SEX_LABELS.values()),
                ("Primary body region", "Body_Region", BODY_REGIONS),
                ("Primary diagnosis", "Diagnosis_Group", (*DIAGNOSIS_LABELS.values(), "Other or unspecified")),
                ("Injury location", "Location_Label", LOCATION_LABELS.values())]
    rows = []
    for group, denominator in groups.items():
        rows.append({"outcome_group": group, "characteristic": "Total", "level": "All visits",
                     **design.total(denominator), **design.proportion(denominator, cohort)})
        for section, field, values in sections:
            for level in values:
                domain = denominator.loc[denominator[field].eq(level)]
                rows.append({"outcome_group": group, "characteristic": section, "level": level,
                             **design.total(domain), **design.proportion(domain, denominator)})
    return pd.DataFrame(rows)


def latex_table(table):
    cell_rows = {}
    for row in table.itertuples(index=False):
        if row.n == 0:
            cell = "0 / --"
        else:
            flag = r"\textsuperscript{a}" if row.stability_flags else ""
            cell = (f"{row.n:,} / {row.estimate:,.0f}{flag} "
                    f"({row.ci_low:,.0f}--{row.ci_high:,.0f})")
        cell_rows.setdefault((row.characteristic, row.level), []).append(cell)
    lines = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Winter sports injury ED visits by outcome, United States, 2016--2025}",
             r"\resizebox{\linewidth}{!}{% Requires graphicx in the preamble",
             r"\begin{tabular}{lrrr}\hline",
             r"Characteristic & Overall & Discharged & Severe outcome \\ \hline"]
    last_section = "Total"
    for (section, level), cells in cell_rows.items():
        if section != last_section:
            lines.append(rf"\multicolumn{{4}}{{l}}{{\textbf{{{section}}}}} \\")
            last_section = section
        label = level.replace("<", r"\textless{}")
        lines.append(" & ".join([label, *cells]) + r" \\")
    lines.extend([r"\hline\end{tabular}}\par\smallskip",
                  r"\begin{minipage}{0.98\linewidth}\footnotesize",
                  "Cells show sample count / national estimate (95\\% CI). Severe outcome comprises "
                  "transfer, admission, observation, or fatality.",
                  r"\textsuperscript{a}Unstable estimate under CPSC thresholds. A dash indicates no observed cases.",
                  r"\end{minipage}\end{table}"])
    return "\n".join(lines) + "\n"


def trend_table(cohort, roster, pooled_design):
    rows = []
    for period, field, values in [("Annual", "Year", YEARS), ("Seasonal", "Season", SEASONS)]:
        for level in values:
            subset = cohort.loc[cohort[field].eq(level)]
            design = SurveyDesign(roster.loc[roster["Year"].eq(level)]) if field == "Year" else pooled_design
            rows.append({"period": period, "level": level, "series": "ED visits", **design.total(subset)})
            for series, numerator in (("Severe outcome", subset.loc[subset["y"].eq(1)]),
                                      ("Hospital admission", subset.loc[subset["Disposition"].eq(4)])):
                rows.append({"period": period, "level": level, "series": series, **design.total(numerator),
                             **design.proportion(numerator, subset)})
    return pd.DataFrame(rows)


def plot_trends(trend, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter, StrMethodFormatter

    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(170 / 25.4, 137 / 25.4), layout="constrained",
                             gridspec_kw={"width_ratios": [1.7, 1]})
    colors = {"ED visits": "#165B71", "Severe outcome": "#8C402C", "Hospital admission": "#3D5A9A"}
    for col, (period, labels) in enumerate((("Annual", YEARS), ("Seasonal", list(SEASONS)))):
        x = np.arange(len(labels))
        for row, axis in enumerate(axes[:, col]):
            series = ("Severe outcome", "Hospital admission") if row else ("ED visits",)
            for name in series:
                values = trend.loc[trend["period"].eq(period) & trend["series"].eq(name)]
                fields = ("percent", "percent_ci_low", "percent_ci_high") if row else ("estimate", "ci_low", "ci_high")
                center, low, high = (values[key].to_numpy() for key in fields)
                if period == "Seasonal" and name == "ED visits":
                    center, low, high = (metric / len(YEARS) for metric in (center, low, high))
                color = colors[name]
                stable = values["stability_flags"].fillna("").eq("").to_numpy()
                offset = 0.07 if name == "Hospital admission" else (-0.07 if row else 0)
                axis.errorbar(x + offset, center, [center - low, high - center], color=color, linewidth=1.3,
                              fmt="none", capsize=3)
                if col == 0:
                    style = "--" if name == "Hospital admission" else "-"
                    pre_change = np.asarray(labels) < 2024
                    axis.plot((x + offset)[pre_change], center[pre_change], color=color,
                              linewidth=1.3, label="Non-routine disposition" if name == "Severe outcome" else name, linestyle=style)
                    axis.plot((x + offset)[~pre_change], center[~pre_change], color=color,
                              linewidth=1.3, linestyle=style)
                axis.scatter((x + offset)[stable], center[stable], color=color, s=22, zorder=3)
                axis.scatter((x + offset)[~stable], center[~stable], facecolor="white", edgecolor=color, s=22, zorder=3)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#D8E0E3", linewidth=0.65)
            axis.set_axisbelow(True)
            axis.set_xticks(x, labels, rotation=40 if col == 0 else 0,
                            ha="right" if col == 0 else "center")
            axis.set_ylim(bottom=0)
            axis.yaxis.set_major_locator(MultipleLocator(3) if row else MaxNLocator(5))
            axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0) if row else StrMethodFormatter("{x:,.0f}"))
            axis.set_ylabel("Share of eligible ED visits" if row else ("Annual ED visits", "Mean annual ED visits")[col])
            if col == 0:
                axis.axvline(7.5, linestyle=":", color="#515B60", linewidth=1, label="2024 sample change")
                axis.legend(loc="upper left", frameon=False, fontsize=6.6, handlelength=2.0)
            panel = chr(ord("A") + row * 2 + col)
            title = (("Annual ED visits", "Mean visits by season")[col] if row == 0
                     else ("Annual dispositions", "Seasonal dispositions")[col])
            axis.set_title(f"{panel}   {title}",
                           loc="left", fontweight="bold", fontsize=8.5)
    shared_top = max(axis.get_ylim()[1] for axis in axes[1]) * 1.12
    for axis in axes[1]:
        axis.set_ylim(0, shared_top)
    fig.supxlabel("Bars show 95% CIs. Open markers indicate unstable CPSC estimates.",
                  fontsize=7.0)
    for extension in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    cohorts, rosters, audits, all_ids = [], [], [], []
    for year, path in sorted(annual_files(args.raw_dir).items()):
        cohort, roster, audit, ids = load_year(year, path)
        audit["source_file"] = path.relative_to(args.raw_dir).as_posix()
        cohorts.append(cohort)
        rosters.append(roster)
        audits.append(audit)
        all_ids.append(ids)
        print(f"{year}: {audit['raw_n']:,} raw / {len(cohort):,} eligible", flush=True)
    if pd.Index(np.concatenate(all_ids)).has_duplicates:
        raise ValueError("A CPSC case ID occurs in multiple treatment years")
    cohort = pd.concat(cohorts, ignore_index=True).sort_values(["Treatment_Date", ID]).reset_index(drop=True)
    roster = pd.concat(rosters, ignore_index=True)
    design = SurveyDesign(roster)
    table = table1(cohort, design)
    trend = trend_table(cohort, roster, design)
    destinations = {
        "neiss_ingested.parquet": "data/processed", "g1_ingestion_audit.csv": "docs",
        "table1_baseline.csv": "outputs/tables", "table1_baseline.tex": "outputs/tables",
        "fig2_trend_data.csv": "outputs/figures", "fig2_trends.png": "outputs/figures",
        "fig2_trends.pdf": "outputs/figures",
    }
    with output_stage("g1-ingest") as stage:
        cohort.to_parquet(stage / "neiss_ingested.parquet", index=False, engine="pyarrow")
        pd.DataFrame(audits).to_csv(stage / "g1_ingestion_audit.csv", index=False)
        table.to_csv(stage / "table1_baseline.csv", index=False, float_format="%.8f")
        (stage / "table1_baseline.tex").write_text(latex_table(table), encoding="utf-8")
        trend.to_csv(stage / "fig2_trend_data.csv", index=False, float_format="%.8f")
        plot_trends(trend, stage / "fig2_trends")
        for name, directory in destinations.items():
            target = ROOT / directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (stage / name).replace(target)


if __name__ == "__main__":
    main()
