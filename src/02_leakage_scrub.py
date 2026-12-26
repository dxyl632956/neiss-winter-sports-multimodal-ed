"""Scrub NEISS narratives and draw the reproducible G1 audit sample.

Only the audit sample contains the original narrative. The rules are deterministic
and are applied without using the outcome, study split, or cohort statistics.
"""

import argparse
from importlib import import_module
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


ingest = import_module("01_ingest_clean")
ROOT = ingest.ROOT
ID = ingest.ID
SEED = 20261208
AUDIT_QUOTAS = {"development": 70, "external_validation": 30}  # Per outcome.
REVIEW_COLUMNS = ["review_status", "review_note"]

# An explicit disposition/management cue and its continuation in the same
# clause are removed together. Ambiguous stand-alone tokens are erased below.
CLAUSE_CUES = {
    "admission_or_transfer": (
        r"admit\w*|adm(?:'d|td)?|admission\w*|transfer\w*|x[ .-]?f[ .-]?e[ .-]?r\w*|"
        r"transf[.']?d|transp(?:orted|t)?\s+(?:here|out|to\s+(?:another|outside|the\s+receiving))|"
        r"air[ -]?lift\w*|life[ -]?flight\w*|medevac\w*|"
        r"sent\s+(?:to|back|over)|referred\s+to|accepted\s+(?:by|for)|"
        r"direct\s+adm\w*|hospitali[sz]\w*|in[ -]?patient\w*|"
        r"higher\s+level\s+of\s+care|definitive\s+care|tertiary\s+(?:care|center)|"
        r"(?:trauma|burn|pediatric|children'?s)\s+(?:cent(?:er|re)|hosp\w*)|"
        r"(?:placed|put|kept)\s+(?:in|on|under)\s+(?:obs(?:'?[dt]|v|tn|erv\w*)?|a\s+hold)|"
        r"held\s+for|kept\s+(?:for|overnight)|observe\w*|observation\w*|obs(?:'d|v|tn)?"
    ),
    "discharge_or_departure": (
        r"discharg\w*|d\s*[/.-]\s*c(?:'?[dt])?|dc(?:'d|ed)?|"
        r"(?:treated|examined|seen|evaluated)\s*(?:\band\b|&|/)\s*(?:released|sent\s+home)|"
        r"(?:released|returned|went|go(?:es|ing)?|back|allowed)\s+(?:to\s+)?home|"
        r"released(?:\s+(?:from|with|to|in)\b|(?=\s*$))|out[ -]?patient\w*|"
        r"(?:stable|cleared|okay|ok|safe|ready|fit)\s+for\s+(?:home|dc|d/c|discharge)|"
        r"a\s*[./-]?\s*m\s*[./-]?\s*a|l\s*[./-]?\s*w\s*[./-]?\s*b\s*[./-]?\s*s|"
        r"against\s+medical\s+advice|elop\w*|left\s+(?:the\s+(?:ed|er)|prior\s+to|before|without)|"
        r"(?:declined|refused)\s+(?:care|evaluation|treatment|admission|transfer)"
    ),
    "fatality": (
        r"expir\w*|d\s*[./-]?\s*o\s*[./-]?\s*a|died|death\w*|deceas\w*|"
        r"fatal\w*|dead\s+(?:on\s+arrival|at\s+the\s+scene)|brain[ -]?dead|"
        r"pronounc\w*|time\s+of\s+death|passed\s+away|succumb\w*|non[ -]?surviv\w*"
    ),
    "post_assessment_care": (
        r"(?:(?:[pnms]\s*[./-]?\s*)?i\s*[./-]?\s*c\s*[./-]?\s*u)|"
        r"intensive\s+care\w*|critical\s+care\w*|"
        r"(?:to|in|for)\s+(?:the\s+)?o\s*[./-]?\s*r|operating\s+(?:room|theat(?:er|re))|"
        r"surg(?:ery|eries|ical\w*|eon\w*)|operat(?:ed|ion|ive)\w*|orif|fixation|"
        r"(?:closed|open|successful)\s+reduction|reduced\s+(?:and|in|with|under)|"
        r"sedat\w*|intubat\w*|extubat\w*|resuscitat\w*|ventilat\w*|"
        r"follow[ -]?up|f\s*/\s*u|return\s+precautions|outpatient|"
        r"consult(?:ed|ation|s)?|ortho\s+(?:eval\w*|to\s+see)|"
        r"(?:placed|put|applied)\s+(?:in\s+|on\s+)?(?:a\s+)?(?:cast|splint|sling|brace)|"
        r"(?:with|in|using)\s+(?:an?\s+)?(?:cast|splint|sling)\b|"
        r"(?:casted|splinted|sutured|stapled|bandaged|irrigated|prescribed)|"
        r"(?:received|given)\s+(?:iv\b|pain\s+med\w*|antibiotic\w*|rx\b)|"
        r"(?:was|were)\s+treated\s+(?:at|in|with)|"
        r"(?:disposition|dispo)\b|awaiting\s+(?:a\s+)?(?:bed|placement)|"
        r"(?:not|no\s+longer)\s+requiring\s+(?:further\s+)?(?:treatment|care)"
    ),
}
STANDALONE_TERMS = {
    "setting_or_destination": r"home\w*|hosp(?:ital\w*)?|ward\w*|o[./-]r|dead|released|obs(?:'?[dt]|v|tn|erv\w*)?",
    "procedure_or_followup": r"sutur\w*|stapl\w*|splint\w*|cast(?:ed|ing|s)?|sling\w*|"
                             r"trmt|trtmt|tx|rx|ed\s+course|post[ -]?op\w*|pre[ -]?op\w*",
}


def compile_rules(rules):
    return re.compile("|".join(rf"(?P<{name}>\b(?:{expression})\b)" for name, expression in rules.items()))


CUE_RE = compile_rules(CLAUSE_CUES)
TERM_RE = compile_rules(STANDALONE_TERMS)
INJURY_INTRO_RE = re.compile(
    r"\b(?:(?:was|were|is|had been|being)\s+)?"
    r"(?:adm(?:itted|'d|td)?|transferred|transfer(?:'d|red)|xfer(?:red|'d)?)"
    r"\s+(?:for|with)\b"
)
CLAUSE_BOUNDARY = re.compile(r"(?<!\d)\.(?=\s|$)|\.(?=\s+[a-z])|[;!?]+\s*|\n+|\s+[|]\s+")
TRAILING_LINK = re.compile(
    r"(?:[\s,/:&>_-]+|\b(?:was|were|is|will|be|has|been|had|and|then|now|subsequently|"
    r"ultimately|finally|patient|pt|to|for|needs?|requires?|requiring|plans?|planned|"
    r"arranged|pending|recommend(?:ed|s)?|required|being)\b\s*)+$"
)


def normalize(raw):
    return (unicodedata.normalize("NFKC", raw).casefold().replace("’", "'").replace("‘", "'")
            .replace("\u200b", "").replace("\u00ad", "").replace("\r\n", "\n").replace("\r", "\n"))


def scrub(raw):
    original = normalize(raw)
    # An admission/transfer prefix can introduce the injury rather than end its account.
    current, introductions = INJURY_INTRO_RE.subn(" ", original)
    rules = {"admission_or_transfer_prefix"} if introductions else set()

    while CUE_RE.search(current) or TERM_RE.search(current):
        cues_in_text = list(CUE_RE.finditer(current))
        # Keep dotted abbreviations together even if they resemble sentence breaks.
        boundaries = [m for m in CLAUSE_BOUNDARY.finditer(current)
                      if not any(cue.start() <= m.start() < cue.end() for cue in cues_in_text)]
        starts = [0, *(match.end() for match in boundaries)]
        ends = [*(match.start() for match in boundaries), len(current)]
        kept = []
        for start, end in zip(starts, ends):
            clause = current[start:end]
            cues = list(CUE_RE.finditer(clause))
            rules.update(match.lastgroup for match in cues)
            rules.update(match.lastgroup for match in TERM_RE.finditer(clause))
            if cues:
                clause = TRAILING_LINK.sub("", clause[:cues[0].start()])
            kept.append(TERM_RE.sub(" ", clause).strip(" \t,.:-/>"))
        current = ". ".join(clause for clause in kept if clause)
    clean = " ".join(current.split()).strip(" \t,.:-/>")
    return clean, "|".join(sorted(rules)), bool(rules), len(original) - len(clean)


DX_PATTERN = re.compile(r"(?i)(?:\bdx(?:\s*[:;\-]|\s+)|dx\s*[:;\-]).*")
POST_WORKUP_DIAG_RE = re.compile(
    r"(?i)\b(?:"
    r"fx|fractur\w*|dislocat\w*|sublux\w*|concuss\w*|"
    r"contusion\w*|abrasion\w*|lacerat\w*|sprain\w*|strain\w*|"
    r"hematoma\w*|hemorrhag\w*|haemorrhag\w*|pneumothorax|hemothorax|"
    r"subdural|epidural|intracranial|sah|sdh|ich|"
    r"ruptur\w*|avulsion\w*|amputat\w*|internal\s+organ\s+injur\w*|"
    r"acetabul\w*|femoral\s+neck|tibial\s+plateau|compression\s+deformit\w*|"
    r"c[ -]?t(?:\s+scan|\s+head|\s+chest|\s+abd\w*|\s+pelvis|\s+show\w*|\s+neg\w*|\s+pos\w*)?|"
    r"x[ -]?ray\w*|xr|radiograph\w*|mri|ultrasound\w*"
    r")\b"
)


def scrub_pre_diagnostic(clean_text, strict=False):
    text = DX_PATTERN.sub("", clean_text).strip()
    if strict:
        text = " ".join(POST_WORKUP_DIAG_RE.sub(" ", text).split())
    return text


def narrative_format_audit(frame, tokenizer, max_tokens):
    text = frame["Narrative_1_clean"].fillna("")
    lengths = []
    for start in range(0, len(text), 512):
        lengths.extend(tokenizer(text.iloc[start:start + 512].tolist(), add_special_tokens=False,
                                 truncation=False, return_length=True, verbose=False)["length"])
    counts = pd.DataFrame({"characters": text.str.len(), "wordpieces": lengths, "year": frame["Year"],
                           "dx": text.str.contains(DX_PATTERN), "diagnosis_imaging": text.str.contains(POST_WORKUP_DIAG_RE)})
    counts["truncated"] = counts.wordpieces + tokenizer.num_special_tokens_to_add() > max_tokens
    counts["encoder_tokens"] = counts.wordpieces + tokenizer.num_special_tokens_to_add()
    rows = []
    for first, last, label in ((2016, 2018, "pre-expansion development"),
                               (2019, 2022, "post-expansion development"),
                               (2023, 2025, "temporal validation")):
        group = counts.loc[counts.year.between(first, last)]
        row = {"period": f"{first}–{last} ({label})", "n": len(group), "encoder_token_limit": max_tokens}
        row["max_encoder_tokens"] = int(group.encoder_tokens.max())
        for column in ("characters", "wordpieces"):
            for name, quantile in (("q1", .25), ("median", .5), ("q3", .75)):
                row[f"{column}_{name}"] = group[column].quantile(quantile)
        for column in ("truncated", "dx", "diagnosis_imaging"):
            row[f"{column}_n"] = int(group[column].sum())
            row[f"{column}_percent"] = 100 * group[column].mean()
        rows.append(row)
    return pd.DataFrame(rows)


FIXED_COLLISION = re.compile(
    r"\b(?:hit|struck|crash\w*\s+into|collid\w*\s+(?:with|into)|ran\s+into|"
    r"slid\s+into|fell\s+(?:against|into)|impact\w*\s+(?:against|with))\b[^.;]{0,42}?"
    r"\b(?:tree|stump|rock|boulder|wall|post|pole|fence|barrier|boards?|rail|bench|"
    r"lift\s+(?:pole|tower))\b"
)
PERSON_COLLISION = re.compile(
    r"\b(?:collid\w*|crash\w*\s+into|ran\s+into|hit|struck|checked|tackled|landed\s+on)\b"
    r"[^.;]{0,35}?\b(?:another|other|opposing|by\s+a|friend|teammate|opponent|player|skater|"
    r"ski[ei]r|snowboarder|person)\b"
)
JUMP_TERRAIN = re.compile(r"\b(?:terrain\s+park|half[ -]?pipe|quarter[ -]?pipe|jump\w*|"
                          r"aerial\w*|kicker|rail\s+slide|ski\s+mogu[lw]\w*)\b")
HIGH_SPEED = re.compile(r"\b(?:high[ -]?speed|(?:very\s+)?fast|at\s+speed|\d+\s*(?:mph|kph|km/h))\b")
FALL = re.compile(r"\b(?:fell|fallen|fall\w*|wipe[ -]?out|wiped\s+out|tumbled|crash\w*)\b")
HELMET_YES = re.compile(r"\b(?:helmeted|(?:wear\w*|wore|with|had)\s+(?:an?\s+|their\s+|his\s+|her\s+)?helmet|"
                        r"helmet\s+(?:on|in\s+place|was\s+worn))\b|\+\s*helmet\b")
HELMET_NO = re.compile(r"\b(?:un[ -]?helmeted|helmetless|non[ -]?helmeted|"
                       r"(?:no|without|w/o|not\s+wear\w*|did\s+not\s+wear)\s+(?:an?\s+)?helmet)\b|"
                       r"(?<!\w)-\s*helmet\b")
LOC_YES = re.compile(r"\b(?:l\s*\.?\s*o\s*\.?\s*c|loss\s+of\s+consciousness|lost\s+consciousness|"
                     r"knocked\s+out|black(?:ed|ing)\s+out|unconscious(?:ness)?)\b")
NEGATION = re.compile(r"\b(?:no|not|never|without|w/o|didn'?t|denies|denied|negative\s+for|"
                      r"no\s+reported|neg(?:ative)?)\b(?:\W+\w+){0,3}[\s:/-]*$")
UNCERTAINTY = re.compile(r"(?:\b(?:unknown|unclear|unsure|possible|questionable|maybe|unwitnessed)\b"
                         r"(?:\W+\w+){0,2}\W*$|\?\s*$)")


def reported_loc(text):
    seen = set()
    for mention in LOC_YES.finditer(text):
        before = text[max(0, mention.start() - 55):mention.start()].split(".")[-1]
        after = text[mention.end():].lstrip()
        if UNCERTAINTY.search(before) or after.startswith(("?", "unknown", "unclear")):
            continue
        seen.add(not bool(NEGATION.search(before) or before.rstrip().endswith("-")))
    return int(seen.pop()) if len(seen) == 1 else pd.NA


def mechanisms(text):
    if not text:
        return dict.fromkeys(("collision_fixed_object", "collision_person", "jump_or_terrain_park",
                              "high_speed_fall", "helmet_use_reported", "loc_reported"), pd.NA)
    without_helmet = bool(HELMET_NO.search(text))
    with_helmet = bool(HELMET_YES.search(HELMET_NO.sub("", text)))
    return {"collision_fixed_object": int(bool(FIXED_COLLISION.search(text))),
            "collision_person": int(bool(PERSON_COLLISION.search(text))),
            "jump_or_terrain_park": int(bool(JUMP_TERRAIN.search(text))),
            "high_speed_fall": int(any(HIGH_SPEED.search(clause) and FALL.search(clause)
                                       for clause in CLAUSE_BOUNDARY.split(text))),
            "helmet_use_reported": int(with_helmet) if with_helmet != without_helmet else pd.NA,
            "loc_reported": reported_loc(text)}


def source_narratives(raw_dir, cohort, manifest):
    originals = []
    for year, path in sorted(ingest.annual_files(raw_dir).items()):
        if ingest.sha256(path) != manifest.loc[year, "sha256"]:
            raise ValueError(f"Archive contents changed for {year}. Rerun G1 ingestion first.")
        ids = cohort.loc[cohort["Year"].eq(year), ID]
        raw = ingest.read_archive(path, {ID, "Narrative_1"})
        raw[ID] = raw[ID].str.strip()
        matches = raw.loc[raw[ID].isin(ids)].set_index(ID)["Narrative_1"]
        if not matches.index.is_unique or len(matches) != len(ids):
            raise ValueError(f"Narrative case IDs failed reconciliation for {year}")
        originals.append(matches)
    return pd.concat(originals).reindex(cohort[ID]).astype("string")


def review_sample(cohort, raw, clean, log):
    rng = np.random.default_rng(SEED)
    sampled = []
    for split, quota in AUDIT_QUOTAS.items():
        for outcome in (0, 1):
            candidates = cohort.loc[cohort["Split"].eq(split) & cohort["y"].eq(outcome)].sort_values(ID)
            if len(candidates) < quota:
                raise ValueError(f"Need at least {quota} audit candidates in {split} with y={outcome}")
            sampled.extend(rng.choice(candidates.index, size=quota, replace=False))
    order = rng.permutation(sampled)
    review = cohort.loc[order, [ID, "Year", "Split", "Sport", "Disposition", "y"]].copy()

    def csv_text(text):
        # Preserve text in spreadsheet viewers, including records starting with a formula character.
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text

    review["Narrative_1_original"] = raw.iloc[order].map(csv_text).to_numpy()
    review["Narrative_1_clean"] = clean.iloc[order].map(csv_text).to_numpy()
    review["scrub_rules"] = log.loc[order, "scrub_rules"]
    review["clean_blank"] = log.loc[order, "clean_blank"]
    review[REVIEW_COLUMNS] = ""
    review["reviewed_text_matches_current"] = ""
    target = ROOT / "docs/leakage_audit_sample.csv"
    reviewed_archive = ROOT / "docs/leakage_audit_reviewed_g1.csv"
    archive_bytes = None
    if target.exists():
        previous = pd.read_csv(target, dtype="string", keep_default_na=False)
        if previous[REVIEW_COLUMNS].ne("").any().any():
            reference = (pd.read_csv(reviewed_archive, dtype="string", keep_default_na=False)
                         if reviewed_archive.exists() else previous)
            previous = previous.set_index(ID)
            reference = reference.set_index(ID)
            ids = review[ID].tolist()
            if not previous.index.is_unique or set(previous.index) != set(ids) or set(reference.index) != set(ids):
                raise ValueError("Audit case IDs changed while reviews are present. Preserve that review before resampling.")
            if not np.array_equal(previous.loc[ids, "Narrative_1_original"], review["Narrative_1_original"]):
                raise ValueError("The underlying narratives changed while reviews are present.")
            review[REVIEW_COLUMNS] = previous.loc[ids, REVIEW_COLUMNS].to_numpy()
            same_text = reference.loc[ids, "Narrative_1_clean"].to_numpy() == review["Narrative_1_clean"].to_numpy()
            review["reviewed_text_matches_current"] = np.where(same_text, "yes", "no")
            if not reviewed_archive.exists():
                archive_bytes = target.read_bytes()
    return review, archive_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--narrative-format-audit", action="store_true", help="Audit lengths without rebuilding the cohorts")
    args = parser.parse_args()
    processed = ROOT / "data/processed"
    if args.narrative_format_audit:
        multimodal = import_module("04_train_multimodal")
        checkpoint = next((p for p in (multimodal.CHECKPOINT, multimodal.tab.LEGACY_RUN / "Bio_ClinicalBERT") if p.exists()), None)
        tokenizer = (multimodal.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
                     if checkpoint is not None
                     else multimodal.AutoTokenizer.from_pretrained(multimodal.MODEL_ID, revision=multimodal.REVISION, use_fast=True))
        cohort = pd.concat([pd.read_parquet(processed / f"neiss_{split}.parquet", columns=["Narrative_1_clean", "Year"])
                            for split in AUDIT_QUOTAS], ignore_index=True)
        audit = narrative_format_audit(cohort, tokenizer, multimodal.MAX_TOKENS)
        output = ROOT / "outputs/tables/table_s2c_narrative_length_dx_stats.csv"
        audit.to_csv(output, index=False)
        print(f"Audited {len(cohort):,} narratives by archival format")
        return
    cohort = pd.read_parquet(processed / "neiss_ingested.parquet", engine="pyarrow")
    manifest = pd.read_csv(ROOT / "docs/g1_ingestion_audit.csv", dtype={"sha256": "string"}).set_index("year")
    raw = source_narratives(args.raw_dir, cohort, manifest)
    clean_path = processed / "neiss_clean.parquet"
    log_path = ROOT / "docs/leakage_scrub_log.csv"
    sample_path = ROOT / "docs/leakage_audit_sample.csv"
    before = pd.read_parquet(clean_path, columns=[ID, "Narrative_1_clean"]).set_index(ID) if clean_path.exists() else None
    old_log = pd.read_csv(log_path) if log_path.exists() else None
    prior_sample = pd.read_csv(sample_path, dtype={ID: "string"}).set_index(ID) if sample_path.exists() else None
    broad_obs = re.compile(r"\bobs\w*\b")
    observation = re.compile(r"obs(?:'?[dt]|v|tn|erv\w*)?\Z")
    false_hits = raw.map(lambda text: [term for term in broad_obs.findall(normalize(text)) if not observation.fullmatch(term)])
    scrubbed = pd.DataFrame([scrub(text) for text in raw],
                            columns=["Narrative_1_clean", "scrub_rules", "redacted", "normalized_length_delta"])
    clean = scrubbed["Narrative_1_clean"]
    if clean.map(lambda text: bool(CUE_RE.search(text) or TERM_RE.search(text))).any():
        raise ValueError("A scrub rule still matches cleaned text")
    log = pd.concat([cohort[[ID, "Year", "Split"]], scrubbed.drop(columns="Narrative_1_clean")], axis=1)
    log["original_blank"] = raw.str.strip().eq("").to_numpy()
    log["clean_blank"] = clean.eq("")
    review, reviewed_archive_bytes = review_sample(cohort, raw, clean, log)
    features = pd.DataFrame([mechanisms(text) for text in clean]).astype("Int8")
    result = pd.concat([cohort, clean, features], axis=1)
    import json
    from collections import Counter
    from datetime import datetime, timezone

    slots = cohort[ingest.PRODUCT_FIELDS]
    multi_sport = slots.apply(lambda row: len(set(row.dropna()) & set(ingest.PRODUCTS)) >= 2, axis=1)
    ski = cohort["Sport"].eq("Snow skiing")
    snowshoe = raw.str.contains(r"\bsnowshoe\w*", case=False, regex=True)
    previous_audit = ROOT / "outputs/tables/table_s2d_locking_and_rule_audit.csv"
    if before is not None and old_log is not None and prior_sample is not None:
        previous = before.loc[cohort[ID], "Narrative_1_clean"].reset_index(drop=True)
        row_delta = clean.ne(previous)
        changed_ids = set(cohort.loc[row_delta, ID])
        if len(prior_sample) != 200 or not set(prior_sample.index).issubset(set(cohort[ID])):
            raise ValueError("The original audit sample could not be reconciled")
        before_redacted = int(old_log.redacted.sum())
        if previous_audit.exists() and not row_delta.any():
            prior = pd.read_csv(previous_audit).iloc[0]
            before_redacted = int(prior.previous_redacted)
            changed_n, changed_audit = int(prior.changed_n), int(prior.changed_audit_n)
        else:
            changed_n, changed_audit = len(changed_ids), len(changed_ids & set(prior_sample.index))
    elif previous_audit.exists():
        prior = pd.read_csv(previous_audit).iloc[0]
        before_redacted = int(prior.previous_redacted)
        changed_n, changed_audit = int(prior.changed_n), int(prior.changed_audit_n)
    else:
        before_redacted = int(log.redacted.sum())
        changed_n, changed_audit = 0, 0
    audit = pd.DataFrame([{"timestamp_utc": datetime.now(timezone.utc).isoformat(), "n": len(cohort),
        "previous_redacted": before_redacted, "current_redacted": int(log.redacted.sum()), "changed_n": changed_n,
        "changed_audit_n": changed_audit, "old_obs_false_hit_records": int(false_hits.map(bool).sum()),
        "old_obs_false_hit_terms": json.dumps(dict(Counter(term for hits in false_hits for term in hits)), sort_keys=True),
        "multi_sport_n": int(multi_sport.sum()), "multi_sport_percent": 100 * multi_sport.mean(),
        "skiing_n": int(ski.sum()), "snowshoe_n": int((ski & snowshoe).sum()),
        "snowshoe_percent": 100 * float((ski & snowshoe).sum()) / int(ski.sum())}])

    destinations = {"neiss_clean.parquet": "data/processed", "neiss_development.parquet": "data/processed",
                    "neiss_external_validation.parquet": "data/processed", "leakage_audit_sample.csv": "docs",
                    "leakage_scrub_log.csv": "docs", previous_audit.name: "outputs/tables"}
    with ingest.output_stage("g1-scrub") as stage:
        result.to_parquet(stage / "neiss_clean.parquet", index=False, engine="pyarrow")
        for split in AUDIT_QUOTAS:
            output = result.loc[result["Split"].eq(split)]
            output.to_parquet(stage / f"neiss_{split}.parquet", index=False, engine="pyarrow")
        review.to_csv(stage / "leakage_audit_sample.csv", index=False, encoding="utf-8-sig")
        log.to_csv(stage / "leakage_scrub_log.csv", index=False)
        audit.to_csv(stage / previous_audit.name, index=False)
        if reviewed_archive_bytes is not None:
            # Publish the prior review before replacing the working sample, preserving its exact bytes.
            with (ROOT / "docs/leakage_audit_reviewed_g1.csv").open("xb") as archive:
                archive.write(reviewed_archive_bytes)
        for name, directory in destinations.items():
            (stage / name).replace(ROOT / directory / name)
    print(f"{len(result):,} scrubbed records; {log['redacted'].sum():,} redacted; "
          f"{log['clean_blank'].sum():,} blank after cleaning; {len(review)} audit records", flush=True)


if __name__ == "__main__":
    main()
