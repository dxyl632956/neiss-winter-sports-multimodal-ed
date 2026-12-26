"""Fit ClinicalBERT and multimodal strategies on the development partition."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from transformers import AutoModel, AutoTokenizer


tab = import_module("03_train_tabular")
ROOT, RUN = tab.ROOT, tab.RUN
MODEL_ID = "emilyalsentzer/Bio_ClinicalBERT"
REVISION = "3c22c28ae9c1619228e31dc7630645fee6081c98"
CHECKPOINT = RUN / "Bio_ClinicalBERT"
SOURCE_FILES = ("config.json", "model.safetensors", "vocab.txt")
TEXT_MODEL = "Text-BioClinicalBERT"
FUSIONS = (("Fusion-A", "LightGBM", "fusion_a"), ("Fusion-B", "CatBoost", "fusion_b"))
MAX_TOKENS = 160
TEXT_EPOCHS = 2
TEXT_BATCH = 64


def snapshot(source):
    if not source.exists():
        from huggingface_hub import snapshot_download
        CHECKPOINT.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=CHECKPOINT, allow_patterns=list(SOURCE_FILES))
    elif source.resolve() != CHECKPOINT.resolve():
        CHECKPOINT.mkdir(parents=True, exist_ok=True)
        for name in SOURCE_FILES:
            temporary = CHECKPOINT / f"{name}.tmp"
            shutil.copyfile(source / name, temporary)
            temporary.replace(CHECKPOINT / name)
    return {name: tab.ingest.sha256(CHECKPOINT / name) for name in SOURCE_FILES}


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the installed PyTorch runtime")
    return device


def autocast(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


def pooled(hidden, mask):
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


class ClinicalBert:
    def __init__(self, checkpoint, device, batch_size):
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
        self.model = AutoModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True,
                                               add_pooling_layer=False, attn_implementation="eager").to(device).eval()
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, text, hidden_path=None):
        n = len(text)
        size = self.model.config.hidden_size
        vectors = np.empty((n, size), dtype=np.float32)
        masks = np.zeros((n, MAX_TOKENS), dtype=np.uint8) if hidden_path is not None else None
        hidden = (np.memmap(hidden_path, dtype=np.float16, mode="w+", shape=(n, MAX_TOKENS, size))
                  if hidden_path is not None else None)
        truncated = 0
        for first in range(0, n, self.batch_size):
            last = min(first + self.batch_size, n)
            batch = list(text[first:last])
            lengths = self.tokenizer(batch, truncation=False, return_length=True, verbose=False)["length"]
            truncated += sum(length > MAX_TOKENS for length in lengths)
            tokens = self.tokenizer(batch, truncation=True, padding=True, max_length=MAX_TOKENS,
                                    return_tensors="pt").to(self.device)
            with autocast(self.device):
                output = self.model(**tokens, output_hidden_states=hidden is not None)
            vectors[first:last] = pooled(output.last_hidden_state.float(), tokens.attention_mask).cpu().numpy()
            if hidden is not None:
                length = tokens.attention_mask.shape[1]
                hidden[first:last, :length] = output.hidden_states[-2].to(torch.float16).cpu().numpy()
                masks[first:last, :length] = tokens.attention_mask.cpu().numpy()
        if hidden is not None:
            hidden.flush()
        return vectors, hidden, masks, truncated


class TextClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.block = deepcopy(encoder.encoder.layer[-1]).train()
        self.block.requires_grad_(True)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(encoder.config.hidden_size, 1)

    def forward(self, hidden, mask):
        bias = (1 - mask[:, None, None, :].to(hidden.dtype)) * -10000
        output = self.block(hidden, attention_mask=bias)
        activations = output[0] if isinstance(output, tuple) else output
        return self.classifier(self.dropout(pooled(activations.float(), mask))).squeeze(-1)


def text_batch(hidden, masks, indices, device):
    mask = masks[indices]
    length = int(mask.sum(axis=1).max())
    x = torch.as_tensor(np.asarray(hidden[indices, :length]), device=device)
    return x.float(), torch.as_tensor(mask[:, :length], device=device)


def fine_tune(encoder, hidden, masks, y, indices, seed):
    device = encoder.device
    torch.manual_seed(seed)
    model = TextClassifier(encoder.model).to(device).train()
    parameters = [{"params": model.block.parameters(), "lr": 3e-5},
                  {"params": model.classifier.parameters(), "lr": 5e-4}]
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    generator = np.random.default_rng(seed)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(TEXT_EPOCHS):
        order = generator.permutation(indices)
        for chunk in range(0, len(order), TEXT_BATCH):
            ix = order[chunk:chunk + TEXT_BATCH]
            inputs, mask = text_batch(hidden, masks, ix, device)
            target = torch.as_tensor(y[ix], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss = loss_fn(model(inputs, mask), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
    return model.eval()


@torch.inference_mode()
def text_risk(model, hidden, masks, indices, device):
    predictions = []
    model.eval()
    for start in range(0, len(indices), TEXT_BATCH):
        inputs, mask = text_batch(hidden, masks, indices[start:start + TEXT_BATCH], device)
        with autocast(device):
            logits = model(inputs, mask)
        predictions.append(logits.float().sigmoid().cpu().numpy())
    return np.concatenate(predictions)


def fit_text_only(development, encoder, vectors, hidden, masks, profile="primary"):
    start = perf_counter()
    subset, y = tab.eligible(development, profile)
    folds = tab.fold_numbers(subset) if profile == "dev_2019_2022" else subset["Fold"].to_numpy()
    indices = development.index.get_indexer(subset.index)
    if hidden is None:
        mode = "frozen_embeddings_logistic_head_cpu"
        filename = f"{profile}_{TEXT_MODEL}.joblib"

        def fit(indices, _seed):
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)).fit(vectors[subset_rows[indices]], y[indices])

        def predict(model, indices):
            return model.predict_proba(vectors[subset_rows[indices]])[:, 1]
    else:
        mode = "fine_tuned_last_block_gpu"
        filename = f"{profile}_{TEXT_MODEL}.pt"
        training_outcomes = development["y"].to_numpy(dtype=np.int8)

        def fit(indices, seed):
            begun = perf_counter()
            classifier = fine_tune(encoder, hidden, masks, training_outcomes, subset_rows[indices], seed)
            print(f"ClinicalBERT last block: {len(indices)} development cases, seed {seed}, "
                  f"{perf_counter() - begun:.1f}s", flush=True)
            return classifier

        def predict(model, indices):
            return text_risk(model, hidden, masks, subset_rows[indices], encoder.device)

    subset_rows = indices
    raw, risk, cutoffs, details, platt, cutoff = tab.nested_predictions(folds, y, fit, predict)
    model = fit(np.arange(len(y)), tab.SEED)
    temp = (RUN / filename).with_suffix(".tmp")
    if hidden is None:
        joblib.dump(model, temp, compress=3)
    else:
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temp)
    temp.replace(RUN / filename)
    rows = tab.prediction_rows(subset, y, TEXT_MODEL, profile, folds, raw, risk, cutoffs)
    auc, ap = tab.score_order(rows)
    info = {"name": TEXT_MODEL, "profile": profile, "modality": "text", "file": filename, "mode": mode,
            "platt": platt, "threshold": cutoff, "folds": details, "n_development": len(y),
            "positives": int(y.sum()), "cv_auroc": auc, "cv_auprc": ap, "seconds": round(perf_counter() - start, 3)}
    print(f"{profile} {TEXT_MODEL:19} OOF AUROC {auc:.5f} AP {ap:.5f} ({info['seconds']:.1f}s)", flush=True)
    return rows, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=tab.LEGACY_RUN / "Bio_ClinicalBERT")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    start = perf_counter()
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    sha = tab.ingest.sha256(tab.DEV_PATH)
    baseline = json.loads((RUN / "tabular_manifest.json").read_text(encoding="utf-8"))
    if baseline["development_sha256"] != sha:
        raise RuntimeError("The development data differ from the tabular training run")
    snapshot_hashes = snapshot(args.checkpoint_dir)
    development = tab.read_cohort(tab.DEV_PATH, "development")
    development["Fold"] = tab.fold_numbers(development)
    print(f"Encoder {MODEL_ID}@{REVISION}; PyTorch {torch.__version__}; device {device}", flush=True)
    encoder = ClinicalBert(CHECKPOINT, device, args.batch_size)
    tables, records = [], []
    with TemporaryDirectory(dir=ROOT, prefix=".clinicalbert-activations-") as directory, threadpool_limits(limits=args.threads):
        cache = Path(directory) / "penultimate.dat" if device.type == "cuda" else None
        vectors, hidden, masks, truncated_primary = encoder.encode(tab.narrative(development, "primary"), cache)
        print(f"Encoded {len(development)} primary development narratives; {truncated_primary} truncated", flush=True)
        for profile in ("primary", "dev_2019_2022"):
            rows, info = fit_text_only(development, encoder, vectors, hidden, masks, profile)
            tables.append(rows)
            records.append(info)
        if hidden is not None:
            del hidden, masks
            cache.unlink()
        triage_vectors, _, _, truncated_triage = encoder.encode(tab.narrative(development, "triage"))
        print(f"Encoded {len(development)} triage development narratives; {truncated_triage} truncated", flush=True)
        strict_vectors, _, _, _ = encoder.encode(tab.narrative(development, "strict_triage"))
        for profile in tab.PROFILES:
            candidates = [FUSIONS[0]]
            if profile in {"primary", "strict", "triage", "strict_triage", "admission_only", "group_cv_psu"}:
                candidates.append(FUSIONS[1])
            if profile == "primary" or profile in tab.SECONDARY_PROFILES:
                candidates.append(("Fusion-A-XGB", "XGBoost", "fusion_a"))
            source = strict_vectors if profile in tab.STRICT_TEXT_PROFILES else triage_vectors if profile == "triage" else vectors
            subset, _ = tab.eligible(development, profile)
            for name, model, modality in candidates:
                embeddings = source[development.index.get_indexer(subset.index)] if modality == "fusion_a" else None
                rows, info = tab.fit_classical(development, profile, name, model, modality, args.threads, embeddings)
                tables.append(rows)
                records.append(info)
    race_results = {entry["profile"]: entry["cv_auroc"] for entry in records
                    if entry["name"] == "Fusion-A" and entry["profile"] in {"primary", "with_race"}}
    with (RUN / "dev_mean_embedding.tmp").open("wb") as stream:
        np.save(stream, vectors.mean(axis=0, dtype=np.float64).astype(np.float32), allow_pickle=False)
    (RUN / "dev_mean_embedding.tmp").replace(RUN / "dev_mean_embedding.npy")
    race_delta = race_results["primary"] - race_results["with_race"]
    print(f"Race-exclusion OOF AUROC change: {race_delta:+.8f}", flush=True)
    tab.atomic_parquet(pd.concat(tables, ignore_index=True), RUN / "multimodal_development_oof.parquet")
    tab.atomic_json({"development_sha256": sha, "seed": tab.SEED, "selected_fusion": "Fusion-A",
                     "race_exclusion_development": {**race_results, "auc_delta": race_delta,
                                                    "absolute_delta_below_0_001": abs(race_delta) < .001},
                     "checkpoint": {"model": MODEL_ID, "revision": REVISION, "sha256": snapshot_hashes},
                     "max_tokens": MAX_TOKENS, "truncated_primary": truncated_primary, "truncated_triage": truncated_triage,
                     "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                     "gpu_vram_bytes": torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None,
                     "torch": str(torch.__version__), "threads": args.threads, "epochs": TEXT_EPOCHS if cache else 0,
                     "seconds": round(perf_counter() - start, 3), "models": records}, RUN / "multimodal_manifest.json")


if __name__ == "__main__":
    main()
