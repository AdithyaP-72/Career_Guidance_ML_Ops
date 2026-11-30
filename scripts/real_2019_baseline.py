"""Build deterministic real 2019/2025 partitions and fit the real 2019 baseline model.

Used by the `real-2019` Phase 3 scenario (100% real Naukri postings):
    2019 train (~16,146 rows, 100 roles) -> fit frozen 2019 baseline + drift reference
    2019 eval  (~4,037 rows, 100 roles)  -> normal baseline replay
    2025 eval  (6,844 rows, 103 roles)   -> real drifted incoming traffic
    2025 holdout (6,844 rows, 103 roles) -> untouched veto check after challenger selection
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from scripts.generate_2026_drift import source_group_id
from src.features.build import EXPERIENCE, SKILLS, skill_dropout
from src.models.evaluate import read_split
from src.models.train import build_pipeline
from src.models.validate import evaluate_labelled
from src.utils import MODELS, PROCESSED, ROOT, load_params, read_json, write_json

REAL_2019_RUN_ID = "real-2019-baseline"
ALGORITHM = "complement_nb_cal"
DEFAULT_DATA = ROOT / "data" / "drift"
DEFAULT_MODEL = ROOT / ".phase3" / "real_2019" / "model_2019.joblib"
DEFAULT_META = ROOT / ".phase3" / "real_2019" / "metrics_2019.json"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stratified_split(frame: pd.DataFrame, test_size: float, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    left_idx, right_idx = next(splitter.split(frame, frame["role"]))
    return frame.iloc[left_idx].reset_index(drop=True), frame.iloc[right_idx].reset_index(drop=True)


def _save_frame(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)
    return _sha256(path)


def ensure_real_partitions(data_dir: Path = DEFAULT_DATA) -> dict:
    """Create deterministic 2019 (train/eval) and 2025 (eval/holdout) partitions from real splits."""
    manifest_path = data_dir / "real_2019_manifest.json"
    ref_path = PROCESSED / "reference_2019.parquet"
    test_path = PROCESSED / "test.parquet"
    expected_inputs = {"reference_2019": _sha256(ref_path), "test_2025": _sha256(test_path)}
    split_names = ("real_2019_train", "real_2019_eval", "real_2025_eval", "real_2025_holdout")
    if manifest_path.exists():
        existing = read_json(manifest_path)
        if existing.get("inputs") == expected_inputs and all(
            (data_dir / f"{name}.parquet").exists()
            and _sha256(data_dir / f"{name}.parquet") == existing.get("splits", {}).get(name, {}).get("sha256")
            for name in split_names
        ):
            return existing

    ref_2019 = read_split("reference_2019")
    train_2019, eval_2019 = _stratified_split(ref_2019, test_size=0.2, seed=42)
    test_2025 = read_split("test")
    eval_2025, holdout_2025 = _stratified_split(test_2025, test_size=0.5, seed=42)

    frames = {
        "real_2019_train": train_2019,
        "real_2019_eval": eval_2019,
        "real_2025_eval": eval_2025,
        "real_2025_holdout": holdout_2025,
    }
    splits = {}
    for name, frame in frames.items():
        digest = _save_frame(frame, data_dir / f"{name}.parquet")
        splits[name] = {"rows": len(frame), "classes": int(frame["role"].nunique()), "sha256": digest}

    manifest = {"schema_version": 1, "scenario": "real_2019", "inputs": expected_inputs, "splits": splits}
    write_json(manifest, manifest_path)
    return manifest


def fit_grouped_cal(frame: pd.DataFrame, params: dict) -> tuple[Pipeline, int, float]:
    """Fit calibrated ComplementNB with skill dropout and posting-level grouped CV folds."""
    base = frame[[SKILLS, EXPERIENCE, "role", "family"]].copy()
    base["source_group_id"] = [
        source_group_id(role, family, skills, exp)
        for skills, exp, role, family in base.itertuples(index=False, name=None)
    ]
    train = skill_dropout(base, **params["features"]["dropout"]) if params["train"]["skill_dropout"] else base
    features, target = train[[SKILLS, EXPERIENCE]], train["role"]
    pipe = build_pipeline(ALGORITHM, params)
    calibrated = pipe.named_steps["model"]
    folds = calibrated.cv
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    calibrated.cv = list(splitter.split(features, target, groups=train["source_group_id"]))
    started = time.perf_counter()
    pipe.fit(features, target)
    calibrated.cv = folds
    return pipe, len(train), round(time.perf_counter() - started, 2)


def ensure_2019_model(
    data_dir: Path = DEFAULT_DATA,
    model_path: Path = DEFAULT_MODEL,
    meta_path: Path = DEFAULT_META,
) -> tuple[Pipeline, dict, dict]:
    """Fit or load the frozen real 2019 baseline model."""
    manifest = ensure_real_partitions(data_dir)
    train_2019 = pd.read_parquet(data_dir / "real_2019_train.parquet")
    eval_2019 = pd.read_parquet(data_dir / "real_2019_eval.parquet")
    for frame in (train_2019, eval_2019):
        for col in (SKILLS, "skills_eval"):
            frame[col] = frame[col].map(list)

    train_sha = manifest["splits"]["real_2019_train"]["sha256"]
    if model_path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if meta.get("train_2019_sha256") == train_sha and meta.get("model_sha256") == _sha256(model_path):
            return joblib.load(model_path), meta, manifest

    params = load_params()
    pipe, train_rows, elapsed = fit_grouped_cal(train_2019, params)
    metrics_2019, _ = evaluate_labelled(pipe, eval_2019)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_suffix(".tmp")
    joblib.dump(pipe, tmp, compress=3)
    tmp.replace(model_path)

    meta = {
        "run_id": REAL_2019_RUN_ID,
        "algorithm": ALGORITHM,
        "dataset": "Naukri 2019",
        "train_rows": train_rows,
        "fit_seconds": elapsed,
        "classes": len(pipe.classes_),
        "top3_5skills": round(metrics_2019["top3"], 4),
        "top1_5skills": round(metrics_2019["top1"], 4),
        "macro_f1_5skills": round(metrics_2019["macro_f1"], 4),
        "ece_5skills": round(metrics_2019["ece"], 4),
        "train_2019_sha256": train_sha,
        "model_sha256": _sha256(model_path),
    }
    write_json(meta, meta_path)
    return pipe, meta, manifest


def build_2019_bundle(bundle_dir: Path, data_dir: Path = DEFAULT_DATA) -> tuple[dict, dict]:
    """Package the real 2019 model into an API bundle with its 2019 drift reference."""
    from src.models.drift import build_reference
    from src.serving.bundle import write_local

    pipe, meta, manifest = ensure_2019_model(data_dir)
    train_2019 = pd.read_parquet(data_dir / "real_2019_train.parquet")
    for col in (SKILLS, "skills_eval"):
        train_2019[col] = train_2019[col].map(list)

    bundle_meta = {
        "source": "local",
        "model_name": load_params()["register"]["model_name"],
        "version": "2019-v1",
        "alias": "champion",
        "algorithm": ALGORITHM,
        "run_id": REAL_2019_RUN_ID,
        "top3_5skills": meta["top3_5skills"],
    }
    final_meta = write_local(bundle_dir, pipe, MODELS, bundle_meta)
    reference = build_reference(
        train_2019,
        pipe,
        skills_column=SKILLS,
        model_run_id=REAL_2019_RUN_ID,
        source_sha256=manifest["splits"]["real_2019_train"]["sha256"],
        source="real_2019_train",
    )
    write_json(reference, bundle_dir / "drift_reference.json")
    return final_meta, meta
