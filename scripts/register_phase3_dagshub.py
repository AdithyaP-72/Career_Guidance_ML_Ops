"""Register or promote/roll back the Phase 3 challenger on DagsHub MLflow.

Keeps automated retraining human-gated:
  --register-challenger   Upload the eligible candidate to DagsHub and tag it @challenger (never changes @champion)
  --promote --approved-by Move @champion -> @challenger (and @previous-champion -> old @champion)
  --rollback --approved-by Restore @champion -> @previous-champion
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

from src.models.evaluate import inputs, read_split
from src.models.register import (
    CHALLENGER,
    CHAMPION,
    PREVIOUS,
    SERVING_FILES,
    current_champion,
    existing_version,
    switch_champion_alias,
)
from src.models.tracking import configure
from src.models.train import log_model
from src.utils import MODELS, REPORTS, get_logger, load_params, read_json, write_json

log = get_logger("phase3.dagshub")
DEFAULT_REPORT = REPORTS / "phase3" / "retraining" / "latest.json"
RENDER_AUDIT = REPORTS / "phase3" / "render_audit.json"


def _sync_dagshub_env() -> None:
    if not os.environ.get("MLFLOW_TRACKING_USERNAME") and os.environ.get("DAGSHUB_USERNAME"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ["DAGSHUB_USERNAME"]
    if not os.environ.get("MLFLOW_TRACKING_PASSWORD") and os.environ.get("DAGSHUB_TOKEN"):
        os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ["DAGSHUB_TOKEN"]


def register_challenger(report_path: Path = DEFAULT_REPORT) -> str | None:
    report = read_json(report_path)
    if report.get("decision") != "eligible":
        log.info("Skipping DagsHub registration: decision is %r", report.get("decision"))
        return None
    _sync_dagshub_env()
    p = load_params()
    model_name = p["register"]["model_name"]
    uri = configure(p["train"]["experiment"])
    if uri.startswith("sqlite"):
        raise SystemExit("MLFLOW_TRACKING_URI must point to DagsHub before registering @challenger.")

    chal = report["challenger"]
    run_key = report["run_key"]
    job_dir = report_path.parent / "runs" / run_key
    model_path = job_dir / "challenger.joblib"
    if not model_path.exists():
        raise SystemExit(f"Missing candidate pipeline: {model_path}")

    client = MlflowClient()
    found = existing_version(client, model_name, chal["model_md5"])
    if found is not None:
        version = str(found.version)
        log.info("Reusing existing DagsHub version %s (%s v%s)", chal["model_md5"], model_name, version)
    else:
        pipe = joblib.load(model_path)
        example = inputs(read_split("test").head(3), "skills_eval")
        real_m = chal["metrics"]["real_2025"]
        synth_m = chal["metrics"]["synthetic_eval"]
        hold_m = chal["metrics"]["synthetic_holdout"]
        hist_m = chal["metrics"]["real_2019"]
        tags = {
            "model": chal["algorithm"],
            "model_md5": chal["model_md5"],
            "validation_status": "passed",
            "phase3_experiment": run_key,
            "data_origin": "real_2025+synthetic_2026",
            "git_commit": report["lineage"]["git_commit"],
            "top3_5skills": str(round(real_m["top3"], 4)),
            "ece_top1_5skills": str(round(real_m["ece"], 4)),
            "ref2019_top3_5skills": str(round(hist_m["top3"], 4)),
            "synthetic_eval_top3": str(round(synth_m["top3"], 4)),
            "synthetic_holdout_top3": str(round(hold_m["top3"], 4)),
        }
        with mlflow.start_run(run_name=f"{chal['algorithm']}-phase3-challenger"):
            mlflow.set_tags(tags)
            mlflow.log_metrics(
                {
                    "top3_5skills": real_m["top3"],
                    "top1_5skills": real_m["top1"],
                    "macro_f1_5skills": real_m["macro_f1"],
                    "ece_top1_5skills": real_m["ece"],
                    "ref2019_top3_5skills": hist_m["top3"],
                    "synthetic_eval_top3": synth_m["top3"],
                    "synthetic_holdout_top3": hold_m["top3"],
                }
            )
            model_uri = log_model(pipe, example)
            for fname in SERVING_FILES:
                mlflow.log_artifact(str(MODELS / fname), artifact_path="serving")
            for fname in ("quality_gate.json", "model_card.md"):
                artifact = job_dir / "evidence" / fname
                if artifact.exists():
                    mlflow.log_artifact(str(artifact), artifact_path="validation")
        mv = mlflow.register_model(model_uri, model_name, tags=tags | {"decision": CHALLENGER})
        version = str(mv.version)

    champ = current_champion(client, model_name)
    if champ and str(champ.version) == version:
        log.info("%s v%s is already @%s", model_name, version, CHAMPION)
        return version
    client.set_registered_model_alias(model_name, CHALLENGER, version)
    log.info("Registered %s v%s as @%s on DagsHub", model_name, version, CHALLENGER)
    return version


def set_production_alias(*, promote: bool, approved_by: str) -> tuple[str, str]:
    _sync_dagshub_env()
    p = load_params()
    model_name = p["register"]["model_name"]
    uri = configure(p["train"]["experiment"])
    if uri.startswith("sqlite"):
        raise SystemExit("MLFLOW_TRACKING_URI must point to DagsHub.")
    client = MlflowClient()
    aliases = client.get_registered_model(model_name).aliases
    champ = aliases.get(CHAMPION)
    if not champ:
        raise SystemExit(f"No @{CHAMPION} alias found on {model_name}.")
    target_alias = CHALLENGER if promote else PREVIOUS
    dest = aliases.get(target_alias)
    if not dest or dest == champ:
        raise SystemExit(f"No distinct @{target_alias} version found to switch to.")
    switch_champion_alias(client, model_name, str(champ), str(dest), aliases.get(PREVIOUS))
    client.set_model_version_tag(model_name, str(dest), "approved_by", approved_by)
    existing_audit = read_json(RENDER_AUDIT).get("audit", []) if RENDER_AUDIT.exists() else []
    existing_audit.append(
        {
            "action": "promoted" if promote else "rolled_back",
            "at": datetime.now(UTC).isoformat(),
            "approved_by": approved_by,
            "from_version": str(champ),
            "to_version": str(dest),
        }
    )
    write_json({"audit": existing_audit}, RENDER_AUDIT)
    log.info("%s @champion switched %s -> %s (approved_by=%s)", model_name, champ, dest, approved_by)
    return str(champ), str(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register-challenger", action="store_true")
    mode.add_argument("--promote", action="store_true")
    mode.add_argument("--rollback", action="store_true")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--approved-by", help="Reviewer name recorded on DagsHub when switching @champion.")
    args = ap.parse_args(argv)
    if (args.promote or args.rollback) and not (args.approved_by or "").strip():
        ap.error("--promote and --rollback require --approved-by.")
    if args.register_challenger:
        ver = register_challenger(args.report)
        if ver:
            print(ver)
    else:
        old_v, new_v = set_production_alias(promote=args.promote, approved_by=args.approved_by.strip())
        print(f"champion v{old_v} -> v{new_v} (approved_by={args.approved_by.strip()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
