"""Prepare the isolated Compose build context, reference and read-only dashboard evidence."""

import argparse
import os
import secrets
import subprocess
import sys
from datetime import UTC, datetime

from scripts.real_2019_baseline import build_2019_bundle
from src.serving.bundle import from_local
from src.utils import REPORTS, ROOT, load_yaml, read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("synthetic-2026", "real-2019"), default="synthetic-2026")
    parser.add_argument("--registry-evidence", action="store_true", help="Read aliases from configured MLflow")
    args = parser.parse_args()
    runtime = ROOT / ".phase3"
    secret_dir = runtime / "secrets"
    secret_dir.mkdir(parents=True, exist_ok=True)
    for name in ("monitoring_token", "grafana_password"):
        path = secret_dir / name
        if not path.exists():
            with path.open("x", encoding="utf-8") as stream:
                stream.write(secrets.token_urlsafe(32))
    bundle = runtime / "bundle"
    if bundle.exists():
        import shutil

        shutil.rmtree(bundle)
    (runtime / "scenario").write_text(args.scenario + "\n", encoding="utf-8")

    selected = read_json(REPORTS / "metrics.json")
    validation = read_json(REPORTS / "validation.json")
    lock = load_yaml(ROOT / "dvc.lock")["stages"]

    if args.scenario == "real-2019":
        bundle_meta, model_meta = build_2019_bundle(bundle)
        ref_out = next(o for o in lock["split"]["outs"] if o["path"] == "data/processed/reference_2019.parquet")
        evidence = {
            "generated_at": datetime.now(UTC).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "run_id": model_meta["run_id"],
            "algorithm": model_meta["algorithm"],
            "model_md5": model_meta["model_sha256"][:32],
            "train_md5": ref_out["md5"],
            "validation": validation["checks"],
            "pipeline": list(lock),
            "dataset": "Naukri 2019",
            "scenario": "real-2019",
            "limitations": [
                "Rule-derived labels",
                "Career exploration only",
                "2019 baseline covers 100 stable roles; 2025 adds 3 emerging roles",
            ],
        }
    else:
        from_local(bundle)
        subprocess.run(
            [sys.executable, "-m", "src.models.drift", "baseline", "--output", str(bundle / "drift_reference.json")],
            cwd=ROOT,
            check=True,
        )
        model_out = next(o for o in lock["select"]["outs"] if o["path"] == "models/model.joblib")
        training = next(o for o in lock["split"]["outs"] if o["path"] == "data/processed/train.parquet")
        evidence = {
            "generated_at": datetime.now(UTC).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "run_id": selected["mlflow_run_id"],
            "algorithm": selected["best_model"],
            "model_md5": model_out["md5"],
            "train_md5": training["md5"],
            "validation": validation["checks"],
            "pipeline": list(lock),
            "dataset": "Naukri 2025",
            "scenario": "synthetic-2026",
            "limitations": [
                "Rule-derived labels",
                "Career exploration only",
                "Synthetic drift is a controlled simulation",
            ],
        }

    if args.registry_evidence:
        from dotenv import load_dotenv
        from mlflow import MlflowClient

        load_dotenv(ROOT / ".env")
        uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        if not uri.startswith("https://dagshub.com/"):
            raise SystemExit("Set the project's DagsHub MLflow tracking URI for registry evidence.")
        client = MlflowClient(tracking_uri=uri)
        name = "career-role-classifier"
        aliases = client.get_registered_model(name).aliases
        evidence["registry"] = {
            alias: {"version": str(version), "algorithm": client.get_model_version(name, version).tags.get("model")}
            for alias, version in aliases.items()
            if alias in {"champion", "previous-champion", "challenger"}
        }
    write_json(evidence, REPORTS / "phase3" / "pipeline.json")
    print(f"Compose bundle ({args.scenario}), drift reference and dashboard evidence are ready.")
    print("Local Grafana login: admin. Password file: .phase3/secrets/grafana_password")


if __name__ == "__main__":
    main()
