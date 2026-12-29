"""기존 Spider-KO 검증 문항과 겹치지 않는 문항에서 원본과 A-200을 비교한다."""

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

from llm_optimization_lab.common.artifacts import save_json, sha256_file
from llm_optimization_lab.common.paths import generated_model_root
from llm_optimization_lab.fine_tuning.spider_cohort import CASES_PER_DB, SEED, build_cohort
from llm_optimization_lab.fine_tuning.sqlite_eval import SQLiteEvaluator, compare_predictions, database_path

ROOT = Path(__file__).resolve().parents[1]


def load_cohort(fixed_manifest, eval_dir, validation_path, db_dir):
    if fixed_manifest is not None:
        manifest = json.loads(fixed_manifest.read_text(encoding="utf-8"))
        if sha256_file(validation_path) != manifest["validation_jsonl_sha256"]:
            raise ValueError("고정한 검증 세트의 원본 JSONL과 현재 파일이 다릅니다.")
    else:
        previous_path = eval_dir / "validation-7-per-db-v1.json"
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        cases, excluded = build_cohort(previous, validation_path, validation_path.with_name("train.jsonl"))
        db_ids = sorted({case["db_id"] for case in cases})
        manifest = {
            "cases": cases,
            "settings": previous["settings"],
            "db_sha256": {db_id: previous["db_sha256"][db_id] for db_id in db_ids},
            "excluded_databases": excluded,
            "previous_eval_set_id": sha256_file(previous_path),
            "validation_jsonl_sha256": sha256_file(validation_path),
            "seed": SEED,
            "cases_per_db": CASES_PER_DB,
        }

    if {case["db_id"] for case in manifest["cases"]} != set(manifest["db_sha256"]):
        raise ValueError("검증 문항의 DB 목록과 매니페스트의 DB 해시 목록이 다릅니다.")
    for db_id, digest in manifest["db_sha256"].items():
        if sha256_file(database_path(db_dir, db_id)) != digest:
            raise ValueError(f"기존 평가 이후 SQLite 파일이 바뀌었습니다. {db_id}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_index", type=Path, help="평가할 A-200 체크포인트를 기록한 JSON")
    parser.add_argument("--comparison-checkpoint-index", type=Path, help="같은 문항에서 비교할 두 번째 A-200")
    parser.add_argument("--manifest", type=Path, help="이미 고정한 검증 문항과 생성 설정을 기록한 JSON")
    options = parser.parse_args()

    import mlflow
    import mlx.core as mx
    from mlx_vlm.models.gemma4_unified import Gemma4UnifiedProcessor
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    from llm_optimization_lab.fine_tuning.sql_generation import evaluate_prompts

    eval_dir = ROOT / "outputs" / "spider-ko-eval"
    validation_path = ROOT / "outputs" / "spider-ko-sft" / "validation.jsonl"
    db_dir = ROOT / "data" / "spider_data" / "database"
    manifest = load_cohort(options.manifest, eval_dir, validation_path, db_dir)
    cases = manifest["cases"]
    settings = manifest["settings"]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or "http://127.0.0.1:5001")
    model_paths = {"base_4bit": None}
    model_names = set()
    training_params = {}
    indexes = {"a200": options.checkpoint_index}
    if options.comparison_checkpoint_index is not None:
        indexes["comparison_a200"] = options.comparison_checkpoint_index
    for label, index_path in indexes.items():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        checkpoint = index["checkpoint"]
        adapter_path = Path(checkpoint["path"])
        if sha256_file(adapter_path) != checkpoint["sha256"]:
            raise ValueError(f"A-200 체크포인트의 SHA-256이 기록과 다릅니다. {label}")
        training_run = mlflow.get_run(index["training_run_id"])
        if training_run.info.status != "FINISHED":
            raise ValueError(f"학습이 완료된 A-200 체크포인트를 지정하세요. {label}")
        model_names.add(training_run.data.params["base_model"])
        model_paths[label] = adapter_path
        prefix = "" if label == "a200" else f"{label}_"
        training_params.update({
            f"{prefix}training_run_id": training_run.info.run_id,
            f"{prefix}learning_rate": training_run.data.params["learning_rate"],
            f"{prefix}adapter_sha256": checkpoint["sha256"],
        })
    if len(model_names) != 1:
        raise ValueError("같은 원본 모델로 학습한 체크포인트를 지정하세요.")
    model_dir = generated_model_root() / "quantized" / next(iter(model_names))
    if not mx.metal.is_available():
        raise RuntimeError("이 환경에서 Mac GPU를 사용할 수 없습니다.")
    mx.set_default_device(mx.gpu)

    evaluator = SQLiteEvaluator(
        db_dir, timeout_seconds=settings["sqlite_timeout_seconds"], max_result_rows=settings["max_result_rows"]
    )
    gold_results = evaluator.prepare_gold_results(cases)
    config = load_config(model_dir)
    processor = Gemma4UnifiedProcessor.from_pretrained(model_dir, trust_remote_code=False)
    original_prompts = {
        case["id"]: apply_chat_template(
            processor,
            config,
            [{"role": "user", "content": case["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=settings["enable_thinking"],
        )
        for case in cases
    }

    mlflow.set_experiment("spider-ko-gemma4")
    run_name = "spider-ko-held-out-followup" if options.manifest is None else "spider-ko-fixed-holdout"
    with mlflow.start_run(run_name=run_name) as run:
        output_dir = eval_dir / f"followup-{run.info.run_id}"
        manifest_path = output_dir / "manifest.json"
        if options.manifest is None:
            save_json(manifest_path, manifest)
        else:
            output_dir.mkdir(parents=True, exist_ok=False)
            manifest_path.write_bytes(options.manifest.read_bytes())
        mlflow.log_params({
            "base_model": model_dir.name,
            "eval_set_id": sha256_file(manifest_path),
            "examples": len(cases),
            "databases": len(manifest["db_sha256"]),
            "sqlite_version": sqlite3.sqlite_version,
            **training_params,
            **settings,
        })
        mlflow.log_artifact(str(manifest_path))
        print(f"{len(cases)}문항 / {len(manifest['db_sha256'])}개 DB | MLflow {run.info.run_id}", flush=True)

        results = {}
        for label, weights_path in model_paths.items():
            started = time.perf_counter()
            results[label] = evaluate_prompts(
                label,
                model_dir=model_dir,
                weights_path=weights_path,
                cases=cases,
                prompts={"original": original_prompts},
                settings=settings,
                evaluator=evaluator,
                gold_results=gold_results,
            )["original"]
            path = output_dir / f"{label}.json"
            save_json(path, results[label])
            mlflow.log_metrics({
                **{f"{label}_{key}": value for key, value in results[label]["metrics"].items()},
                f"{label}_no_such_column": sum(
                    (row["error"] or "").startswith("no such column:")
                    for row in results[label]["predictions"]
                ),
                f"{label}_evaluation_seconds": time.perf_counter() - started,
            })
            mlflow.log_artifact(str(path))

        comparisons = {"comparison.json": ("base_4bit", "a200")}
        if options.comparison_checkpoint_index is not None:
            comparisons["a200_comparison.json"] = ("a200", "comparison_a200")
            comparisons["base_4bit_comparison_a200.json"] = ("base_4bit", "comparison_a200")
        for filename, (before, after) in comparisons.items():
            comparison_path = output_dir / filename
            records = compare_predictions(results[before], results[after])
            save_json(comparison_path, records)
            mlflow.log_artifact(str(comparison_path))
            print(f"문항별 비교 {comparison_path}", flush=True)


if __name__ == "__main__":
    main()
