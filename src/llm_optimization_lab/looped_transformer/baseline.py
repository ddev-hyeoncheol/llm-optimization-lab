"""Granite의 고정 프롬프트 추론과 정밀도별 MLflow 기록."""

import gc
import hashlib
import json
from importlib.metadata import version
from statistics import mean
from time import perf_counter

import mlflow
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from ..common.artifacts import save_json, sha256_file
from .benchmarks import grade, metrics, reproducibility


def prepare_inputs(source, cases, *, thinking=False, low_effort=False):
    """세 모델에 공통으로 쓸 BF16 원본 토크나이저와 입력 ID를 준비한다."""
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    inputs = {}
    for case in cases:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": case["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking, low_effort=low_effort,
        )
        if thinking and not text.rstrip().endswith("<think>"):
            raise ValueError("Granite Thinking 시작 태그를 확인하세요.")
        if low_effort and (not thinking or "{reasoning effort: low}" not in text):
            raise ValueError("Low-effort 설정이 적용되지 않았습니다.")
        inputs[case["id"]] = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer, inputs


def _sample(scores, temperature, top_p):
    import mlx.core as mx

    if temperature == 0:
        return mx.argmax(scores)
    scores = scores.astype(mx.float32) / temperature
    order = mx.argsort(-scores)
    ranked = scores[order]
    probs = mx.softmax(ranked)
    # 누적 확률이 top_p에 처음 도달하는 토큰까지 후보에 포함한다.
    keep = mx.cumsum(probs) - probs < top_p
    return order[mx.random.categorical(mx.where(keep, ranked, -float("inf")))]


def _set_block_path(model, block_path):
    """새로 로드한 Granite에 1부터 시작하는 실행 경로를 적용한다."""
    net = model.language_model.model
    original = list(net.layers)
    if len(original) != 40 or set(block_path) != set(range(1, 41)):
        raise ValueError("Granite 40개 블록의 실행 경로를 확인하세요.")
    # 동일한 블록 객체를 재사용한다. make_cache는 블록 번호가 아닌 실행 위치별로 캐시를 만든다.
    net.layers = [original[i - 1] for i in block_path]
    cache = model.make_cache()
    if len(cache) != len(block_path) or len({id(slot) for slot in cache}) != len(block_path):
        raise RuntimeError("실행 위치별로 독립적인 KV 캐시가 필요합니다.")


def _generate(model, tokenizer, ids, limit, temperature, top_p):
    import mlx.core as mx

    # 문항마다 캐시를 분리하고 첫 토큰까지는 프롬프트 처리 시간을 포함한다.
    cache = model.make_cache()
    generated = []
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter()
    x = mx.array([ids])
    for step in range(limit):
        logits = model.language_model(x, cache=cache).logits
        token = _sample(logits[0, -1], temperature, top_p).item()
        if step == 0:
            first = perf_counter()
        generated.append(token)
        if token == tokenizer.eos_token_id:
            break
        x = mx.array([[token]])
    end = perf_counter()
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=False),
        "finish": "stop" if generated[-1] == tokenizer.eos_token_id else "length",
        "tokens": len(generated), "token_ids": generated,
        "ttft_ms": (first - start) * 1000,
        "decode_seconds": end - first if len(generated) > 1 else 0.0,
        "peak_gib": mx.get_peak_memory() / 2**30,
    }


def _round_metrics(rows):
    return {
        **metrics(rows),
        "mean_thinking_tokens": mean(row["thinking_tokens"] for row in rows),
        "mean_tokens": mean(row["tokens"] for row in rows),
    }


def _evaluate(model, tokenizer, inputs, cases, limits, repeats, directory, *, thinking, temperature, top_p, seed):
    import mlx.core as mx

    history = {dataset: [] for dataset in limits}
    times = {dataset: [] for dataset in limits}
    for repeat in range(1, repeats + 1):
        for dataset, rounds in history.items():
            subset = [case for case in cases if case["dataset"] == dataset]
            rows = []
            folder = directory / f"{dataset}-{repeat}"
            progress = tqdm(subset, desc=f"{repeat}/{repeats} · {dataset}")
            for index, case in enumerate(progress):
                path = folder / f"{index + 1:03d}.json"
                if path.exists():
                    row = json.loads(path.read_text(encoding="utf-8"))
                    if row["id"] != case["id"]:
                        raise ValueError(f"저장된 문항 순서가 다릅니다. {path}")
                    rows.append(row)
                    continue
                generation_seed = seed + (repeat - 1) * len(subset) + index
                mx.random.seed(generation_seed)
                prediction = _generate(model, tokenizer, inputs[case["id"]], limits[dataset], temperature, top_p)
                ids = prediction["token_ids"]
                # 시작 태그는 프롬프트에 있으므로 생성된 종료 태그 앞까지만 센다.
                n, final_ids = 0, ids
                if thinking:
                    end = tokenizer.convert_tokens_to_ids("</think>")
                    if end in ids:
                        n = ids.index(end)
                        final_ids = ids[n + 1:]
                    else:
                        n = len(ids) - int(ids[-1] == tokenizer.eos_token_id)
                        final_ids = []
                answer, correct = grade(case, tokenizer.decode(final_ids, skip_special_tokens=True))
                row = {
                    "id": case["id"], "gold": case["gold"], "answer": answer, "correct": correct,
                    "generation_seed": generation_seed, "input_token_ids": inputs[case["id"]],
                    "thinking_tokens": n, "seconds": prediction["ttft_ms"] / 1000 + prediction["decode_seconds"],
                    **prediction,
                }
                save_json(path, row)
                rows.append(row)
                progress.set_postfix(think=n, tokens=row["tokens"], seconds=round(row["seconds"], 1))
            times[dataset].append(sum(row["seconds"] for row in rows))
            rounds.append(rows)
            report = _round_metrics(rows)
            report["elapsed_seconds"] = times[dataset][-1]
            path = directory / f"{dataset}-{repeat}.json"
            save_json(path, {"metrics": report, "predictions": rows})
            mlflow.log_artifact(str(path))
            mlflow.log_metrics({f"{dataset}.{k}": v for k, v in report.items()}, step=repeat)
            print(f"{dataset} | 정답 {report['accuracy']:.1%} · 파싱 {report['parse_rate']:.1%}")

    summary = {}
    for dataset, rounds in history.items():
        values = [_round_metrics(rows) for rows in rounds]
        stats = {k: mean(v[k] for v in values) for k in values[0]}
        stats["peak_gib"] = max(v["peak_gib"] for v in values)
        stats["elapsed_seconds"] = mean(times[dataset])
        stats["mean_seconds"] = stats["elapsed_seconds"] / len(rounds[0])
        if len(rounds) > 1:
            stats.update(reproducibility(rounds))
        summary[dataset] = stats
        mlflow.log_metrics({f"summary.{dataset}.{k}": v for k, v in stats.items()})
    return summary


def run_baseline(
    label, model_dir, *, manifest_path, tokenizer, inputs, limits, repeats, comparison_id,
    thinking=False, temperature=0.0, top_p=1.0, low_effort=False, resume=False,
    condition=None, block_path=None,
):
    """한 모델의 반복 평가를 실행한다. MLflow 실행 ID별로 원문과 채점 결과를 보관한다."""
    import mlx.core as mx
    from mlx_vlm.utils import load_model

    if not mx.metal.is_available():
        raise RuntimeError("Metal GPU가 필요합니다.")
    mx.set_default_device(mx.gpu)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if list(inputs) != [case["id"] for case in manifest["cases"]]:
        raise ValueError("고정 표본과 입력 순서가 다릅니다. 2~4번 셀을 다시 실행하세요.")
    config = json.loads((model_dir / "config.json").read_text())
    quant = config.get("quantization")
    if label == "BF16":
        valid = not quant and config.get("dtype") == "bfloat16"
    else:
        valid = quant and (quant["bits"], quant["group_size"], quant["mode"]) == (int(label[:-3]), 64, "affine")
    if not valid or config["num_hidden_layers"] != 40 or config["model_type"] != "granite":
        raise ValueError(f"모델 설정을 확인하세요. {model_dir}")
    if not limits or set(limits) != {case["dataset"] for case in manifest["cases"]}:
        raise ValueError("평가 대상과 고정 표본의 데이터셋이 다릅니다.")
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError('temperature 또는 top_p 범위를 확인하세요.')
    if repeats < 1 or any(limit < 1 for limit in limits.values()):
        raise ValueError("반복은 1회 이상, 생성 한도는 1 이상이어야 합니다.")

    mode = "low" if low_effort else "on" if thinking else "off"
    params = {
        "comparison_id": comparison_id, "precision": label, "model": model_dir.name,
        "config_sha256": sha256_file(model_dir / "config.json"),
        "sample_sha256": sha256_file(manifest_path), "seed": manifest["seed"],
        "datasets": ",".join(limits), "count_per_dataset": manifest["count"], "repeats": repeats,
        "inputs_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
        "thinking": thinking, "decoding": "sampling" if temperature else "greedy",
        "temperature": temperature, "top_p": top_p, "batch_size": 1,
        "quantization": str(quant), "max_tokens": json.dumps(limits, sort_keys=True),
        "mlx": version("mlx"), "mlx_vlm": version("mlx-vlm"), "transformers": version("transformers"),
        "mode": mode, "low_effort": low_effort,
    }
    if (condition is None) != (block_path is None):
        raise ValueError("반복 조건과 블록 경로를 함께 지정하세요.")
    if block_path is not None:
        params.update(condition=condition, depth=len(block_path), block_path=json.dumps(block_path),
                      method="free_generation", cache_policy="per_execution_position")
    # 실행 조건과 실제 입력이 모두 일치할 때만 같은 MLflow 실행을 이어간다.
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    state = manifest_path.parent / "resume" / f"{key}.json"
    previous = json.loads(state.read_text()) if resume and state.exists() else {}
    if "summary" in previous:
        return previous
    name = f"02-{label}-{mode}-{comparison_id}"
    if block_path is not None:
        name = f"05-{label}-{mode}-{condition}-{comparison_id}"
    with mlflow.start_run(run_id=previous.get("run_id"), run_name=name) as run:
        run_id = run.info.run_id
        directory = manifest_path.parent / run_id
        print(f"{label} · {mode} · MLflow {run_id}", flush=True)
        mlflow.log_params(params)
        if resume:
            save_json(state, {"run_id": run_id})
        mlflow.log_artifact(str(manifest_path))
        model = load_model(model_dir, lazy=False)
        try:
            if block_path is not None:
                model.eval()
                _set_block_path(model, block_path)
            # 최초 커널 준비 비용을 측정에서 제외한다.
            _generate(model, tokenizer, tokenizer.encode("Hello", add_special_tokens=False), 2, temperature, top_p)
            summary = _evaluate(
                model, tokenizer, inputs, manifest["cases"], limits, repeats, directory,
                thinking=thinking, temperature=temperature, top_p=top_p, seed=manifest["seed"],
            )
        finally:
            del model
            gc.collect()
            mx.clear_cache()
        report = {"run_id": run_id, "precision": label, "summary": summary}
        save_json(directory / "summary.json", report)
        mlflow.log_artifact(str(directory / "summary.json"))
    if resume:
        save_json(state, report)
    return report
