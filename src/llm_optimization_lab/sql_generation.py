"""MLX 모델로 SQL을 생성하고 프롬프트별 실행 점수를 계산한다."""

import gc

import mlx.core as mx
from mlx_vlm import generate, load
from tqdm.auto import tqdm

from .sqlite_eval import summarize_predictions


def generate_prediction(model, processor, prompt, settings):
    output = generate(
        model,
        processor,
        prompt,
        max_tokens=settings["max_tokens"],
        temperature=settings["temperature"],
        enable_thinking=settings["enable_thinking"],
        verbose=False,
    )
    return {
        "raw_output": output.text,
        "finish_reason": output.finish_reason,
        "generated_tokens": output.generation_tokens,
    }


def evaluate_prompts(
    model_label,
    *,
    model_dir,
    weights_path=None,
    cases,
    prompts,
    settings,
    evaluator,
    gold_results,
):
    """모델을 한 번 로드해 프롬프트 모드별 채점 결과를 반환한다."""
    adapter_path = str(weights_path) if weights_path is not None else None
    model, processor = load(str(model_dir), adapter_path=adapter_path, lazy=True)
    results = {}

    try:
        for mode, inputs in prompts.items():
            records = []
            for case in tqdm(cases, desc=f"{model_label} / {mode}", unit="문항"):
                prediction = generate_prediction(model, processor, inputs[case["id"]], settings)
                records.append(evaluator.score_case(case, prediction, gold_results))

            result = summarize_predictions(records)
            results[mode] = result
            print(f"{model_label} / {mode} | 정답 {result['metrics']['correct']}/{len(records)}")

        mx.synchronize()
    finally:
        # 다음 모델을 올리기 전에 현재 모델을 해제한다.
        del model, processor
        gc.collect()
        mx.clear_cache()

    return results
