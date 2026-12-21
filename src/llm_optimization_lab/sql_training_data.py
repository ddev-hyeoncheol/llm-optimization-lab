"""Gemma 4 Text-to-SQL 학습·검증 문항과 정답 마스크 준비."""

import mlx.core as mx
import numpy as np
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.trainer.vlm.cross_entropy.dataset import VisionDataset
from mlx_vlm.trainer.vlm.cross_entropy.runtime import collate_vlm_batch


def prepare_row(row, *, processor, model_config, max_seq_length, template_kwargs):
    """정답 SQL부터 loss에 포함한다. 길이 제한을 넘긴 문항은 None을 반환한다."""
    messages = row["messages"]
    gold_sql = messages[-1]["content"]
    tokenizer = processor.tokenizer
    rendered = apply_chat_template(
        processor, model_config, messages, add_generation_prompt=False, **template_kwargs
    )
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if len(encoded["input_ids"]) > max_seq_length:
        return None

    sql_start = rendered.rindex(gold_sql)
    if not rendered[:sql_start].endswith("<|turn>model\n"):
        raise ValueError("Gemma 4의 답변 시작 위치와 SQL 위치가 일치하지 않습니다.")
    sql_end = sql_start + len(gold_sql)
    sql_positions = [
        index
        for index, (start, end) in enumerate(encoded["offset_mapping"])
        if end > start and start < sql_end and end > sql_start
    ]
    if not sql_positions:
        raise ValueError("정답 SQL에 해당하는 토큰이 없습니다.")

    # 완성된 대화의 토큰 위치를 실제 학습 입력에도 사용할 수 있는지 확인한다.
    prepared = VisionDataset(
        [row], model_config, processor, config={"chat_template_kwargs": template_kwargs}
    )[0]
    input_ids = np.asarray(prepared["input_ids"])
    if not np.array_equal(input_ids, encoded["input_ids"]):
        raise ValueError("마스크 확인용 토큰과 학습 토큰이 다릅니다.")

    attention = np.asarray(prepared["attention_mask"], dtype=bool)
    mask = attention & (np.arange(len(input_ids)) >= sql_positions[0])
    prepared["completion_mask"] = mx.array(mask, dtype=mx.int32)

    batch = collate_vlm_batch(
        [prepared], max_seq_length, pad_to_multiple=1, pad_token_id=tokenizer.pad_token_id
    )
    # Trainer와 동일하게 다음 토큰으로 이동한 뒤 SQL 전체가 포함되는지 검사한다.
    attention = np.asarray(batch["attention_mask"])[0, 1:]
    completion = np.asarray(batch["completion_mask"])[0, 1:]
    supervised = np.flatnonzero(attention & completion) + 1
    if not np.isin(sql_positions, supervised).all() or np.any(supervised < sql_positions[0]):
        raise ValueError("정답 SQL이 빠졌거나 질문 토큰이 loss에 포함됐습니다.")

    return prepared, {"tokens": len(input_ids), "sql_tokens": len(sql_positions)}
