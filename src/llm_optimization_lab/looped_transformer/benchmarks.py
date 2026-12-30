"""Granite 기준선 실험의 고정 표본, 답안 추출과 반복 비교."""

import json
import random
import re
from decimal import Decimal
from statistics import mean, median

import pyarrow.parquet as pq

from ..common.artifacts import save_json, sha256_file


FILES = {
    "gsm8k": "gsm8k/main/test-00000-of-00001.parquet",
    "mmlu-pro": "mmlu-pro/data/test-00000-of-00001.parquet",
}
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


def _case(dataset, index, row):
    question = row["question"].strip()
    choices = row.get("options", [])
    if dataset == "gsm8k":
        match = re.search(rf"####\s*({NUMBER})\s*$", row["answer"])
        if not match:
            raise ValueError(f"GSM8K 정답 형식 오류: {index}")
        gold = match[1].replace(",", "")
        prompt = f"{question}\nSolve briefly. End with a separate line: #### <number>"
    else:
        gold = row["answer"]
        if not (0 <= row["answer_index"] < len(choices) and gold == chr(65 + row["answer_index"])):
            raise ValueError(f"MMLU-Pro 선택지 오류: {index}")
        options = "\n".join(f"{chr(65 + i)}. {value}" for i, value in enumerate(choices))
        prompt = f"{question}\n{options}\nReply with only the letter of the correct option."
    return {
        "id": f"{dataset}-{index}", "dataset": dataset, "prompt": prompt, "gold": gold,
        "choice_count": len(choices), "category": row.get("category"), "question_id": row.get("question_id"),
    }


def _sample_indices(rows, seed, count):
    # 이전 100문항 실험과 같은 시드·순서를 유지하고 이후 문항은 질문 중복을 건너뛴다.
    rng = random.Random(seed)
    indices = rng.sample(range(len(rows)), min(100, count))
    seen = {rows[i]["question"].strip() for i in indices}
    if len(seen) != len(indices):
        raise ValueError("기존 표본에 같은 질문이 있습니다.")
    if count > len(indices):
        for i in rng.sample(range(len(rows)), len(rows)):
            question = rows[i]["question"].strip()
            if question not in seen:
                seen.add(question)
                indices.append(i)
                if len(indices) == count:
                    break
    if len(indices) != count:
        raise ValueError("서로 다른 질문이 부족합니다.")
    return indices


def fixed_sample(data_dir, path, seed=42, count=100, *, datasets=tuple(FILES)):
    """테스트 파일에서 고정 표본을 만든다. 기존 목록과 다르면 덮어쓰지 않는다."""
    manifest = {"seed": seed, "count": count, "sources": {}, "cases": []}
    for dataset in datasets:
        source = data_dir / FILES[dataset]
        rows = pq.read_table(source).to_pylist()
        manifest["sources"][dataset] = {"rows": len(rows), "sha256": sha256_file(source)}
        selected = _sample_indices(rows, seed, count)
        manifest["cases"].extend(_case(dataset, i, rows[i]) for i in selected)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"기존 표본과 다릅니다. 원본 또는 설정을 확인하세요. {path}")
    else:
        save_json(path, manifest)
    return manifest


def grade(case, text):
    """마지막 줄의 명시적 답만 채점한다. 추출 실패는 오답으로 집계한다."""
    line = text.strip().split("\n")[-1].strip().replace("**", "")
    if case["dataset"] == "gsm8k":
        match = re.fullmatch(rf"(?:####\s*|(?:final )?answer:\s*)?\$?({NUMBER})\.?", line, re.I)
        if match:
            answer = Decimal(match[1].replace(",", ""))
            return format(answer.normalize(), "f"), answer == Decimal(case["gold"])
    else:
        match = re.fullmatch(r"(?:(?:FINAL )?ANSWER:\s*)?\(?([A-Z])\)?[.]?", line.upper())
        if match and ord(match[1]) - 65 < case["choice_count"]:
            return match[1], match[1] == case["gold"]
    return None, False


def metrics(rows):
    """한 데이터셋의 문항별 결과를 집계한다. TTFT 이후 생성된 토큰만 속도에 반영한다."""
    seconds = sum(r["decode_seconds"] for r in rows)
    tokens = sum(r["tokens"] - 1 for r in rows)
    return {
        "accuracy": mean(r["correct"] for r in rows),
        "parse_rate": mean(r["answer"] is not None for r in rows),
        "length_limit_rate": mean(r["finish"] == "length" for r in rows),
        "ttft_ms": median(r["ttft_ms"] for r in rows),
        "decode_tps": tokens / seconds if seconds else 0.0,
        "peak_gib": max(r["peak_gib"] for r in rows),
    }


def reproducibility(rounds):
    """모든 회차에서 같은 문항의 출력, 추출 답, 정오가 일치한 비율을 구한다."""
    if len(rounds) < 2 or not rounds[0]:
        raise ValueError("최소 두 회차의 결과가 필요합니다.")
    groups = list(zip(*rounds, strict=True))
    if any(len({r["id"] for r in group}) != 1 for group in groups):
        raise ValueError("회차별 문항 순서가 다릅니다.")
    return {
        "text_match": mean(len({r["text"] for r in group}) == 1 for group in groups),
        "answer_match": mean(
            group[0]["answer"] is not None and len({r["answer"] for r in group}) == 1 for group in groups
        ),
        "correctness_match": mean(len({r["correct"] for r in group}) == 1 for group in groups),
    }
