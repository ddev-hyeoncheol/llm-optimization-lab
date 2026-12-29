"""Spider-KO 검증 문항의 SQL 중복 제거와 고정 표본 구성."""

import json
import random
from collections import defaultdict

from sqlparse import lexer
from sqlparse.tokens import Comment, Keyword, Name, Whitespace


SEED = 43
CASES_PER_DB = 8


def normalized_sql_key(sql):
    """SQL의 공백·주석·키워드 대소문자를 정규화하고 문자열 값은 보존한다."""
    tokens = [
        value.casefold() if token in Keyword or token in Name else value
        for token, value in lexer.tokenize(sql)
        if token not in Whitespace and token not in Comment
    ]
    if tokens and tokens[-1] == ";":
        tokens.pop()
    return tuple(tokens)


def build_cohort(previous, validation_path, train_path, *, max_per_db=None):
    """DB별로 기존과 다른 정답 SQL을 고르고, SQL당 질문 하나를 추출한다."""
    def sql_key(sql):
        if max_per_db is not None:
            return normalized_sql_key(sql)
        return " ".join(sql.strip().rstrip(";").split())

    if max_per_db is not None and max_per_db < 1:
        raise ValueError("DB별 최대 문항 수는 1 이상이어야 합니다.")
    previous_cases = {case["id"]: case for case in previous["cases"]}
    previous_sql = {(case["db_id"], sql_key(case["gold_sql"])) for case in previous_cases.values()}

    candidates = defaultdict(lambda: defaultdict(list))
    validation_databases = set()
    seen_previous = set()
    with validation_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = json.loads(line)
            question, answer = row["messages"]
            case = {
                "id": f"val-{line_number}",
                "db_id": row["db_id"],
                "prompt": question["content"],
                "gold_sql": answer["content"],
            }
            db_id = case["db_id"]
            validation_databases.add(db_id)
            if case["id"] in previous_cases:
                if case != previous_cases[case["id"]]:
                    raise ValueError(f"기존 평가 문항이 검증 JSONL과 다릅니다. {case['id']}")
                seen_previous.add(case["id"])
                continue

            key = sql_key(case["gold_sql"])
            if (db_id, key) not in previous_sql:
                candidates[db_id][key].append(case)

    with train_path.open(encoding="utf-8") as file:
        training_databases = {json.loads(line)["db_id"] for line in file}
    if validation_databases & training_databases:
        raise ValueError("학습 DB와 검증 DB가 겹칩니다.")
    if seen_previous != previous_cases.keys() or validation_databases != previous["db_sha256"].keys():
        raise ValueError("기존 평가 세트에 기록된 문항 또는 DB 목록이 달라졌습니다.")

    rng = random.Random(SEED)
    cases, excluded_databases = [], []
    for db_id in sorted(validation_databases):
        groups = candidates[db_id]
        count = CASES_PER_DB if max_per_db is None else min(len(groups), max_per_db)
        if count == 0 or len(groups) < count:
            excluded_databases.append(db_id)
            continue
        keys = rng.sample(list(groups), count)
        cases.extend(rng.choice(groups[key]) for key in keys)

    if not cases:
        raise ValueError("기존 평가와 겹치지 않는 검증 문항을 확보하지 못했습니다.")
    return cases, excluded_databases
