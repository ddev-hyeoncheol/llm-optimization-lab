"""Spider SQL의 읽기 전용 실행과 결과 채점."""

import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import sqlparse


def database_path(db_dir: Path, db_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", db_id):
        raise ValueError(f"유효하지 않은 DB 이름입니다. {db_id!r}")
    path = db_dir / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _extract_select(text):
    # Gemma 4의 빈 thought 채널은 SQL 앞에 붙을 수 있다.
    empty_thought = "<|channel>thought\n<channel|>"
    sql = text.strip().removeprefix(empty_thought).strip()
    fence = re.fullmatch(r"```[^\n`]*\n(.*?)\n```", sql, flags=re.DOTALL)
    if fence:
        sql = fence.group(1).strip()

    statements = sqlparse.parse(sql)
    if len(statements) != 1 or statements[0].get_type() != "SELECT":
        raise ValueError("SELECT 문 하나를 찾지 못했습니다.")
    return sql, statements[0]


def _authorize_select(action, _arg1, function_name, _database, _source):
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_DENY if (function_name or "").lower() == "load_extension" else sqlite3.SQLITE_OK
    if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _has_top_level_order_by(statement):
    return any(
        token.is_keyword and " ".join(token.normalized.upper().split()) == "ORDER BY"
        for token in statement.tokens
    )


def _rows_match(expected, actual, ordered):
    expected_width, expected_rows = expected
    actual_width, actual_rows = actual
    if expected_width != actual_width:
        return False
    if ordered:
        return expected_rows == actual_rows

    # 행 순서를 무시할 때도 중복 행의 개수는 비교한다.
    return Counter(expected_rows) == Counter(actual_rows)


def _rows_match_ignoring_column_order(expected, actual, ordered):
    expected_width, expected_rows = expected
    actual_width, actual_rows = actual
    if expected_width != actual_width or len(expected_rows) != len(actual_rows):
        return False
    if _rows_match(expected, actual, ordered):
        return True
    if expected_width < 2:
        return False

    expected_columns = list(zip(*expected_rows))
    actual_columns = list(zip(*actual_rows))
    if ordered:
        return Counter(expected_columns) == Counter(actual_columns)

    # 같은 값의 분포를 가진 열끼리만 짝짓고, 모든 행에 같은 열 배치를 적용한다.
    expected_profiles = [Counter(column) for column in expected_columns]
    actual_profiles = [Counter(column) for column in actual_columns]
    candidates = [
        [index for index, profile in enumerate(actual_profiles) if profile == expected_profile]
        for expected_profile in expected_profiles
    ]
    column_order = sorted(range(expected_width), key=lambda index: len(candidates[index]))
    expected_prefixes = [
        Counter(zip(*(expected_columns[index] for index in column_order[:width])))
        for width in range(1, expected_width + 1)
    ]

    def match_columns(chosen):
        depth = len(chosen)
        if depth == expected_width:
            return True
        tried_columns = set()
        for index in candidates[column_order[depth]]:
            column = actual_columns[index]
            if index in chosen or column in tried_columns:
                continue
            tried_columns.add(column)
            next_chosen = (*chosen, index)
            actual_prefix = Counter(zip(*(actual_columns[i] for i in next_chosen)))
            if actual_prefix == expected_prefixes[depth] and match_columns(next_chosen):
                return True
        return False

    return match_columns(())


class SQLiteEvaluator:
    """같은 DB 경로와 실행 제한으로 정답 SQL과 모델 SQL을 평가한다."""

    def __init__(self, db_dir: Path, *, timeout_seconds: float, max_result_rows: int):
        self.db_dir = db_dir
        self.timeout_seconds = timeout_seconds
        self.max_result_rows = max_result_rows

    def prepare_gold_results(self, cases):
        """문항별 정답 결과와 행 순서 비교 여부를 계산한다."""
        gold_results = {}
        for case in cases:
            try:
                sql, statement = _extract_select(case["gold_sql"])
                expected = self._execute_sql(case["db_id"], sql)
            except (sqlite3.Error, ValueError, sqlparse.exceptions.SQLParseError) as error:
                raise RuntimeError(f"정답 SQL 실행 실패 {case['id']} / {case['db_id']}: {error}") from error
            gold_results[case["id"]] = (expected, _has_top_level_order_by(statement))
        return gold_results

    def score_case(self, case, prediction, gold_results, *, ignore_column_order=False):
        """SQL을 실행하고 필요하면 전체 결과에 동일한 열 재배치를 허용한다."""
        record = {
            "id": case["id"],
            "db_id": case["db_id"],
            "gold_sql": case["gold_sql"],
            **prediction,
            "generated_sql": None,
            "error": None,
        }
        if prediction["finish_reason"] == "length":
            return {**record, "status": "length_limit"}

        try:
            sql, _ = _extract_select(prediction["raw_output"])
        except (ValueError, sqlparse.exceptions.SQLParseError) as error:
            return {**record, "status": "invalid_output", "error": str(error)}

        record["generated_sql"] = sql
        try:
            actual = self._execute_sql(case["db_id"], sql)
        except (sqlite3.Error, ValueError) as error:
            return {**record, "status": "execution_error", "error": str(error)}

        expected, ordered = gold_results[case["id"]]
        rows_match = _rows_match_ignoring_column_order if ignore_column_order else _rows_match
        status = "correct" if rows_match(expected, actual, ordered) else "wrong_result"
        return {**record, "status": status, "gold_rows": len(expected[1]), "generated_rows": len(actual[1])}

    def _execute_sql(self, db_id, sql):
        uri = database_path(self.db_dir, db_id).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)) as db:
            db.execute("PRAGMA query_only = ON")
            db.set_authorizer(_authorize_select)
            # SQLite가 실행 중 일정 간격마다 시간 제한을 확인한다.
            deadline = time.monotonic() + self.timeout_seconds
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1_000)
            cursor = db.execute(sql)
            rows = cursor.fetchmany(self.max_result_rows + 1)
            if len(rows) > self.max_result_rows:
                raise ValueError(f"결과가 {self.max_result_rows:,}행을 넘습니다.")
            return len(cursor.description), rows


def summarize_predictions(records):
    """문항별 상태에서 실행 정확도와 정상 실행률을 집계한다."""
    counts = Counter(record["status"] for record in records)
    correct = counts["correct"]
    total = len(records)
    return {
        "metrics": {
            "correct": correct,
            "execution_accuracy": correct / total,
            "execution_success_rate": (correct + counts["wrong_result"]) / total,
        },
        "counts": dict(counts),
        "predictions": records,
    }


def compare_predictions(baseline, adapter):
    """정답 전환과 문항별 SQL을 같은 레코드에서 대조할 수 있게 묶는다."""
    transitions = {
        (True, True): "both_correct",
        (True, False): "regression",
        (False, True): "gain",
        (False, False): "both_incorrect",
    }
    rows = []
    for before, after in zip(baseline["predictions"], adapter["predictions"], strict=True):
        keys = ("id", "db_id", "gold_sql")
        if any(before[key] != after[key] for key in keys):
            raise ValueError("두 모델의 평가 문항 또는 순서가 다릅니다.")
        correctness = before["status"] == "correct", after["status"] == "correct"
        rows.append({
            **{key: before[key] for key in keys},
            "transition": transitions[correctness],
            "base_status": before["status"],
            "adapter_status": after["status"],
            "base_sql": before["generated_sql"],
            "adapter_sql": after["generated_sql"],
            "base_error": before["error"],
            "adapter_error": after["error"],
        })
    return rows
