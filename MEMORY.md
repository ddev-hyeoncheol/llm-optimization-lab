# 작업 기록 (MEMORY.md)

진행 중인 변경의 합의와 검증 결과를 적는다. 확정 사항을 [스펙](docs/spec/)이나 [ADR](docs/adr/)에 반영하면 해당 문서의 링크를 남긴다.

## 현재 작업

`uv`로 구성한 Python 3.12와 JupyterLab 환경에서 Gemma 4의 BF16 추론, 4비트 양자화, 토큰 확률 및 생성 답변 비교를 진행한다.

## 현재 합의와 수용 기준

- 이미 설치된 Python 3.12를 사용하고 패키지는 저장소의 `.venv`에 설치한다.
- `uv sync --locked`로 의존성을 재현하고, `uv run --locked jupyter lab`으로 JupyterLab을 실행한다.
- 노트북의 Python 커널은 이 저장소의 `.venv`에서 Python 3.12로 실행된다.
- Hugging Face 모델 폴더와 캐시 경로는 `.env`에 두고, `uv run --locked --env-file .env jupyter lab`으로 JupyterLab에 전달한다. `.env.template`에서 설정 형식을 공유한다.

## 미결 질문

<!-- 아직 합의되지 않았거나 실험 후 결정할 항목을 적는다. -->

## 검증 결과

- `.venv/bin/python`과 `tomllib`으로 실행 위치, Python 3.12.15, 버전 고정 및 개발 의존성 선언을 확인했다.
- `uv --no-cache lock --check --offline`으로 171개 패키지의 락파일을 확인했다. `uv --no-cache sync --locked --offline --dry-run`으로 `.venv`의 148개 설치 패키지를 확인했으며 변경이 필요하지 않았다.
- JupyterLab에서 커널이 저장소의 `.venv/bin/python`과 Python 3.12.15를 사용하는 것을 확인했다.
- `.venv/bin/python`에서 `tomllib`과 `json`으로 Ruff의 Python 3.12 대상, 줄 길이 120과 LF 설정 및 EditorConfig·Python·Ruff 권장 확장을 확인했다. 로컬 Ruff 실행 파일을 찾지 못해 확인 범위는 설정 파일 검증까지다.
- `uv run --no-sync --env-file`로 두 파일에서 `HF_MODEL_DIR`, `HF_HUB_CACHE`, `HF_XET_CACHE`가 예상 경로로 로드되는 것을 확인했다. `git check-ignore`로 `.env`에만 제외 규칙이 적용되는 것을 확인했다.
- `nbformat`과 Python `ast`로 노트북 3개의 구조와 코드 셀 구문을 확인했다. 저장된 셀 출력에서 MPS BF16 추론, MLX 4비트 모델 저장과 생성, 두 체크포인트의 토큰 확률 및 답변 비교를 확인했다.

## 다음 작업

- Text-to-SQL 실험에 사용할 평가 데이터와 실행 정확도 채점 방식을 검토한다.
