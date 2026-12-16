# 작업 기록 (MEMORY.md)

진행 중인 변경의 합의와 검증 결과를 적는다. 확정 사항을 [스펙](docs/spec/)이나 [ADR](docs/adr/)에 반영하면 해당 문서의 링크를 남긴다.

## 현재 작업

Gemma 4의 BF16 추론과 MLX 4비트 양자화 실험을 바탕으로 한국어 Text-to-SQL 미세조정과 평가를 설계한다.

## 현재 합의와 수용 기준

- 이미 설치된 Python 3.12를 사용하고 패키지는 저장소의 `.venv`에 설치한다.
- `uv sync --locked`로 의존성을 재현하고, `uv run --locked jupyter lab`으로 JupyterLab을 실행한다.
- 노트북의 Python 커널은 이 저장소의 `.venv`에서 Python 3.12로 실행된다.
- Hugging Face 모델 폴더와 캐시 경로는 `.env`에 두고, `uv run --locked --env-file .env jupyter lab`으로 JupyterLab에 전달한다. `.env.template`에서 설정 형식을 공유한다.
- 모델과 데이터 다운로드는 [00번 노트북](notebooks/00_download_assets.ipynb)에 정리한다. 모델은 `HF_MODEL_DIR`에, Spider-KO CSV와 원본 Spider 파일은 저장소의 `data/`에 둔다. `data/`는 Git에서 제외한다.
- JupyterLab과 로컬 MLflow는 `./scripts/start-lab.sh`로 함께 시작한다. MLflow는 `127.0.0.1:5001`에서 실행하고 기록은 `outputs/mlflow/`에 둔다. JupyterLab 커널에 `MLFLOW_TRACKING_URI`를 전달한다.

## 논의한 구현 방향

- Spider-KO의 한국어 질문과 원본 Spider의 SQLite DB, 스키마, 정답 SQL을 사용한다. 공식 Train 안에서 DB 단위로 학습과 중간 검증을 나누고 공식 Dev는 최종 평가에 사용한다. Spider 원본과 한국어 번역본은 같은 문항으로 취급한다.
- 동일한 입력과 MLX 실행 조건에서 BF16 원본, 4비트 원본, 4비트 원본에 SQL LoRA를 붙인 모델을 비교한다. 주 지표는 실행 정확도이고 정상 실행률을 함께 기록한다.
- 기존 MLX 4비트 affine 가중치는 고정하고, 질문과 스키마를 받아 정답 SQL을 생성하는 LoRA 어댑터를 학습한다. Completion-only loss가 정답 SQL의 첫 토큰부터 포함하는지 먼저 검증한다.
- [05번 노트북](notebooks/05_check_sql_loss_mask.ipynb)에서는 완성된 대화에서 정답 SQL의 첫 토큰 위치를 찾아 loss 마스크를 보정한다. 학습에 적용할 때는 전처리하는 각 문항에서 SQL이 길이 제한에 잘리지 않는지 확인한다.
- 모델 가중치와 실행별 LoRA 체크포인트는 외장 SSD에 보관한다. 실험 설정과 평가 결과는 저장소의 `outputs/`에 기록한다.
- 06번의 비교 후보는 rank 8의 A(`q_proj`, `v_proj`)와 B(Attention과 FFN의 기본 텍스트 선형 레이어)다. 같은 4비트 모델, 문항 순서, 학습률을 사용하고 100·200문항 시점의 체크포인트를 비교한다. 동일한 검증 문항에서 학습 전후 SQL 실행 정확도를 비교하고 검증 loss와 학습 시간을 MLflow에 기록하는 방향을 검토했다.

## 미결 질문

- 05번 마스크 보정을 학습·검증 문항에 적용한 뒤 최대 시퀀스 길이를 정한다. 100·200문항 비교 전에 짧은 GPU 학습으로 어댑터 갱신, 메모리, 업데이트당 시간을 확인한다.

## 검증 결과

- `.venv/bin/python`과 `tomllib`으로 실행 위치, Python 3.12.15, 버전 고정 및 개발 의존성 선언을 확인했다.
- `uv --no-cache lock --check --offline`으로 171개 패키지의 락파일을 확인했다. `uv --no-cache sync --locked --offline --dry-run`으로 `.venv`의 148개 설치 패키지를 확인했으며 변경이 필요하지 않았다.
- JupyterLab에서 커널이 저장소의 `.venv/bin/python`과 Python 3.12.15를 사용하는 것을 확인했다.
- `.venv/bin/python`에서 `tomllib`과 `json`으로 Ruff의 Python 3.12 대상, 줄 길이 120과 LF 설정 및 EditorConfig·Python·Ruff 권장 확장을 확인했다. 로컬 Ruff 실행 파일을 찾지 못해 확인 범위는 설정 파일 검증까지다.
- `uv run --no-sync --env-file`로 두 파일에서 `HF_MODEL_DIR`, `HF_HUB_CACHE`, `HF_XET_CACHE`가 예상 경로로 로드되는 것을 확인했다. `git check-ignore`로 `.env`에만 제외 규칙이 적용되는 것을 확인했다.
- `nbformat`과 Python `ast`로 노트북 3개의 구조와 코드 셀 구문을 확인했다. 저장된 셀 출력에서 MPS BF16 추론, MLX 4비트 모델 저장과 생성, 두 체크포인트의 토큰 확률 및 답변 비교를 확인했다.
- 설치된 MLX-VLM 0.8.4의 `VisionDataset`으로 SQL 샘플 한 건을 전처리했다. 기본 설정과 `enable_thinking=False`에서 정답 `SELECT COUNT(*) FROM customers;` 중 `customers;` 부분만 loss 마스크에 포함되는 것을 재현했다. 모델의 역전파는 아직 검증하지 않았다.
- `nbformat.validate`, `ast.parse`, `sh -n`으로 다운로드 노트북의 구조와 명령 구문을 확인했다. 임시 ZIP과 CSV로 압축 해제, 재실행, 스키마·SQLite 파일 누락 검출을 확인했다. 실제 다운로드는 실행하지 않았다.
- 경로를 `data/`로 변경한 뒤 임시 ZIP과 CSV로 압축 해제와 파일 확인 셀을 다시 실행했다. `git check-ignore -v`로 데이터 파일이 `/data/` 규칙에 의해 제외되는 것을 확인했다.
- `bash -n scripts/start-lab.sh`로 구문을 확인했다. 모의 프로세스로 시작 실패, 포트 충돌, JupyterLab 종료 코드 전달을 검증했다. 임시 폴더에서 실제 두 서버를 실행해 MLflow 파라미터 기록·조회와 JupyterLab 종료 시 MLflow가 함께 종료되는 것도 확인했다.
- `nbformat.validate`와 `ast.parse`로 00~04번 노트북의 구조와 코드 구문을 확인하고 저장된 출력이 작업 전과 같은지 대조했다. 실제 Spider-KO CSV에서 재생성한 학습 6,291문항과 중간 검증 709문항의 JSONL이 기존 파일과 바이트 단위로 일치했다. 빈 CSV, 필수 열 누락, 공식 Dev DB 중복, 양자화 설정 불일치, 이어쓰기 위치 범위 오류가 명확히 보고되는 것을 확인했다.
- 05번 노트북의 저장된 출력에서 첫 문항의 보정 전 정답 SQL이 7/11토큰, 보정 후 `SELECT`부터 11/11토큰 포함된 것을 확인했다. SQL 앞에서 loss에 포함된 토큰은 0개였다.
- 로컬 Gemma 4 토크나이저로 시드 42로 고른 학습 문항 200개를 분석했다. 전체 대화 길이 중앙값은 274.5토큰, 최댓값은 1,315토큰이었다. 1,024토큰을 넘는 문항은 3개였다.

## 다음 작업

- 06번 노트북에서 SQL 마스크를 적용하고 A 설정으로 역전파, 어댑터 갱신, 체크포인트 저장을 소량 검증한다. 이후 A와 B를 같은 조건으로 비교한다.
- Spider-KO 평가 문항과 SQLite 실행 채점을 준비하고 두 원본 체크포인트의 기준 점수를 측정한다.
