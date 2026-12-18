# 작업 기록 (MEMORY.md)

진행 중인 변경의 합의와 검증 결과를 적는다. 확정 사항을 [스펙](docs/spec/)이나 [ADR](docs/adr/)에 반영하면 해당 문서의 링크를 남긴다.

## 현재 작업

Gemma 4의 MLX 4비트 모델에 Spider-KO로 학습한 LoRA를 적용했다. 같은 검증 문항에서 학습량, 학습률, 추론 적용 강도에 따른 SQL 실행 정확도와 검증 loss를 비교했다.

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
- 설정 A는 rank 8, alpha 16으로 `q_proj`와 `v_proj`에 적용한다. 같은 학습 문항 200개와 순서를 사용해 학습률 `1e-4`와 `5e-5`를 비교하고 두 실험 모두 100·200문항 시점의 어댑터를 저장한다.
- 학습률, 추론 강도, 체크포인트별 검증 loss 비교는 [09번 노트북](notebooks/09_compare_spider_ko_learning_rate.ipynb)에 모은다. 두 A-100의 실행 점수를 추가로 측정하고, 기준선과 두 A-200의 점수는 같은 98문항의 MLflow 기록을 재사용한다. 검증 loss는 같은 SQL 마스크로 다섯 모델에서 계산한다.

## 미결 질문

- 두 학습률 모두 A-100에서 A-200으로 갈수록 실행 정확도가 일부 회복됐다. 기준선과 비교하면 A-200의 검증 loss는 낮고 실행 정확도도 낮다. 어떤 문항과 SQL 오류 유형에서 이 차이가 생겼는지 검토한다.
- 설정 B는 Attention과 FFN의 기본 텍스트 선형 레이어를 적용 대상으로 하는 후속 비교 후보다. 적용 범위를 넓히는 실험의 우선순위는 설정 A의 문항별 검토 이후에 정한다.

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
- [06번 파일럿](notebooks/06_train_spider_ko_lora_pilot.ipynb)의 저장된 출력에서 학습 12문항과 검증 3문항의 SQL 마스크, GPU 업데이트 3회, 어댑터 갱신과 재로드를 확인했다. 학습은 21.02초였고 GPU 최대 메모리는 17.08 GiB였다.
- [07번 실행 평가](notebooks/07_evaluate_spider_ko_sql.ipynb)의 28문항에서 4비트 기준선은 23문항, A-100은 15문항, A-200은 20문항을 맞혔다. 학습과 동일한 프롬프트를 적용하자 기준선은 23→22, A-200은 20→19문항을 맞혔다.
- [08번 연속 학습](notebooks/08_train_spider_ko_lora_a.ipynb)과 [09번 학습률 비교](notebooks/09_compare_spider_ko_learning_rate.ipynb)에서 같은 순서의 200문항을 사용했다. 두 실행은 업데이트 25회와 50회에 체크포인트를 남겼다. `safetensors.safe_open`으로 파일럿과 네 체크포인트에 각각 176개 어댑터 텐서가 있는지 확인하고, 네 체크포인트의 SHA-256을 MLflow 기록과 대조했다.
- 14개 DB에서 뽑은 같은 98문항의 결과다. 검증 loss에는 SQL 2,716토큰과 종료 196토큰이 포함됐다. 마스크 길이 최댓값은 1,922토큰이었다.

  | 모델 | 정답 | 정상 실행 | 검증 loss |
  | --- | ---: | ---: | ---: |
  | 4비트 기준선 | 81/98 | 95/98 | 3.0465 |
  | A-100 · `1e-4` | 62/98 | 89/98 | 0.3061 |
  | A-200 · `1e-4` | 73/98 | 89/98 | 0.2619 |
  | A-100 · `5e-5` | 69/98 | 87/98 | 0.3253 |
  | A-200 · `5e-5` | 73/98 | 93/98 | 0.2738 |

- 기존 A-200의 추론 강도 0, 0.5, 1.0에서 정답은 각각 81, 77, 73문항이었고 정상 실행은 95, 93, 89문항이었다. 강도 0과 1에서 문항별 출력이 각각 기준선과 기존 A-200 기록에 일치했다.
- `nbformat.validate`와 `ast.parse`로 06~09번의 구조와 코드 셀 구문을 확인했다. 07번의 채점 함수로 저장된 응답 980건을 읽기 전용 SQLite에서 다시 채점해 문항별 결과를 재현했다. MLflow의 98문항 목록과 마스크 집계를 대조했다. GPU 학습·생성·loss 계산은 저장된 결과를 확인했다.

## 다음 작업

- 09번과 MLflow에서 두 학습률별 A-100→A-200의 문항별 변화와 오류 유형을 대조한다. 후속 학습 설정을 정할 때 같은 검증 문항의 실행 정확도와 정상 실행률을 함께 본다.
