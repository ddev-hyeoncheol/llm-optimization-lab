# 작업 기록 (MEMORY.md)

## 현재 작업

Granite 4.2 3B의 구조 분석과 양자화를 마쳤다. 02번에서 MMLU-Pro 기존 표본 앞 20문항으로 BF16의 Thinking OFF·Low-effort·ON 정확도와 추론 토큰 수, 소요 시간을 비교한다. 사용자 실행을 기다린다.

## 연구별 기록

같은 연구를 이어갈 때는 아래 문서에서 재개 지점과 미결 질문을 확인한다. 기록을 갱신하는 기준은 [공통 지침](.agents/core.md#작업-기록)을 따른다.

| 연구 | 상태 | 참조 문서 |
| --- | --- | --- |
| Looped Transformer | 진행 중 | [연구 준비와 재개 지점](docs/experiments/looped-transformer.md) |
| Fine-tuning | 보류 | [00~15번 실험 조건, 결과와 미결 질문](docs/experiments/fine-tuning.md) |

## 공통 환경과 실행

- 이미 설치된 Python 3.12를 사용하고 패키지는 저장소의 `.venv`에 설치한다.
- `uv sync --locked`로 의존성을 재현하고, `uv run --locked jupyter lab`으로 JupyterLab을 실행한다.
- 노트북의 Python 커널은 이 저장소의 `.venv`에서 Python 3.12로 실행된다.
- Hugging Face 모델 폴더와 캐시 경로는 `.env`에 두고, `uv run --locked --env-file .env jupyter lab`으로 JupyterLab에 전달한다. `.env.template`에서 설정 형식을 공유한다.
- JupyterLab과 로컬 MLflow는 `./scripts/start-lab.sh`로 함께 시작한다. MLflow는 `127.0.0.1:5001`에서 실행하고 기록은 `outputs/mlflow/`에 둔다. JupyterLab 커널에 `MLFLOW_TRACKING_URI`를 전달한다.
- 자동 작업을 허용한 VS Code에서 신뢰된 저장소 폴더를 열면 [포트 감지 작업](.vscode/tasks.json)이 이미 열린 JupyterLab `8888`과 MLflow `5001`의 주소를 출력한다. `task.allowAutomaticTasks`는 기본 프로필의 애플리케이션 설정이며 허용 범위는 모든 신뢰된 워크스페이스다. [저장소 설정](.vscode/settings.json)은 포워딩 감지·복원을 활성화한다. Ports 탭에서 두 포트를 한 번 수동 등록해 같은 원격 워크스페이스에서 복원할 수도 있다. JupyterLab을 `8888`에 고정할 때는 `./scripts/start-lab.sh --no-browser --port=8888 --port-retries=0`으로 시작한다.

## 공통 경로와 모듈

- 다운로드 모델은 `HF_MODEL_DIR`에 두고 직접 만든 모델과 어댑터는 `GENERATED_MODEL_DIR`의 `quantized/`, `adapters/`로 분리한다. 기존 MLflow와 체크포인트 인덱스의 절대 경로를 위해 HF_MODEL_DIR 아래의 기존 4비트 모델 및 adapters 심볼릭 링크를 유지한다.
- [공통 모듈](src/llm_optimization_lab/common/)에서 저장소 경로, 파일 해시와 JSON 저장을 관리한다. 연구별 모듈은 같은 `.venv`를 공유한다.
- 원본 데이터는 `data/`, 실험 기록과 평가 결과는 `outputs/`에 둔다. 두 디렉토리는 Git에서 제외한다.
- 파인튜닝은 잠시 보류한다. 00~15번은 `notebooks/fine-tuning/`에서 유지하고 반복 레이어 연구는 `notebooks/looped-transformer/`로 분리한다. 빈 디렉토리는 Git에 기록되지 않는다.

## 공통 검증 결과

- SSD 이동 전후 양자화 모델 31개 파일과 어댑터 40개 파일의 SHA-256이 일치했다. MLflow DB와 JSON 기록에서 확인한 기존 경로 29개가 유효했고 어댑터 폴더 9개가 학습 실행 ID와 일치했다. 학습 및 추론은 실행하지 않았다.
- 패키지 분리 후 .venv Python으로 16개 노트북의 형식, 코드 컴파일, 저장 출력 보존, 경로와 링크를 확인했다. 공통 및 반복 구조 패키지를 불러올 때 fine_tuning이 로드되지 않았다. Metal 접근이 가능한 환경에서 노트북의 프로젝트 import 12종이 통과했고, 평가 스크립트의 --help도 확인했다.
- 노트북 이동 후 저장소의 Python으로 16개 파일의 nbformat 검증과 코드 셀 컴파일, HEAD 대비 저장 출력 보존 및 노트북 링크를 확인했다. 루트와 notebooks, 두 연구 폴더에서 find_repo_root()가 같은 경로를 반환했다. 학습과 추론은 재실행하지 않았다.
- `.venv/bin/python -B`로 VS Code 설정과 폴더 열기 작업의 JSON을 확인했다. VS Code 소스에서 자동 작업 허용 값의 애플리케이션 범위를 대조해 저장소 설정에서 제거했다. 앞선 모의 실행에서는 작업이 포트 0개, 1개, 2개에서 해당 주소만 출력했다. `git diff --check`를 통과했다. 실제 원격 창의 Ports 항목 생성은 확인하지 못했다.
- `.venv/bin/python`과 `tomllib`으로 실행 위치, Python 3.12.15, 버전 고정 및 개발 의존성 선언을 확인했다.
- `uv --no-cache lock --check --offline`으로 171개 패키지의 락파일을 확인했다. `uv --no-cache sync --locked --offline --dry-run`으로 `.venv`의 148개 설치 패키지를 확인했으며 변경이 필요하지 않았다.
- JupyterLab에서 커널이 저장소의 `.venv/bin/python`과 Python 3.12.15를 사용하는 것을 확인했다.
- `.venv/bin/python`에서 `tomllib`과 `json`으로 Ruff의 Python 3.12 대상, 줄 길이 120과 LF 설정 및 EditorConfig·Python·Ruff 권장 확장을 확인했다. 로컬 Ruff 실행 파일을 찾지 못해 확인 범위는 설정 파일 검증까지다.
- `uv run --no-sync --env-file`로 두 파일에서 `HF_MODEL_DIR`, `HF_HUB_CACHE`, `HF_XET_CACHE`가 예상 경로로 로드되는 것을 확인했다. `git check-ignore`로 `.env`에만 제외 규칙이 적용되는 것을 확인했다.
- `bash -n scripts/start-lab.sh`로 구문을 확인했다. 모의 프로세스로 시작 실패, 포트 충돌, JupyterLab 종료 코드 전달을 검증했다. 임시 폴더에서 실제 두 서버를 실행해 MLflow 파라미터 기록·조회와 JupyterLab 종료 시 MLflow가 함께 종료되는 것도 확인했다.
- 연구 기록 분리 후 Python으로 기존 기록의 본문 보존, 상대 링크와 제목을 검증했다.
- 하네스 갱신(완료) — template/main의 53e2d39에서 공통 지침과 변경 절차, 스펙·ADR 및 커밋 기준을 반영했다. 연구별 기록은 기존 위치에 유지했다. git diff --check와 Python으로 문서 제목, 상대 링크, 앵커와 인덱스 등록을 확인했다.
