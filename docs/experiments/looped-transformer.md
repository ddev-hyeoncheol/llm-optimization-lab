# Looped Transformer 연구 기록 (looped-transformer.md)

[연구별 기록](../../MEMORY.md#연구별-기록) · [연구 모듈](../../src/llm_optimization_lab/looped_transformer/)

## 재개 지점

05번의 반복 경계와 초기 생성 토큰 변화를 우선 분석한다. 06번 레이어 공유 실험은 종료하고 노트북과 전용 모듈을 삭제했다. 기존 결과와 MLflow 기록은 유지한다.

### 종료한 06번 실험 기록

06번은 8,192토큰 원본 평가를 완료했다. SEQUENCE는 첫 문항에서 기호를 반복해 8,192토큰 상한에 도달했고 이후 사용자가 중단했다. 후속 점검은 256토큰으로 제한했다. 1~4번에서 세 조건의 첫 문항을 별도 MLflow 실행과 `sharing-preview-v1/256`에 저장하고 점검한다. 선택적으로 5~7번에서 20문항 전체를 `sharing-v1/256`에 평가한 뒤 8~10번에서 비교한다. 아래는 최초 실행 구성이다.

05번과 같은 입력 및 생성 조건에서 원본과 홀수 레이어 20개를 연속 두 번 또는 블록 전체 두 번 사용하는 경로를 비교한다. 깊이는 모두 40이다. 평균화·학습·모델 저장 없이 조건별 별도 프로세스로 평가한다. 4~6번은 원본, SEQUENCE, CYCLE 순서다. MLflow와 `outputs/looped-transformer/sharing-v1/<상한>/<조건>/`에 문항별 결과와 지표를 남긴다. MLX 활성·피크와 macOS 물리 메모리를 구분한다. 프로세스 최대는 준비 후 0.1초 간격의 관측값이다.

### 05번 분석 기준

05번 완료 결과는 원본 12/20, 16~20 ×2 10/20, 24~28 ×2 12/20, 16~20 ×3 12/20, 24~28 ×3 10/20이다. 모든 반복 조건에서 평균 Thinking 토큰이 늘었다.

[05번 직접 생성](../../notebooks/looped-transformer/05_block_generation.ipynb)은 04번과 같은 경로에서 02번의 BF16 Low-effort 입력만 사용한다. 원본도 다시 생성한다. Temperature 1.0, Top-p 0.95, 8,192토큰 상한과 시드 42~61을 고정한다. 가중치를 공유하고 KV 캐시는 실행 위치별로 분리한다. 5~9번 셀은 조건별로 문항을 저장하고 중단 시 같은 설정으로 재개한다. 10~13번은 완료된 실행을 비교하고 MLflow에 요약을 남긴다.

04번 실행 `b26acdd30f7e4899afa117d7d0681ec6`은 고정 풀이에서 모든 조건이 20문항 모두 같은 1순위를 유지했다(정답 12건). 16~20번은 반복하면서 절대 변화량이 줄었고, 24~28번은 2회 이후 절대 변화량이 비슷한 수준을 유지하며 출력 노름이 커졌다.

[04번 블록 반복](../../notebooks/looped-transformer/04_block_replay.ipynb)은 02번의 동일한 20문항과 풀이를 고정한다. 원본 40블록과 16~20번 또는 24~28번을 총 2·3회 통과하는 45·50블록 경로를 비교한다. 모든 입력 위치에 같은 경로를 적용한다. 블록별·구간별 6개 지표와 마지막 답 직전 전체 어휘에서 정답 토큰의 확률·공동 순위를 측정한다. 자유 생성 성능은 별도 검증한다. 9번 셀에서 GPU 측정 후 해제하고 14번에서 MLflow에 기록한다.

03번 v2 두 실행의 2,400행과 그래프가 일치했다. 추론 중 24~28번은 16~20번보다 20문항 모두 입력 노름과 절대 변화량이 크고 상대 변화량은 작았다.

03번 첫 측정(MLflow `62e75c44d9e6400e877a8b4eb9d0cd46`)에서 추론 중 16~20번 구간의 상대 L2 중앙값은 0.29863, 24~28번은 0.25329였다. 20문항 모두 앞 구간이 더 컸다. 후속 측정은 같은 입력으로 토큰별 절대 L2, 출력/입력 노름 비율, 입력과 변화 벡터의 코사인을 계산한 후 집계한다. 기존 결과는 보존하고 새 결과는 실행 폴더 아래 `delta_metrics/`에 저장한다. 1~3번 변수 유지 시 4번부터, 새 커널은 1번부터 실행한다.

[03번 활성값 분석](../../notebooks/looped-transformer/03_layer_activations.ipynb)은 02번 Low-effort 실행 `cfa7cbf7e47f4e6da4d7d9c6d6582620`의 토큰을 고정한다. 문항별로 프롬프트 끝·추론 중·답 직전의 40개 블록 입출력을 관찰한다. 11~30번 중 추론 위치의 상대 L2 변화가 큰 5개 연속 블록과 겹치지 않는 작은 5개 구간을 대조한다. 위치와 폭은 탐색용 선택이다. 후보의 효과는 이후 같은 깊이로 한 번 더 실행하고 실제 생성 결과를 비교해야 판단할 수 있다.

02번 20문항 결과는 OFF 3개(504.34초), Low-effort 12개(258.61초), ON 12개(4,155.28초) 정답이다. ON은 4문항에서 토큰 상한에 도달했다.

[02번 추론 기준선](../../notebooks/looped-transformer/02_inference_baseline.ipynb)은 MMLU-Pro test만 사용한다. 기존 앞 20문항에 BF16 OFF·Low-effort·ON을 한 번씩 적용한다. 시드 42, temperature 1.0, top_p 0.95, 최대 8,192토큰을 유지한다. 완료 문항별로 MLflow 실행 ID 폴더에 원문과 토큰 ID를 저장한다. 같은 비교 ID와 조건에서 재개한다. 8~9번 셀에서 정확도·생성 시간·추론 토큰 수를 확인한 뒤 확대를 판단한다.

이전 100문항 실험은 BF16 두 문항을 복구한 뒤 중단했다. `outputs/looped-transformer/baseline/`에 `recovered_thinking.json`과 `02_before_thinking_modes.ipynb`를 보존했다. 당시 설정은 시드 42의 기존 100문항을 세 정밀도에서 각각 한 번 평가한다. Thinking ON, temperature 1.0, top_p 0.95, 최대 8,192토큰으로 문항별 시드를 맞춘다. `</think>` 뒤 최종 답만 채점하며 로드와 워밍업을 제외한 소요 시간과 정확도를 MLflow에서 비교한 후 확대 여부를 결정한다.

이전 계획은 시드 42의 기존 100문항 뒤에 질문이 겹치지 않는 900개를 추가해 `outputs/looped-transformer/baseline/mmlu-pro-test-1000-seed42-v1.json`에 고정한다. Thinking OFF, greedy, 최대 16토큰으로 모델별 3회 평가한다. MLflow의 `looped-transformer-granite`에서 comparison_id로 세 실행을 묶는다. 탐색용 표본이므로 최종 검증에서는 별도 문항을 사용한다.

## 이전 실험

- 02번의 이전 설정은 GSM8K와 MMLU-Pro 각각 100문항, 최대 512·16토큰, 시드 42, Thinking OFF, greedy, 3회였다. BF16 첫 회차에서 GSM8K 94%·680.9초, MMLU-Pro 28%·22.6초를 기록한 뒤 실행이 중단됐다. 실행 시간 때문에 GSM8K를 보류했다. 이전 출력은 해당 실행 폴더의 `02_before_mmlu_1000.ipynb`에 보관했다.

[00번 모델 구조 분석](../../notebooks/looped-transformer/00_model_architecture.ipynb)을 완료했다. [01번 양자화](../../notebooks/looped-transformer/01_quantization.ipynb)는 사용자가 셀별로 실행한다. 3·4번에서 각각 Granite 4.2 3B BF16 원본을 MLX affine RTN(그룹 64)으로 변환해 `GENERATED_MODEL_DIR/quantized/`에 저장한다. 5~7번은 실제 파일 크기와 블록별 7개 투영 행렬의 상대 L2 복원 오차를 비교한다.

## 검증 결과

- 06번 256토큰 수정 후 `.venv/bin/python -B`로 nbformat과 10개 셀 컴파일, 입력 해시, 모의 모델과 임시 MLflow에서 1문항·20문항 결과 분리와 비교표를 확인했다. 실제 GPU 생성은 실행하지 않았다.

- 06번은 `.venv/bin/python -B`로 nbformat, 코드 9셀 컴파일과 실제 20문항 입력 해시를 확인했다. 모의 모델과 임시 MLflow SQLite로 세 경로, 3문항 저장 후 중단·재개, 완료 결과 재사용, 메모리 조회와 비교표·그래프를 검증했다. 실제 자식 프로세스의 BF16 GPU 추론과 측정은 사용자가 실행한다.

- 05번은 `HF_HUB_OFFLINE=1 MPLBACKEND=Agg MLFLOW_ENABLE_TELEMETRY=false .venv/bin/python -B`로 13개 코드 셀과 실제 입력 해시, 04번 경로를 확인했다. 모의 생성과 임시 MLflow에서 22건 저장 후 중단·재개, 100건 저장, 조건별 실행 5개와 종합 실행 1개, 비교표와 그림을 검증했다. 02번 모의 중단·재개도 통과했다. 실제 GPU 생성은 사용자가 진행한다.

- 04번은 `HF_HUB_OFFLINE=1 MPLBACKEND=Agg MLFLOW_ENABLE_TELEMETRY=false .venv/bin/python -B`로 노트북 형식, 14개 코드 셀 컴파일, 실제 입력 해시와 정답 단일 토큰을 확인했다. 모의 모델에서 경로 순서, 동점 처리, 활성값 14,760행과 예측 100행, 그림 3개, 임시 MLflow 지표 47개와 로컬 산출물 8개를 검증했다. 실제 BF16 GPU 실행은 사용자가 진행한다.

- 03번 재실행 `5b00382ab48e4d6590c29ef7ec3cb48c`은 이전 3개 지표 버전이었다. 6개 지표 버전을 복원하고 제목에 `v2 (6개 지표)`를 표시했다. 수정 전후 사본은 `outputs/looped-transformer/activations/`의 `03_before_delta_restore.ipynb`와 `03_delta_metrics_v2.ipynb`다. 아래 모의 검증을 다시 통과했다. 별도 GPU 재생은 완료됐고 복원한 노트북 자체의 새 출력은 사용자 실행을 기다린다.

- 03번 확장 후 `HF_HUB_OFFLINE=1 MPLBACKEND=Agg MLFLOW_ENABLE_TELEMETRY=false .venv/bin/python -B`로 입력 20건, 추론 토큰 5,193개와 예제 벡터 4개의 지표를 확인했다. 모의 블록으로 2,400행, 그래프 6개, 후보 비교와 임시 MLflow 기록을 검증했다. 확장 지표의 실제 GPU 측정은 사용자 실행 예정이다.

- 03번은 `HF_HUB_OFFLINE=1 MPLBACKEND=Agg MLFLOW_ENABLE_TELEMETRY=false .venv/bin/python -B`로 nbformat과 10개 코드 셀을 확인했다. 실제 20문항의 입력 해시, 저장된 추론 토큰 5,193개, 최대 재생 길이 1,231개를 대조했다. 모의 블록으로 2,400행 집계, 그림 2개, 후보 선정, JSON·CSV 저장과 임시 MLflow 기록을 검증했다. 실제 Metal 실행과 표준 forward 대조는 사용자 실행 후 확인한다.

- `HF_HUB_OFFLINE=1 MLFLOW_ENABLE_TELEMETRY=false .venv/bin/python -B`로 9개 코드 셀, 20문항 순서와 실제 템플릿을 확인했다. 모의 응답과 임시 MLflow에서 Low-effort 2건 후 중단·재개, 완료 문항 재사용, 3개 실행과 미완성 추론 채점을 검증했다. 실제 GPU 추론은 사용자 실행 예정이다.

- `HF_HUB_OFFLINE=1 MLFLOW_ENABLE_TELEMETRY=false .venv/bin/python -B`로 기존 100문항과 순서, 실제 토크나이저의 Thinking 시작을 확인했다. 임시 MLflow와 모의 생성으로 8개 셀과 미완성 응답 처리, 비교표를 검증했다. 실제 Metal 추론은 사용자가 실행한다.

- 변경한 02번은 `HF_HUB_OFFLINE=1 .venv/bin/python -B`로 고정 표본 재생성, 기존 100문항 일치, 14개 분야 1,000문항 중복 없음과 최대 입력 785토큰을 확인했다. 모의 응답과 임시 MLflow에서 세 모델의 3회 기록과 비교를 검증했다. 실제 추론은 실행하지 않았다.

- 01번 저장 결과와 SSD에서 8bit·4bit 가중치 용량 3.622·1.918 GiB, 평균 상대 L2 오차 0.7383·9.3266%를 확인했다. 저장 출력은 BF16 반올림을 반영한 복원값과 일치했다.
- 02번은 `.venv/bin/python -B`로 두 Parquet의 다운로드 SHA-256, 전체 1,319·12,032개 문항의 정답 형식, 고정 표본 재생성과 원본 토크나이저 입력(최대 522토큰)을 확인했다. 임시 SQLite MLflow와 모의 출력으로 8개 셀, 3개 실행의 회차별 지표와 실행당 아티팩트 8개를 검증했다. 실제 Metal 추론은 실행하지 않았다.

- 00번 저장 출력에서 Metal 로드 후 MLX 활성 메모리 증가량 6.82 GiB, 40개 블록과 파라미터 수 일치, 해제 후 0.00 GiB를 확인했다.
- 01번은 `MPLBACKEND=Agg .venv/bin/python -B`로 nbformat 검증과 7개 코드 셀 컴파일, 실제 경로 확인을 통과했다. 임시 파일과 모의 배열로 용량 절감률과 상대 L2 계산을 확인하고 그래프를 생성했다. 실제 GPU 변환·복원은 사용자 실행 전이다.

- `MPLBACKEND=Agg .venv/bin/python -B`로 nbformat 검증과 코드 셀 8개 컴파일을 통과했다. 1~5번을 SSD 원본으로 실행해 40개 블록, 363개 텐서, 3,659,737,600개 파라미터를 확인했다. 그래프는 비대화형으로 생성했고 Jupyter 표시와 GPU 로드는 미확인이다.

## 논의한 방향

기존 모델의 레이어별 출력 변화를 관찰하고, 일부 레이어를 반복하거나 생략했을 때 정확도와 추론 비용이 어떻게 달라지는지 비교하는 방안을 논의했다.

## 미결 질문

- 같은 깊이에서 반복 위치에 따라 직접 생성한 답의 정확도와 추론 비용이 어떻게 달라지는가?
- 세 정밀도의 정확도와 재현성을 비교한 후 어떤 정밀도를 레이어 반복 실험에 사용할 것인가?
