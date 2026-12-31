# Looped Transformer 연구 기록 (looped-transformer.md)

[연구별 기록](../../MEMORY.md#연구별-기록) · [연구 모듈](../../src/llm_optimization_lab/looped_transformer/)

## 재개 지점

02번 20문항 결과는 OFF 3개(504.34초), Low-effort 12개(258.61초), ON 12개(4,155.28초) 정답이다. ON은 4문항에서 토큰 상한에 도달했다.

[02번 추론 기준선](../../notebooks/looped-transformer/02_inference_baseline.ipynb)은 MMLU-Pro test만 사용한다. 기존 앞 20문항에 BF16 OFF·Low-effort·ON을 한 번씩 적용한다. 시드 42, temperature 1.0, top_p 0.95, 최대 8,192토큰을 유지한다. 완료 문항별로 MLflow 실행 ID 폴더에 원문과 토큰 ID를 저장한다. 같은 비교 ID와 조건에서 재개한다. 8~9번 셀에서 정확도·생성 시간·추론 토큰 수를 확인한 뒤 확대를 판단한다.

이전 100문항 실험은 BF16 두 문항을 복구한 뒤 중단했다. `outputs/looped-transformer/baseline/`에 `recovered_thinking.json`과 `02_before_thinking_modes.ipynb`를 보존했다. 당시 설정은 시드 42의 기존 100문항을 세 정밀도에서 각각 한 번 평가한다. Thinking ON, temperature 1.0, top_p 0.95, 최대 8,192토큰으로 문항별 시드를 맞춘다. `</think>` 뒤 최종 답만 채점하며 로드와 워밍업을 제외한 소요 시간과 정확도를 MLflow에서 비교한 후 확대 여부를 결정한다.

이전 계획은 시드 42의 기존 100문항 뒤에 질문이 겹치지 않는 900개를 추가해 `outputs/looped-transformer/baseline/mmlu-pro-test-1000-seed42-v1.json`에 고정한다. Thinking OFF, greedy, 최대 16토큰으로 모델별 3회 평가한다. MLflow의 `looped-transformer-granite`에서 comparison_id로 세 실행을 묶는다. 탐색용 표본이므로 최종 검증에서는 별도 문항을 사용한다.

## 이전 실험

- 02번의 이전 설정은 GSM8K와 MMLU-Pro 각각 100문항, 최대 512·16토큰, 시드 42, Thinking OFF, greedy, 3회였다. BF16 첫 회차에서 GSM8K 94%·680.9초, MMLU-Pro 28%·22.6초를 기록한 뒤 실행이 중단됐다. 실행 시간 때문에 GSM8K를 보류했다. 이전 출력은 해당 실행 폴더의 `02_before_mmlu_1000.ipynb`에 보관했다.

[00번 모델 구조 분석](../../notebooks/looped-transformer/00_model_architecture.ipynb)을 완료했다. [01번 양자화](../../notebooks/looped-transformer/01_quantization.ipynb)는 사용자가 셀별로 실행한다. 3·4번에서 각각 Granite 4.2 3B BF16 원본을 MLX affine RTN(그룹 64)으로 변환해 `GENERATED_MODEL_DIR/quantized/`에 저장한다. 5~7번은 실제 파일 크기와 블록별 7개 투영 행렬의 상대 L2 복원 오차를 비교한다.

## 검증 결과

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

- 첫 실험에서 어떤 레이어와 지표를 관찰할 것인가?
- 세 정밀도의 정확도와 재현성을 비교한 후 어떤 정밀도를 레이어 반복 실험에 사용할 것인가?
