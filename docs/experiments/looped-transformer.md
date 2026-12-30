# Looped Transformer 연구 기록 (looped-transformer.md)

[연구별 기록](../../MEMORY.md#연구별-기록) · [연구 모듈](../../src/llm_optimization_lab/looped_transformer/)

## 재개 지점

[00번 모델 구조 분석](../../notebooks/looped-transformer/00_model_architecture.ipynb)을 완료했다. [01번 양자화](../../notebooks/looped-transformer/01_quantization.ipynb)는 사용자가 셀별로 실행한다. 3·4번에서 각각 Granite 4.2 3B BF16 원본을 MLX affine RTN(그룹 64)으로 변환해 `GENERATED_MODEL_DIR/quantized/`에 저장한다. 5~7번은 실제 파일 크기와 블록별 7개 투영 행렬의 상대 L2 복원 오차를 비교한다.

## 검증 결과

- 01번 저장 결과와 SSD에서 8bit·4bit 가중치 용량 3.622·1.918 GiB, 평균 상대 L2 오차 0.7383·9.3266%를 확인했다. 저장 출력은 BF16 반올림을 반영한 복원값과 일치했다.

- 00번 저장 출력에서 Metal 로드 후 MLX 활성 메모리 증가량 6.82 GiB, 40개 블록과 파라미터 수 일치, 해제 후 0.00 GiB를 확인했다.
- 01번은 `MPLBACKEND=Agg .venv/bin/python -B`로 nbformat 검증과 7개 코드 셀 컴파일, 실제 경로 확인을 통과했다. 임시 파일과 모의 배열로 용량 절감률과 상대 L2 계산을 확인하고 그래프를 생성했다. 실제 GPU 변환·복원은 사용자 실행 전이다.

- `MPLBACKEND=Agg .venv/bin/python -B`로 nbformat 검증과 코드 셀 8개 컴파일을 통과했다. 1~5번을 SSD 원본으로 실행해 40개 블록, 363개 텐서, 3,659,737,600개 파라미터를 확인했다. 그래프는 비대화형으로 생성했고 Jupyter 표시와 GPU 로드는 미확인이다.

## 논의한 방향

기존 모델의 레이어별 출력 변화를 관찰하고, 일부 레이어를 반복하거나 생략했을 때 정확도와 추론 비용이 어떻게 달라지는지 비교하는 방안을 논의했다.

## 미결 질문

- 첫 실험에서 어떤 레이어와 지표를 관찰할 것인가?
- 기존 4비트 모델을 기준선으로 사용할 경우 어떤 평가 문항과 실행 조건을 고정할 것인가?
