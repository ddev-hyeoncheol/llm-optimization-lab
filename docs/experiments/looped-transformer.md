# Looped Transformer 연구 기록 (looped-transformer.md)

[연구별 기록](../../MEMORY.md#연구별-기록) · [연구 모듈](../../src/llm_optimization_lab/looped_transformer/)

## 재개 지점

연구 모듈과 노트북 위치를 분리했다. 아직 실험을 실행하지 않았다. 첫 노트북은 `notebooks/looped-transformer/`에 둔다.

## 논의한 방향

기존 모델의 레이어별 출력 변화를 관찰하고, 일부 레이어를 반복하거나 생략했을 때 정확도와 추론 비용이 어떻게 달라지는지 비교하는 방안을 논의했다.

## 미결 질문

- 첫 실험에서 어떤 레이어와 지표를 관찰할 것인가?
- 기존 4비트 모델을 기준선으로 사용할 경우 어떤 평가 문항과 실행 조건을 고정할 것인가?
