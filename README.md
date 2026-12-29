# 에이전트 개발 하네스 템플릿 (README.md)

## JupyterLab과 MLflow 시작

`.env`에 모델 경로를 설정한 뒤 저장소 루트에서 실행한다.

```bash
./scripts/start-lab.sh
```

스크립트가 `uv.lock`에 맞춘 환경에서 MLflow를 먼저 시작하고, `MLFLOW_TRACKING_URI`를 Jupyter 커널에 전달한다. [MLflow 대시보드](http://127.0.0.1:5001)에서 실험을 확인할 수 있으며, 기록은 `outputs/mlflow/`에 저장된다. JupyterLab 서버를 종료하면 스크립트가 시작한 MLflow도 함께 종료된다.

`./scripts/start-lab.sh --no-browser`처럼 스크립트 뒤에 JupyterLab 옵션을 전달할 수 있다.

## 목적

이 템플릿은 에이전트와 여러 턴에 걸쳐 요구사항을 조율하고, 구현과 검증을 통해 동작을 확정하는 프로젝트에 사용한다. 진행 중인 합의와 미결 질문을 작업 기록에 남겨 다음 세션에서 이어가고, 사용자가 정한 시점에 확정 사항을 스펙으로 정리한다.

## 사용 흐름

1. 에이전트는 처음 지정한 기술 스택과 기능 요구사항을 [작업 기록](MEMORY.md)에 먼저 남긴다. 논의가 이어지면 [작업 승인 기준](.agents/core.md#작업-승인)에 따라 현재 합의와 미결 질문을 갱신한다.
2. 합의한 범위를 구현하고, 실행한 검사와 결과를 작업 기록에 남긴다.
3. 사용자가 스펙 반영을 명시적으로 요청할 때만 지정한 범위의 요구사항과 기술적 제약을 [스펙](docs/spec/)에 반영한다.

## 시작할 문서

- [AGENTS.md](AGENTS.md)는 에이전트의 진입점이다.
- [하네스 인덱스](.agents/index.md)에서 작업 흐름, 코드 스타일, 리뷰, 커밋에 필요한 지침을 찾는다.
- [CONTRIBUTING.md](CONTRIBUTING.md)에는 사람과 에이전트가 함께 사용하는 커밋 메시지 규약이 있다.

새 프로젝트를 만들면 루트 README를 제품 소개와 실행 안내로 교체할 수 있다. 하네스 소개를 파생 프로젝트에 남길 경우 `docs/harness.md`로 옮기고 제품 README에서 연결한다. 이동한 문서의 제목에는 새 파일명을 쓰고, 상대 링크는 새 위치에 맞게 갱신한다. 예를 들어 `AGENTS.md` 링크의 대상은 `../AGENTS.md`로 바뀐다.

## 참고 사례

- 진행 중인 변경 기록과 확정된 동작을 기능별 스펙으로 관리하는 방식을 참고했다. [OpenSpec 문서 구조](https://github.com/Fission-AI/OpenSpec/blob/main/docs/concepts.md)
- 짧은 `AGENTS.md`로 작업에 필요한 문서를 찾고, 진행 기록으로 세션을 이어가는 방식을 참고했다. [OpenAI Harness Engineering](https://openai.com/index/harness-engineering/) · [Anthropic의 장기 실행 하네스](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)
