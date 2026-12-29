"""노트북과 스크립트에서 사용하는 저장소 경로."""

from pathlib import Path


def find_repo_root() -> Path:
    """현재 작업 디렉토리에서 상위로 올라가며 프로젝트 루트를 찾는다."""
    current = Path.cwd()
    for directory in (current, *current.parents):
        if (directory / "pyproject.toml").is_file() and (directory / "src/llm_optimization_lab").is_dir():
            return directory
    raise FileNotFoundError(f"저장소 안에서 노트북을 실행하세요. 현재 경로: {current}")
