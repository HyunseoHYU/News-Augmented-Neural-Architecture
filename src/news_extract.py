"""뉴스 원본 RAR 압축을 data/interim 아래에 푸는 모듈 (data/raw 는 건드리지 않는다)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.config_loader import resolve_project_path
from src.file_download import compute_sha256
from src.news_download import get_raw_news_dir
from src.pipeline_gates import UserActionRequired

logger = logging.getLogger(__name__)

RAR_SUFFIX = ".rar"
# 압축을 다 풀었음을 표시하는 파일 (안에는 원본 RAR 의 SHA-256 을 적는다)
EXTRACTION_MARKER_NAME = ".extracted_from_sha256"


def get_interim_news_dir(config: dict[str, Any], project_root: Path) -> Path:
    """뉴스 압축 해제본을 두는 폴더(출처/커밋)를 돌려준다."""
    news_config = config["news"]
    interim_dir = resolve_project_path(project_root, config["paths"]["interim_dir"])
    return interim_dir / news_config["source_name"] / news_config["commit_sha"]


def find_rar_extractor(extractor_command: str) -> str:
    """RAR 해제 명령의 실행 파일 경로를 찾는다. 없으면 설치 방법과 함께 오류를 낸다."""
    extractor_path = shutil.which(extractor_command)
    if extractor_path is None:
        raise UserActionRequired(
            f"RAR 해제 명령 '{extractor_command}' 을 찾을 수 없습니다. "
            f"터미널에서 'sudo apt install -y {extractor_command}' 를 실행한 뒤 다시 시도하세요."
        )
    return extractor_path


def is_already_extracted(destination_dir: Path, rar_sha256: str) -> bool:
    """같은 RAR(같은 SHA-256)을 이미 풀어 둔 폴더인지 확인한다."""
    marker_path = destination_dir / EXTRACTION_MARKER_NAME
    return marker_path.exists() and marker_path.read_text(encoding="utf-8").strip() == rar_sha256


def extract_rar_archive(rar_path: Path, destination_dir: Path, extractor_path: str) -> None:
    """RAR 하나를 destination_dir 에 푼다 (이미 풀었으면 건너뛴다).

    'e' 명령은 압축 안의 폴더 구조를 무시하고 파일만 꺼내므로,
    압축 안에 적힌 경로를 따라 다른 폴더에 쓰는 일이 없다.
    """
    rar_sha256 = compute_sha256(rar_path)
    if is_already_extracted(destination_dir, rar_sha256):
        logger.info("이미 풀려 있음, 건너뜀: %s", rar_path.name)
        return

    # 반쯤 풀다 만 흔적이 섞이지 않도록 빈 폴더에서 다시 시작한다
    if destination_dir.exists():
        shutil.rmtree(destination_dir)
    destination_dir.mkdir(parents=True)

    logger.info("압축 해제: %s", rar_path.name)
    # -y: 모든 질문에 예, -idq: 진행 메시지 생략. 대상 폴더 인자는 '/' 로 끝나야 한다.
    subprocess.run(
        [extractor_path, "e", "-y", "-idq", str(rar_path), str(destination_dir) + "/"],
        check=True,
    )
    # 끝까지 풀린 뒤에만 표시 파일을 남긴다
    (destination_dir / EXTRACTION_MARKER_NAME).write_text(rar_sha256 + "\n", encoding="utf-8")


def list_extracted_files(destination_dir: Path) -> list[dict[str, Any]]:
    """압축을 푼 폴더 안의 파일 이름과 크기 목록을 만든다 (표시 파일 제외)."""
    return [
        {"file_name": file_path.name, "size_bytes": file_path.stat().st_size}
        for file_path in sorted(destination_dir.iterdir())
        if file_path.is_file() and file_path.name != EXTRACTION_MARKER_NAME
    ]


def extract_news_archives(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """설정에 적힌 뉴스 파일 중 RAR 을 모두 풀고, 압축별 해제 결과를 돌려준다.

    압축 하나마다 전용 폴더(압축 파일 이름과 같은 이름)를 쓴다.
    """
    news_config = config["news"]
    raw_news_dir = get_raw_news_dir(config, project_root)
    interim_news_dir = get_interim_news_dir(config, project_root)
    extractor_path = find_rar_extractor(news_config["rar_extractor_command"])

    archive_records = []
    for file_spec in news_config["files"]:
        relative_file_path = Path(file_spec["path"])
        if relative_file_path.suffix.lower() != RAR_SUFFIX:
            continue
        rar_path = raw_news_dir / relative_file_path
        destination_dir = interim_news_dir / relative_file_path.with_suffix("")
        extract_rar_archive(rar_path, destination_dir, extractor_path)
        archive_records.append(
            {
                "archive_path": str(relative_file_path),
                "extracted_dir": str(destination_dir.relative_to(project_root)),
                "extracted_files": list_extracted_files(destination_dir),
            }
        )
    return {"archives": archive_records}
