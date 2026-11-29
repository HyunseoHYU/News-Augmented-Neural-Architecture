"""뉴스 데이터셋(GitHub 저장소)의 파일을 고정 커밋 기준으로 내려받고 검증하는 모듈."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.config_loader import resolve_project_path
from src.file_download import compute_git_blob_sha1, compute_sha256, download_to_path

logger = logging.getLogger(__name__)


def get_raw_news_dir(config: dict[str, Any], project_root: Path) -> Path:
    """뉴스 원본을 두는 폴더(출처/커밋)를 돌려준다. 커밋이 바뀌면 폴더도 달라진다."""
    news_config = config["news"]
    raw_dir = resolve_project_path(project_root, config["paths"]["raw_dir"])
    return raw_dir / news_config["source_name"] / news_config["commit_sha"]


def build_news_file_url(news_config: dict[str, Any], file_path: str) -> str:
    """저장소 안의 파일 경로를 고정 커밋 기준의 원본(raw) 주소로 바꾼다."""
    return news_config["raw_url_template"].format(
        repository=news_config["repository"],
        commit_sha=news_config["commit_sha"],
        file_path=file_path,
    )


def ensure_news_file(
    file_spec: dict[str, str], news_config: dict[str, Any], raw_news_dir: Path
) -> dict[str, Any]:
    """뉴스 원본 파일 하나를 준비하고(없을 때만 다운로드) git blob SHA-1 로 검증한다.

    검증에 실패하면 원본을 고치지 않고 오류를 낸다 (data/raw 는 수정 금지).
    """
    relative_file_path = file_spec["path"]
    local_path = raw_news_dir / relative_file_path

    # 이미 받은 파일은 다시 받지 않는다
    if local_path.exists():
        logger.info("이미 있음, 건너뜀: %s", relative_file_path)
    else:
        file_url = build_news_file_url(news_config, relative_file_path)
        logger.info("다운로드: %s", file_url)
        download_to_path(
            url=file_url,
            destination_path=local_path,
            timeout_seconds=news_config["request_timeout_seconds"],
            max_retries=news_config["download_max_retries"],
        )

    # 고정 커밋의 트리에 기록된 git blob SHA-1 과 비교한다
    actual_git_blob_sha1 = compute_git_blob_sha1(local_path)
    if actual_git_blob_sha1 != file_spec["git_blob_sha1"]:
        raise RuntimeError(
            f"git blob SHA-1 불일치: {local_path}\n"
            f"  기대값 {file_spec['git_blob_sha1']}\n  실제값 {actual_git_blob_sha1}\n"
            "파일을 직접 확인한 뒤 지우고 다시 실행하세요 (원본은 자동으로 고치지 않습니다)."
        )

    return {
        "path": relative_file_path,
        "size_bytes": local_path.stat().st_size,
        "git_blob_sha1": actual_git_blob_sha1,
        "sha256": compute_sha256(local_path),
        "integrity_status": "verified",
    }


def download_news_files(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """설정에 적힌 뉴스 원본 파일을 모두 준비하고 검증 결과를 돌려준다."""
    news_config = config["news"]
    raw_news_dir = get_raw_news_dir(config, project_root)
    raw_news_dir.mkdir(parents=True, exist_ok=True)

    file_manifest = [
        ensure_news_file(file_spec, news_config, raw_news_dir)
        for file_spec in news_config["files"]
    ]
    return {
        "repository": news_config["repository"],
        "commit_sha": news_config["commit_sha"],
        "raw_news_dir": str(raw_news_dir.relative_to(project_root)),
        "file_manifest": file_manifest,
    }
