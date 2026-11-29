"""파일 다운로드와 해시 계산처럼 시장·뉴스 단계가 함께 쓰는 입출력 도우미 모듈."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

# 파일을 나눠 읽고 쓰는 조각 크기 (메모리 사용량만 좌우하며 결과에는 영향이 없다)
IO_CHUNK_BYTES = 1024 * 1024
HTTP_STATUS_NOT_FOUND = 404


def compute_sha256(file_path: Path) -> str:
    """파일의 SHA-256 해시를 16진수 문자열로 돌려준다."""
    sha256_hasher = hashlib.sha256()
    with open(file_path, "rb") as binary_file:
        # 큰 파일도 메모리에 한꺼번에 올리지 않도록 조각 단위로 읽는다
        for chunk in iter(lambda: binary_file.read(IO_CHUNK_BYTES), b""):
            sha256_hasher.update(chunk)
    return sha256_hasher.hexdigest()


def compute_git_blob_sha1(file_path: Path) -> str:
    """파일의 git blob SHA-1 을 계산한다 (git 이 파일 내용에 붙이는 식별자와 같은 값).

    git 은 "blob <바이트 수>\\0" 머리말 뒤에 내용을 붙여 SHA-1 을 계산한다.
    GitHub 트리에 기록된 값과 비교하면 고정 커밋의 파일과 같은지 확인할 수 있다.
    """
    file_size_bytes = file_path.stat().st_size
    sha1_hasher = hashlib.sha1()
    sha1_hasher.update(f"blob {file_size_bytes}\0".encode("ascii"))
    with open(file_path, "rb") as binary_file:
        for chunk in iter(lambda: binary_file.read(IO_CHUNK_BYTES), b""):
            sha1_hasher.update(chunk)
    return sha1_hasher.hexdigest()


def download_to_path(
    url: str,
    destination_path: Path,
    timeout_seconds: int,
    max_retries: int,
    allow_missing: bool = False,
) -> bool:
    """URL 의 내용을 destination_path 에 저장한다.

    내려받는 동안은 임시 파일(.part)에 쓰고, 끝난 뒤에 이름을 바꿔서
    중간에 끊긴 파일이 완성본처럼 남지 않게 한다.

    Returns:
        저장했으면 True. allow_missing=True 이고 서버에 파일이 없으면(404) False.
    """
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination_path.with_name(destination_path.name + ".part")
    last_error: Exception | None = None

    for attempt_number in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout_seconds) as response:
                # 파일이 원래 없는 경우는 재시도해도 소용없으므로 바로 결론을 낸다
                if response.status_code == HTTP_STATUS_NOT_FOUND:
                    if allow_missing:
                        return False
                    raise FileNotFoundError(f"서버에 파일이 없습니다 (404): {url}")
                response.raise_for_status()
                with open(partial_path, "wb") as partial_file:
                    for chunk in response.iter_content(chunk_size=IO_CHUNK_BYTES):
                        partial_file.write(chunk)
            # 다 받은 뒤에만 최종 이름으로 바꾼다
            os.replace(partial_path, destination_path)
            return True
        except FileNotFoundError:
            raise
        except (requests.RequestException, OSError) as error:
            last_error = error
            logger.warning(
                "다운로드 실패 (%d/%d회): %s — %s", attempt_number, max_retries, url, error
            )
            if partial_path.exists():
                partial_path.unlink()

    raise RuntimeError(f"다운로드를 {max_retries}회 시도했지만 실패했습니다: {url}") from last_error
