"""D. 임베딩: 인코더의 모델 파일을 고정 revision 기준으로 내려받고 검증한 뒤 읽어 들이는 모듈.

모델 파일은 data/interim 아래의 인코더별 폴더에 두고, 읽을 때는 그 폴더만 본다 (실행 중 인터넷 조회 없음).
가중치는 safetensors 형식만 쓴다 (pickle 형식인 pytorch_model.bin 은 받지 않는다).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from transformers import AutoModel, AutoTokenizer

from src.config_loader import resolve_project_path
from src.file_download import compute_git_blob_sha1, compute_sha256, download_to_path

logger = logging.getLogger(__name__)

LOADER_TRANSFORMERS = "transformers"


def get_model_dir(config: dict[str, Any], project_root: Path, encoder_name: str) -> Path:
    """인코더의 모델 파일을 두는 폴더(인코더/revision)를 돌려준다. revision 이 바뀌면 폴더도 달라진다."""
    embedding_config = config["embedding"]
    interim_dir = resolve_project_path(project_root, config["paths"]["interim_dir"])
    revision = embedding_config["encoders"][encoder_name]["revision"]
    return interim_dir / embedding_config["model_dir_name"] / encoder_name / revision


def build_model_file_url(
    embedding_config: dict[str, Any], encoder_config: dict[str, Any], file_path: str
) -> str:
    """모델 저장소 안의 파일 경로를 고정 revision 기준의 다운로드 주소로 바꾼다."""
    return embedding_config["file_url_template"].format(
        model_id=encoder_config["model_id"],
        revision=encoder_config["revision"],
        file_path=file_path,
    )


def verify_model_file(local_path: Path, file_spec: dict[str, str]) -> dict[str, str]:
    """받은 파일의 해시를 설정에 적힌 기대값과 비교하고, 계산한 해시를 돌려준다.

    일반 파일은 git blob SHA-1, 큰 파일(LFS)은 SHA-256 으로 대조한다. 다르면 오류를 낸다.
    """
    sha256 = compute_sha256(local_path)
    if "sha256" in file_spec:
        expected_hash, actual_hash, hash_kind = file_spec["sha256"], sha256, "SHA-256"
    else:
        expected_hash = file_spec["git_blob_sha1"]
        actual_hash = compute_git_blob_sha1(local_path)
        hash_kind = "git blob SHA-1"
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"{hash_kind} 불일치: {local_path}\n  기대값 {expected_hash}\n  실제값 {actual_hash}\n"
            "파일을 직접 확인한 뒤 지우고 다시 실행하세요."
        )
    return {"sha256": sha256, "verified_by": hash_kind}


def ensure_model_files(
    config: dict[str, Any], project_root: Path, encoder_name: str, file_group: str
) -> list[dict[str, Any]]:
    """인코더의 파일 묶음(tokenizer_files 또는 model_files)을 준비하고 파일별 검증 결과를 돌려준다.

    이미 받은 파일은 다시 받지 않는다. 받은 파일은 매번 해시로 대조한다.
    """
    embedding_config = config["embedding"]
    encoder_config = embedding_config["encoders"][encoder_name]
    model_dir = get_model_dir(config, project_root, encoder_name)

    file_manifest = []
    for file_spec in encoder_config[file_group]:
        local_path = model_dir / file_spec["path"]
        if local_path.exists():
            logger.info("이미 있음, 건너뜀: %s/%s", encoder_name, file_spec["path"])
        else:
            file_url = build_model_file_url(embedding_config, encoder_config, file_spec["path"])
            logger.info("다운로드: %s", file_url)
            download_to_path(
                url=file_url,
                destination_path=local_path,
                timeout_seconds=embedding_config["request_timeout_seconds"],
                max_retries=embedding_config["download_max_retries"],
            )
        file_manifest.append(
            {
                "path": file_spec["path"],
                "size_bytes": local_path.stat().st_size,
                **verify_model_file(local_path, file_spec),
            }
        )
    return file_manifest


def load_tokenizer(model_dir: Path) -> Any:
    """모델 폴더에서 토크나이저를 읽는다 (인터넷 조회 없이 그 폴더의 파일만 쓴다)."""
    return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)


def load_base_model(model_dir: Path, device: str) -> Any:
    """분류 헤드를 뺀 base 모델을 읽어 eval 모드로 돌려준다.

    AutoModel 은 base 모델(임베딩 + 인코더 층)만 만들고 분류 헤드의 가중치는 쓰지 않는다.
    add_pooling_layer=False: 쓰지 않는 pooler 층을 만들지 않는다 (만들면 가중치가 임의로 초기화된다).
    """
    base_model = AutoModel.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True, add_pooling_layer=False
    )
    # eval 모드: 드롭아웃을 끈다
    return base_model.to(device).eval()
