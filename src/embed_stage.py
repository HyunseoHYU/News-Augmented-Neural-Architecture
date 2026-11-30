"""D. 임베딩 단계의 진입점: 사전 점검 → 제목 점검 → 인코더별 인코딩 → 검증 → 요약.

기존 결과 파일(data/processed 의 parquet 4개)은 읽기만 한다.
인코딩은 오래 걸리므로 인코더마다 실행 기록을 남기고 다음과 같이 움직인다.
  1회째 실행: 인코딩해서 저장한다.
  2회째 실행: 처음부터 다시 인코딩해 1회째 파일과 비교하고 그 결과를 기록한다 (검증 (v)).
  3회째부터: 설정·입력·모델·라이브러리 버전이 그대로면 인코딩을 건너뛴다.
새로 인코딩하려면 임베딩 파일을 지우고 실행한다.
"""

from __future__ import annotations

import json
import logging
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import resolve_project_path
from src.embed_encode import (
    POOLING_MEAN_OVER_NON_PADDING_TOKENS,
    configure_torch,
    encode_article_titles,
    read_embedding_file,
    write_embedding_file,
)
from src.embed_models import (
    LOADER_TRANSFORMERS,
    ensure_model_files,
    get_model_dir,
    load_base_model,
    load_tokenizer,
)
from src.embed_titles import run_title_check
from src.embed_validate import run_embedding_validation
from src.file_download import compute_sha256
from src.pipeline_gates import require_blank_title_policy, require_encoder_decisions

logger = logging.getLogger(__name__)

ENCODE_RECORD_FILE_NAME = "encode_record.json"
RERUN_FILE_NAME = "rerun_check.parquet"
# 보고서에 버전을 적는 패키지 (설치된 배포판 이름)
VERSIONED_PACKAGES = [
    "torch",
    "transformers",
    "sentence-transformers",
    "tokenizers",
    "safetensors",
    "numpy",
    "pyarrow",
]


def get_embedding_output_path(config: dict[str, Any], project_root: Path, encoder_name: str) -> Path:
    """인코더의 임베딩 결과 파일 경로(data/processed/emb_<인코더>.parquet)를 돌려준다."""
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    return processed_dir / config["embedding"]["output_file_template"].format(
        encoder_name=encoder_name
    )


def get_encoder_work_dir(config: dict[str, Any], project_root: Path, encoder_name: str) -> Path:
    """인코더의 실행 기록과 대조 결과를 두는 폴더(data/interim 아래)를 돌려준다."""
    interim_dir = resolve_project_path(project_root, config["paths"]["interim_dir"])
    return interim_dir / config["embedding"]["work_dir_name"] / encoder_name


def summarize_incomplete_blocks(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """0. 사전 점검: 시장 블록 파일에서 1분 캔들이 모자란 블록을 세고 목록을 만든다 (보고만 한다)."""
    market_config = config["market"]
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    market_block_df = pd.read_parquet(
        processed_dir / market_config["output_file"], columns=["block_start_utc", "n_obs"]
    )
    expected_obs_per_block = market_config["block_minutes"] // market_config["kline_interval_minutes"]
    incomplete_df = market_block_df[market_block_df["n_obs"] < expected_obs_per_block]
    return {
        "expected_obs_per_block": int(expected_obs_per_block),
        "n_blocks": int(len(market_block_df)),
        "n_incomplete_blocks": int(len(incomplete_df)),
        "incomplete_blocks": [
            {"block_start_utc": str(block_row.block_start_utc), "n_obs": int(block_row.n_obs)}
            for block_row in incomplete_df.itertuples(index=False)
        ],
    }


def collect_environment(torch_settings: dict[str, Any]) -> dict[str, Any]:
    """실행 환경을 모은다: 파이썬·라이브러리 버전, 실행 장치, torch 스레드 수."""
    return {
        "python_version": platform.python_version(),
        "package_versions": {
            package_name: metadata.version(package_name) for package_name in VERSIONED_PACKAGES
        },
        **torch_settings,
    }


def build_encode_fingerprint(
    config: dict[str, Any],
    encoder_name: str,
    source_file_sha256: str,
    file_manifest: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    """인코딩 결과를 좌우하는 것들을 한데 모은다. 이 값이 같으면 다시 인코딩하지 않아도 된다."""
    embedding_config = config["embedding"]
    encoder_config = embedding_config["encoders"][encoder_name]
    return {
        "encoder_name": encoder_name,
        "model_id": encoder_config["model_id"],
        "revision": encoder_config["revision"],
        "loader": encoder_config["loader"],
        "pooling": encoder_config["pooling"],
        "model_file_sha256": {record["path"]: record["sha256"] for record in file_manifest},
        "source_file_sha256": source_file_sha256,
        "source_id_column": embedding_config["source_id_column"],
        "article_id_column": embedding_config["article_id_column"],
        "text_column": embedding_config["text_column"],
        "vector_column": embedding_config["vector_column"],
        "embedding_dimension": embedding_config["embedding_dimension"],
        "vector_dtype": embedding_config["vector_dtype"],
        "max_length": embedding_config["max_length"],
        "batch_size": embedding_config["batch_size"],
        "environment": environment,
    }


def encode_with_encoder(
    config: dict[str, Any], project_root: Path, encoder_name: str, article_df: pd.DataFrame
) -> tuple[np.ndarray, int]:
    """인코더를 디스크에서 새로 읽어 모든 기사 제목을 인코딩한다 ([기사 수, 차원] 배열, 서로 다른 제목 수)."""
    embedding_config = config["embedding"]
    encoder_config = embedding_config["encoders"][encoder_name]
    if (
        encoder_config["loader"] != LOADER_TRANSFORMERS
        or encoder_config["pooling"] != POOLING_MEAN_OVER_NON_PADDING_TOKENS
    ):
        raise NotImplementedError(
            f"인코더 {encoder_name}: loader={encoder_config['loader']}, pooling={encoder_config['pooling']} "
            "조합은 아직 구현하지 않았습니다 (연구자의 결정 뒤 3단계에서 추가)."
        )
    model_dir = get_model_dir(config, project_root, encoder_name)
    tokenizer = load_tokenizer(model_dir)
    base_model = load_base_model(model_dir, embedding_config["device"])
    return encode_article_titles(
        article_df[embedding_config["text_column"]], tokenizer, base_model, embedding_config
    )


def read_encode_record(record_path: Path) -> dict[str, Any] | None:
    """인코더의 실행 기록을 읽는다. 아직 없으면 None."""
    if not record_path.exists():
        return None
    return json.loads(record_path.read_text(encoding="utf-8"))


def write_encode_record(record_path: Path, encode_record: dict[str, Any]) -> None:
    """인코더의 실행 기록을 JSON 으로 저장한다."""
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps(encode_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def encode_or_reuse(
    config: dict[str, Any],
    project_root: Path,
    encoder_name: str,
    article_df: pd.DataFrame,
    fingerprint: dict[str, Any],
) -> dict[str, Any]:
    """임베딩 파일을 준비하고 실행 기록을 돌려준다 (1회째 인코딩 / 2회째 재실행 대조 / 이후 건너뜀)."""
    embedding_config = config["embedding"]
    output_path = get_embedding_output_path(config, project_root, encoder_name)
    work_dir = get_encoder_work_dir(config, project_root, encoder_name)
    record_path = work_dir / ENCODE_RECORD_FILE_NAME
    article_ids = article_df[embedding_config["source_id_column"]].to_numpy()

    encode_record = read_encode_record(record_path)
    is_output_current = (
        encode_record is not None
        and encode_record["fingerprint"] == fingerprint
        and output_path.exists()
        and compute_sha256(output_path) == encode_record["output_sha256"]
    )

    if not is_output_current:
        # 1회째: 인코딩해서 저장한다
        logger.info("%s: 인코딩 시작 (기사 %d건)", encoder_name, len(article_df))
        vectors, n_unique_titles = encode_with_encoder(config, project_root, encoder_name, article_df)
        write_embedding_file(article_ids, vectors, output_path, embedding_config)
        encode_record = {
            "fingerprint": fingerprint,
            "output_sha256": compute_sha256(output_path),
            "n_articles": int(len(article_df)),
            "n_unique_titles": n_unique_titles,
            "rerun_check": None,
        }
        write_encode_record(record_path, encode_record)
        logger.info("%s: 저장 %s", encoder_name, output_path)
    elif encode_record["rerun_check"] is None:
        # 2회째: 처음부터 다시 인코딩해 1회째 파일과 비교한다 (1회째 파일은 건드리지 않는다)
        logger.info("%s: 재실행 대조를 위해 다시 인코딩", encoder_name)
        rerun_vectors, _ = encode_with_encoder(config, project_root, encoder_name, article_df)
        rerun_path = work_dir / RERUN_FILE_NAME
        write_embedding_file(article_ids, rerun_vectors, rerun_path, embedding_config)
        rerun_sha256 = compute_sha256(rerun_path)
        _, first_vectors, _ = read_embedding_file(output_path, embedding_config)
        encode_record["rerun_check"] = {
            "second_run_sha256": rerun_sha256,
            "is_file_identical": rerun_sha256 == encode_record["output_sha256"],
            "max_abs_difference": float(np.max(np.abs(rerun_vectors - first_vectors))),
        }
        write_encode_record(record_path, encode_record)
        # 비교가 끝난 두 번째 파일은 지운다 (같으면 중복이고, 다르면 차이를 기록해 두었다)
        rerun_path.unlink()
        logger.info(
            "%s: 재실행 대조 — 파일 해시 %s",
            encoder_name,
            "같음" if encode_record["rerun_check"]["is_file_identical"] else "다름",
        )
    else:
        logger.info("%s: 이미 인코딩했고 재실행 대조도 끝남, 건너뜀", encoder_name)
    return encode_record


def describe_encoder(encoder_config: dict[str, Any]) -> dict[str, Any]:
    """보고서에 적을 인코더의 고정 설정(이름, 모델 ID, revision, 추출 방식)을 뽑는다."""
    return {
        "display_name": encoder_config["display_name"],
        "model_id": encoder_config["model_id"],
        "revision": encoder_config["revision"],
        "loader": encoder_config["loader"],
        "pooling": encoder_config["pooling"],
    }


def run_encoder(
    config: dict[str, Any],
    project_root: Path,
    encoder_name: str,
    article_df: pd.DataFrame,
    subset_df: pd.DataFrame,
    source_file_sha256: str,
    environment: dict[str, Any],
) -> dict[str, Any]:
    """인코더 하나: 모델 파일 준비 → 인코딩(또는 재사용) → 검증. 보고서용 요약을 돌려준다."""
    # 1) 모델 파일을 고정 revision 으로 받고 해시로 대조한다
    file_manifest = [
        *ensure_model_files(config, project_root, encoder_name, "tokenizer_files"),
        *ensure_model_files(config, project_root, encoder_name, "model_files"),
    ]
    # 2) 인코딩하거나, 이미 한 결과를 쓴다
    fingerprint = build_encode_fingerprint(
        config, encoder_name, source_file_sha256, file_manifest, environment
    )
    encode_record = encode_or_reuse(config, project_root, encoder_name, article_df, fingerprint)
    # 3) 저장된 파일을 검증한다
    output_path = get_embedding_output_path(config, project_root, encoder_name)
    validation = run_embedding_validation(
        config,
        project_root,
        encoder_name,
        article_df,
        subset_df,
        output_path,
        get_encoder_work_dir(config, project_root, encoder_name),
        encode_record,
    )
    logger.info("%s: 임베딩 검증 %s", encoder_name, validation["status"])
    return {
        **describe_encoder(config["embedding"]["encoders"][encoder_name]),
        "is_run": True,
        "model_dir": str(get_model_dir(config, project_root, encoder_name).relative_to(project_root)),
        "model_files": file_manifest,
        "output_file": str(output_path.relative_to(project_root)),
        "output_sha256": encode_record["output_sha256"],
        "output_size_bytes": int(output_path.stat().st_size),
        "n_articles": encode_record["n_articles"],
        "n_unique_titles": encode_record["n_unique_titles"],
        "validation": validation,
    }


def run_embedding_stage(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """임베딩 단계 전체를 실행하고 보고서용 요약을 돌려준다."""
    embedding_config = config["embedding"]
    news_config = config["news"]
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    # 실행하려는 인코더 가운데 연구자의 결정이 빈 것이 있으면 아무것도 하기 전에 멈춘다
    require_encoder_decisions(config)

    # 0) 사전 점검: 1분 캔들이 모자란 시장 블록
    market_precheck = summarize_incomplete_blocks(config, project_root)

    # 대상 기사 (b) 와 부분집합 (a) 를 읽는다 (읽기만 한다)
    source_path = processed_dir / news_config[embedding_config["source_file_key"]]
    subset_path = processed_dir / news_config[embedding_config["subset_file_key"]]
    article_df = pd.read_parquet(
        source_path, columns=[embedding_config["source_id_column"], embedding_config["text_column"]]
    )
    subset_df = pd.read_parquet(subset_path, columns=[embedding_config["source_id_column"]])

    # 1) 제목 점검. 빈 제목이 있는데 처리 규칙이 없으면 인코딩하지 않고 멈춘다.
    title_check = run_title_check(article_df, config, project_root)
    logger.info(
        "제목 점검: 빈 제목 %d건, 같은 제목을 가진 기사 %d건",
        title_check["blank_titles"]["n_blank_total"],
        title_check["duplicate_titles"]["n_articles_with_shared_title"],
    )
    require_blank_title_policy(config, title_check["blank_titles"]["n_blank_total"])

    # 2) 인코더별 인코딩과 검증
    environment = collect_environment(configure_torch(embedding_config))
    source_file_sha256 = compute_sha256(source_path)
    encoder_summaries = {}
    for encoder_name, encoder_config in embedding_config["encoders"].items():
        if encoder_name in embedding_config["encoders_to_run"]:
            encoder_summaries[encoder_name] = run_encoder(
                config,
                project_root,
                encoder_name,
                article_df,
                subset_df,
                source_file_sha256,
                environment,
            )
        else:
            # 아직 실행하지 않는 인코더는 설정만 적어 둔다
            encoder_summaries[encoder_name] = {**describe_encoder(encoder_config), "is_run": False}

    return {
        "market_precheck": market_precheck,
        "source_file": str(source_path.relative_to(project_root)),
        "subset_file": str(subset_path.relative_to(project_root)),
        "source_file_sha256": source_file_sha256,
        "n_articles": int(len(article_df)),
        "n_subset_articles": int(len(subset_df)),
        "settings": {
            "text_column": embedding_config["text_column"],
            "max_length": embedding_config["max_length"],
            "batch_size": embedding_config["batch_size"],
            "embedding_dimension": embedding_config["embedding_dimension"],
            "vector_dtype": embedding_config["vector_dtype"],
            "article_id_column": embedding_config["article_id_column"],
            "source_id_column": embedding_config["source_id_column"],
            "vector_column": embedding_config["vector_column"],
        },
        "environment": environment,
        "title_check": title_check,
        "encoders": encoder_summaries,
    }
