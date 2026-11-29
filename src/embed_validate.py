"""D. 임베딩 검증: 저장된 임베딩 파일을 (i)~(vii) 항목으로 확인하는 모듈.

항목마다 "검증 완료" 또는 "추가 검증 필요"로 판정하고, 근거가 되는 수치를 함께 남긴다.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from src.config_loader import resolve_project_path
from src.embed_encode import read_embedding_file
from src.embed_models import get_model_dir
from src.file_download import compute_sha256
from src.validation import STATUS_NEEDS_REVIEW, STATUS_VERIFIED

INDEPENDENT_CHECK_FILE_NAME = "independent_check.json"


def to_status(is_passed: bool) -> str:
    """통과 여부를 판정 문구로 바꾼다."""
    return STATUS_VERIFIED if is_passed else STATUS_NEEDS_REVIEW


def check_rows_and_ids(
    article_ids: np.ndarray, source_ids: np.ndarray, expected_n_articles: int
) -> dict[str, Any]:
    """(i) 행 수가 대상 기사 수와 같은지, 식별자가 겹치지 않는지, 기사 파일과 같은 순서인지 본다."""
    n_rows = int(len(article_ids))
    n_duplicated_ids = int(pd.Series(article_ids).duplicated().sum())
    is_same_ids_in_same_order = bool(
        len(article_ids) == len(source_ids) and (article_ids == source_ids).all()
    )
    is_passed = (
        n_rows == expected_n_articles and n_duplicated_ids == 0 and is_same_ids_in_same_order
    )
    return {
        "key": "(i)",
        "name": "행 수가 대상 기사 수와 같고 article_id 가 겹치지 않는다",
        "status": to_status(is_passed),
        "detail": f"행 {n_rows:,}개 (기대 {expected_n_articles:,}개), 겹치는 article_id {n_duplicated_ids}개, "
        + ("기사 파일과 id·순서가 같다" if is_same_ids_in_same_order else "기사 파일과 id 또는 순서가 다르다"),
    }


def check_values_and_dimension(
    vectors: np.ndarray, schema: pa.Schema, embedding_config: dict[str, Any]
) -> dict[str, Any]:
    """(ii) NaN·Inf 가 없는지, 모든 벡터가 설정한 차원인지 본다."""
    expected_dimension = embedding_config["embedding_dimension"]
    vector_type = schema.field(embedding_config["vector_column"]).type
    # 고정 길이 배열 열이면 모든 행의 길이가 열의 자료형에 적힌 값과 같다
    is_fixed_size = pa.types.is_fixed_size_list(vector_type)
    stored_dimension = int(vector_type.list_size) if is_fixed_size else None
    n_nan = int(np.isnan(vectors).sum())
    n_inf = int(np.isinf(vectors).sum())
    is_passed = (
        is_fixed_size
        and stored_dimension == expected_dimension
        and vectors.shape[1] == expected_dimension
        and n_nan == 0
        and n_inf == 0
    )
    return {
        "key": "(ii)",
        "name": f"NaN·Inf 가 없고 벡터 차원이 모두 {expected_dimension} 이다",
        "status": to_status(is_passed),
        "detail": f"NaN {n_nan}개, Inf {n_inf}개, 열 자료형 `{vector_type}`, "
        f"읽은 배열 크기 {vectors.shape[0]:,} × {vectors.shape[1]}",
    }


def run_independent_sample_check(
    config: dict[str, Any], project_root: Path, encoder_name: str, embedding_path: Path, work_dir: Path
) -> dict[str, Any]:
    """(iii) 파이프라인 코드를 쓰지 않는 별도 스크립트로 표본 기사를 다시 인코딩해 대조한다.

    스크립트는 따로 띄운 파이썬에서 실행하고, 결과는 스크립트가 쓴 JSON 에서 읽는다.
    """
    embedding_config = config["embedding"]
    verification_config = embedding_config["verification"]
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    result_path = work_dir / INDEPENDENT_CHECK_FILE_NAME
    command = [
        sys.executable,
        "-I",
        str(resolve_project_path(project_root, verification_config["independent_script"])),
        "--articles", str(processed_dir / config["news"][embedding_config["source_file_key"]]),
        "--embeddings", str(embedding_path),
        "--model-dir", str(get_model_dir(config, project_root, encoder_name)),
        "--source-id-column", embedding_config["source_id_column"],
        "--article-id-column", embedding_config["article_id_column"],
        "--text-column", embedding_config["text_column"],
        "--vector-column", embedding_config["vector_column"],
        "--max-length", str(embedding_config["max_length"]),
        "--n-sample", str(verification_config["n_sample_articles"]),
        "--salt", verification_config["sample_selection_salt"],
        "--pooling", embedding_config["encoders"][encoder_name]["pooling"],
        "--output", str(result_path),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    independent_result = json.loads(result_path.read_text(encoding="utf-8"))

    tolerance = verification_config["max_abs_difference_tolerance"]
    max_abs_difference = independent_result["max_abs_difference"]
    is_passed = (
        independent_result["n_sample"] == verification_config["n_sample_articles"]
        and max_abs_difference <= tolerance
    )
    return {
        "key": "(iii)",
        "name": f"별도 스크립트로 다시 인코딩한 {verification_config['n_sample_articles']}건과의 "
        f"최대 절대 차이가 {tolerance:.0e} 이하다",
        "status": to_status(is_passed),
        "detail": f"대조 {independent_result['n_sample']}건, 최대 절대 차이 {max_abs_difference:.2e} "
        f"(이 중 max_length 까지 꽉 찬 제목 {independent_result['n_sample_at_max_length']}건)",
        "max_abs_difference": max_abs_difference,
        "sample_article_ids": [row["article_id"] for row in independent_result["articles"]],
    }


def check_same_title_same_vector(titles: pd.Series, vectors: np.ndarray) -> dict[str, Any]:
    """(iv) 글자가 완전히 같은 제목을 가진 기사들이 같은 벡터를 갖는지 본다."""
    # 제목마다 번호를 매기고, 각 기사의 벡터를 같은 제목의 첫 기사 벡터와 비교한다
    title_codes, unique_titles = pd.factorize(titles)
    first_row_by_title = pd.Series(np.arange(len(titles))).groupby(title_codes).first().to_numpy()
    is_same_as_first = (vectors == vectors[first_row_by_title[title_codes]]).all(axis=1)
    n_articles_with_shared_title = int(len(titles) - len(unique_titles))
    n_different = int((~is_same_as_first).sum())
    detail = f"같은 제목의 첫 기사와 벡터가 다른 기사 {n_different}건"
    if n_articles_with_shared_title == 0:
        detail += " (같은 제목을 가진 기사가 없어 실제로 비교된 쌍은 없다)"
    return {
        "key": "(iv)",
        "name": "같은 제목을 가진 기사는 같은 벡터를 갖는다",
        "status": to_status(n_different == 0),
        "detail": detail,
        "n_compared_pairs": n_articles_with_shared_title,
    }


def check_rerun(encode_record: dict[str, Any]) -> dict[str, Any]:
    """(v) 처음부터 다시 인코딩한 두 번째 실행의 파일 해시가 첫 실행과 같은지 본다 (기록에서 읽는다)."""
    rerun_check = encode_record["rerun_check"]
    if rerun_check is None:
        return {
            "key": "(v)",
            "name": "두 번 연속 실행했을 때 파일 해시가 같다",
            "status": STATUS_NEEDS_REVIEW,
            "detail": "아직 두 번째 실행을 하지 않았다 (한 번 더 실행하면 다시 인코딩해 비교한다)",
        }
    detail = (
        f"첫 실행 `{encode_record['output_sha256']}`, 두 번째 실행 `{rerun_check['second_run_sha256']}`, "
        f"벡터의 최대 절대 차이 {rerun_check['max_abs_difference']:.2e}"
    )
    return {
        "key": "(v)",
        "name": "두 번 연속 실행했을 때 파일 해시가 같다",
        "status": to_status(rerun_check["is_file_identical"]),
        "detail": detail,
    }


def check_subset_join(
    subset_ids: np.ndarray, article_ids: np.ndarray, expected_n_subset: int
) -> dict[str, Any]:
    """(vi) 부분집합 (a) 의 기사가 식별자로 모두 임베딩에 연결되는지 본다."""
    n_subset = int(len(subset_ids))
    n_matched = int(np.isin(subset_ids, article_ids).sum())
    is_passed = n_subset == expected_n_subset and n_matched == n_subset
    return {
        "key": "(vi)",
        "name": f"(a) 를 article_id 로 연결하면 {expected_n_subset:,}건이 모두 매칭된다",
        "status": to_status(is_passed),
        "detail": f"(a) {n_subset:,}건 중 {n_matched:,}건 매칭, 매칭되지 않은 기사 {n_subset - n_matched}건",
    }


def check_protected_files(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """(vii) 기존 결과 파일의 해시가 임베딩 단계를 넣기 전과 같은지 본다."""
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    expected_sha256_by_file = config["embedding"]["verification"]["protected_file_sha256"]
    changed_files = [
        file_name
        for file_name, expected_sha256 in expected_sha256_by_file.items()
        if compute_sha256(processed_dir / file_name) != expected_sha256
    ]
    return {
        "key": "(vii)",
        "name": f"기존 parquet {len(expected_sha256_by_file)}개의 해시가 변하지 않았다",
        "status": to_status(not changed_files),
        "detail": f"{len(expected_sha256_by_file)}개 모두 이전 해시와 같다"
        if not changed_files
        else "해시가 달라진 파일: " + ", ".join(changed_files),
    }


def run_embedding_validation(
    config: dict[str, Any],
    project_root: Path,
    encoder_name: str,
    article_df: pd.DataFrame,
    subset_df: pd.DataFrame,
    embedding_path: Path,
    work_dir: Path,
    encode_record: dict[str, Any],
) -> dict[str, Any]:
    """인코더 하나의 임베딩 파일을 (i)~(vii) 로 확인하고 항목별 결과를 돌려준다."""
    embedding_config = config["embedding"]
    verification_config = embedding_config["verification"]
    source_id_column = embedding_config["source_id_column"]
    article_ids, vectors, schema = read_embedding_file(embedding_path, embedding_config)

    checks = [
        check_rows_and_ids(
            article_ids,
            article_df[source_id_column].to_numpy(),
            verification_config["expected_source_articles"],
        ),
        check_values_and_dimension(vectors, schema, embedding_config),
        run_independent_sample_check(config, project_root, encoder_name, embedding_path, work_dir),
        check_same_title_same_vector(article_df[embedding_config["text_column"]], vectors),
        check_rerun(encode_record),
        check_subset_join(
            subset_df[source_id_column].to_numpy(),
            article_ids,
            verification_config["expected_subset_articles"],
        ),
        check_protected_files(config, project_root),
    ]
    return {
        "checks": checks,
        "status": to_status(all(check["status"] == STATUS_VERIFIED for check in checks)),
        # 값의 크기를 가늠할 수 있게 벡터의 요약값을 함께 남긴다
        "vector_summary": {
            "mean_l2_norm": float(np.linalg.norm(vectors.astype("float64"), axis=1).mean()),
            "min_value": float(vectors.min()),
            "max_value": float(vectors.max()),
            "mean_abs_value": float(np.abs(vectors.astype("float64")).mean()),
        },
    }
