"""B-2. 뉴스 처리 단계의 진입점: 정리 → 블록 배정 → 누출 확인 → 저장 → 요약."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config_loader import get_period_bounds, resolve_project_path
from src.file_download import compute_sha256
from src.news_blocks import assign_articles_to_blocks, build_news_block_counts, verify_no_future_leak
from src.news_clean import build_clean_news_articles

logger = logging.getLogger(__name__)

PERCENT = 100.0
# 결과 파일에서 맨 앞에 두는 열 (나머지 열은 만든 순서대로 뒤에 붙인다)
LEADING_COLUMNS = ["news_id", "published_at_utc"]
BLOCK_COLUMNS = ["block_start_utc", "block_end_utc", "is_test_period"]


def order_article_columns(article_df: pd.DataFrame, local_time_column: str) -> pd.DataFrame:
    """결과 파일의 열 순서를 정한다: 식별자·시각 → 블록 → 내용."""
    front_columns = [*LEADING_COLUMNS, local_time_column, *BLOCK_COLUMNS]
    other_columns = [name for name in article_df.columns if name not in front_columns]
    return article_df[[*front_columns, *other_columns]]


def summarize_article_file(
    article_df: pd.DataFrame, output_path: Path, project_root: Path, coin_list_column: str
) -> dict[str, Any]:
    """저장한 기사 파일 하나의 건수, 기간, 결측률, 해시를 정리한다."""
    n_articles = len(article_df)
    n_missing_description = int(article_df["description"].isna().sum())
    return {
        "file": str(output_path.relative_to(project_root)),
        "sha256": compute_sha256(output_path),
        "n_articles": int(n_articles),
        "n_articles_test_period": int(article_df["is_test_period"].sum()),
        "first_published_at_utc": str(article_df["published_at_utc"].min()),
        "last_published_at_utc": str(article_df["published_at_utc"].max()),
        "n_missing_description": n_missing_description,
        "missing_rate_description_percent": round(n_missing_description / n_articles * PERCENT, 2),
        "n_articles_without_coin": int((article_df["n_coins"] == 0).sum()),
        # 코인 표에 코드가 빈 문자열인 행이 있어, 그 코인이 붙은 기사는 목록에 빈 코드가 들어간다
        "n_articles_with_empty_coin_code": int(
            article_df[coin_list_column].map(lambda coin_codes: "" in list(coin_codes)).sum()
        ),
        "columns": {name: str(dtype) for name, dtype in article_df.dtypes.items()},
    }


def run_news_process(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """뉴스 처리 전체를 실행해 결과 파일 3개를 저장하고 요약을 돌려준다."""
    news_config = config["news"]
    block_minutes = config["market"]["block_minutes"]
    period_bounds = get_period_bounds(config)

    # 1) 변환 → 기간 필터 → 중복 제거 (전체 기사 = 버전 b)
    clean_article_df, clean_summary = build_clean_news_articles(config, project_root)

    # 2) 블록 배정과 누출 확인
    all_article_df = assign_articles_to_blocks(
        clean_article_df, block_minutes, period_bounds.test_start_utc
    )
    leak_check = verify_no_future_leak(all_article_df)
    all_article_df = order_article_columns(
        all_article_df, news_config["local_time_column"]["column_name"]
    )

    # 3) 버전 (a): BTC 태그가 붙은 기사만
    btc_article_df = all_article_df[all_article_df["is_btc_tagged"]].reset_index(drop=True)

    # 4) 블록별 기사 수 (기사가 없는 블록도 0 으로 남긴다)
    block_count_df = build_news_block_counts(
        all_article_df, btc_article_df, period_bounds, block_minutes
    )

    # 5) 저장
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    all_path = processed_dir / news_config["output_file_all"]
    btc_path = processed_dir / news_config["output_file_btc"]
    block_count_path = processed_dir / news_config["output_file_block_counts"]
    all_article_df.to_parquet(all_path, index=False)
    btc_article_df.to_parquet(btc_path, index=False)
    block_count_df.to_parquet(block_count_path, index=False)
    logger.info("저장: %s (%d행)", all_path, len(all_article_df))
    logger.info("저장: %s (%d행)", btc_path, len(btc_article_df))
    logger.info("저장: %s (%d행)", block_count_path, len(block_count_df))

    return {
        **clean_summary,
        "local_time_column": news_config["local_time_column"],
        "leak_check": leak_check,
        "version_all": summarize_article_file(
            all_article_df, all_path, project_root, news_config["coin_list_column"]
        ),
        "version_btc": summarize_article_file(
            btc_article_df, btc_path, project_root, news_config["coin_list_column"]
        ),
        "block_counts": {
            "file": str(block_count_path.relative_to(project_root)),
            "sha256": compute_sha256(block_count_path),
            "n_blocks": int(len(block_count_df)),
            "n_news_all_total": int(block_count_df["n_news_all"].sum()),
            "n_news_btc_total": int(block_count_df["n_news_btc"].sum()),
            "columns": {name: str(dtype) for name, dtype in block_count_df.dtypes.items()},
        },
    }
