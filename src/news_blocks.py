"""B-2 (뒷부분). 기사를 30분 블록에 배정하고 블록별 기사 수를 세는 모듈.

규칙: 기사는 발행 시각이 [block_start, block_end) 에 드는 블록에만 들어간다.
블록 종료 시각 이후에 발행된 기사가 앞 블록에 들어가는 일이 없는지 배정 뒤에 다시 확인한다.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config_loader import PeriodBounds
from src.time_blocks import assign_block_start, build_block_grid, get_block_length


def assign_articles_to_blocks(
    article_df: pd.DataFrame, block_minutes: int, test_start_utc: pd.Timestamp
) -> pd.DataFrame:
    """기사마다 발행 시각이 속한 블록의 시작·종료 시각과 테스트 구간 여부를 붙인다."""
    # 발행 시각을 블록 길이 단위로 내림한다 (시장 데이터와 같은 함수를 쓴다)
    block_start_utc = assign_block_start(article_df["published_at_utc"], block_minutes)
    return article_df.assign(
        block_start_utc=block_start_utc,
        block_end_utc=block_start_utc + get_block_length(block_minutes),
        is_test_period=block_start_utc >= test_start_utc,
    )


def verify_no_future_leak(article_df: pd.DataFrame) -> dict[str, Any]:
    """모든 기사의 발행 시각이 자기 블록의 [시작, 종료) 안에 있는지 확인한다.

    하나라도 어긋나면(= 블록 종료 이후 발행된 기사가 그 블록에 들어 있으면) 오류를 내고 멈춘다.
    """
    published_at_utc = article_df["published_at_utc"]
    is_before_block_start = published_at_utc < article_df["block_start_utc"]
    is_at_or_after_block_end = published_at_utc >= article_df["block_end_utc"]
    n_violations = int((is_before_block_start | is_at_or_after_block_end).sum())
    if n_violations > 0:
        raise ValueError(
            f"발행 시각이 배정된 블록의 [시작, 종료) 밖에 있는 기사가 {n_violations}건 있습니다."
        )
    seconds_from_block_start = (published_at_utc - article_df["block_start_utc"]).dt.total_seconds()
    return {
        "n_articles_checked": int(len(article_df)),
        "n_published_at_or_after_block_end": int(is_at_or_after_block_end.sum()),
        "n_published_before_block_start": int(is_before_block_start.sum()),
        # 블록 시작 시각과 정확히 같은 시각에 발행된 기사 (그 시각에 시작하는 블록에 들어간다)
        "n_published_exactly_at_block_start": int((seconds_from_block_start == 0).sum()),
        "max_seconds_from_block_start": float(seconds_from_block_start.max()),
    }


def count_articles_per_block(article_df: pd.DataFrame, block_grid: pd.DatetimeIndex) -> pd.Series:
    """격자의 블록마다 기사 수를 센다 (기사가 없는 블록은 0)."""
    n_articles_by_block = article_df["block_start_utc"].value_counts()
    # 격자에 없는 블록에 배정된 기사가 있으면 기간 필터가 잘못된 것이므로 여기서 막는다
    n_outside_grid = int((~n_articles_by_block.index.isin(block_grid)).sum())
    if n_outside_grid > 0:
        raise ValueError(f"격자 밖의 블록에 배정된 기사가 있습니다 (블록 {n_outside_grid}개).")
    return n_articles_by_block.reindex(block_grid, fill_value=0).astype("int64")


def build_news_block_counts(
    all_article_df: pd.DataFrame,
    btc_article_df: pd.DataFrame,
    period_bounds: PeriodBounds,
    block_minutes: int,
) -> pd.DataFrame:
    """기간의 모든 블록에 대해 (a) BTC 태그 기사 수와 (b) 전체 기사 수를 담은 표를 만든다."""
    block_grid = build_block_grid(
        period_bounds.start_utc, period_bounds.end_exclusive_utc, block_minutes
    )
    block_count_df = pd.DataFrame(
        {
            "block_start_utc": block_grid,
            "block_end_utc": block_grid + get_block_length(block_minutes),
            "n_news_btc": count_articles_per_block(btc_article_df, block_grid).to_numpy(),
            "n_news_all": count_articles_per_block(all_article_df, block_grid).to_numpy(),
        }
    )
    block_count_df["is_test_period"] = (
        block_count_df["block_start_utc"] >= period_bounds.test_start_utc
    )
    return block_count_df
