"""발행 시각이 cryptopanic 의 글 번호(수집 순서)와 어긋나지 않는지 보는 모듈 (보조 근거).

cryptopanic 주소에 들어 있는 글 번호는 cryptopanic 이 기사를 받아들인 순서대로 커진다.
기사를 글 번호 순으로 늘어놓았을 때 이웃한 기사들의 발행 시각 중앙값과 비교하면,
어떤 출처의 발행 시각만 한쪽으로 밀려 있는지(시간대가 다르거나 수집이 늦은 출처) 알 수 있다.
이 비교는 절대적인 시간대를 알려 주지는 않고, 데이터 전체가 한 가지 기준을 쓰는지만 보여 준다.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

MICROSECONDS_PER_MINUTE = 60_000_000
# 잔차 분포를 요약할 때 쓰는 분위수
RESIDUAL_QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def extract_cryptopanic_post_id(cryptopanic_url: pd.Series, post_id_pattern: str) -> pd.Series:
    """cryptopanic 주소에서 글 번호를 숫자로 꺼낸다 (없으면 결측)."""
    return pd.to_numeric(cryptopanic_url.str.extract(post_id_pattern)[0])


def compute_ingest_order_residual_minutes(
    article_df: pd.DataFrame, published_at_naive: pd.Series, config: dict[str, Any]
) -> pd.Series:
    """기사마다 (발행 시각 − 글 번호 순 이웃들의 발행 시각 중앙값)을 분 단위로 계산한다.

    음수면 발행 시각이 이웃보다 이르다(= 발행 시각에 비해 수집이 늦었거나 시각이 앞당겨 적혔다).
    기사가 촘촘한 수집 경로의 기사만 계산하고, 나머지는 결측으로 둔다.
    """
    news_config = config["news"]
    column_names = news_config["columns"]
    check_config = news_config["ingest_order_check"]

    # 1) 기준으로 삼을 수집 경로의 기사만 골라 글 번호 순으로 정렬한다
    post_id = extract_cryptopanic_post_id(
        article_df[column_names["cryptopanic_url"]], check_config["post_id_pattern"]
    )
    is_reference = (
        article_df[column_names["acquisition_flag"]] == check_config["acquisition_flag"]
    ) & post_id.notna()
    ordered_index = post_id[is_reference].sort_values(kind="stable").index

    # 2) 발행 시각을 분 단위 숫자로 바꾸고, 앞뒤 이웃의 중앙값을 구한다
    published_minutes = (
        published_at_naive.loc[ordered_index].astype("datetime64[us]").astype("int64")
        / MICROSECONDS_PER_MINUTE
    )
    neighbour_median_minutes = published_minutes.rolling(
        check_config["rolling_window_articles"],
        center=True,
        min_periods=check_config["rolling_min_articles"],
    ).median()

    # 3) 잔차 = 자기 발행 시각 − 이웃 중앙값 (원래 행 순서로 되돌린다)
    residual_minutes = published_minutes - neighbour_median_minutes
    return residual_minutes.reindex(article_df.index)


def summarize_ingest_order_consistency(
    article_df: pd.DataFrame,
    published_at_naive: pd.Series,
    source_domain: pd.Series,
    config: dict[str, Any],
) -> dict[str, Any]:
    """글 번호 순서와 발행 시각의 일관성을 전체·출처별로 요약한다."""
    news_config = config["news"]
    check_config = news_config["ingest_order_check"]
    residual_minutes = compute_ingest_order_residual_minutes(article_df, published_at_naive, config)
    is_checked = residual_minutes.notna()

    # 1) 글 번호 순위와 발행 시각 순위의 상관 (1 에 가까우면 순서가 거의 같다)
    post_id = extract_cryptopanic_post_id(
        article_df[news_config["columns"]["cryptopanic_url"]], check_config["post_id_pattern"]
    )
    rank_correlation = (
        post_id[is_checked].rank().corr(published_at_naive[is_checked].rank())
    )

    # 2) 출처별 잔차 중앙값: 기사 수가 충분한 출처만 본다
    source_groups = residual_minutes[is_checked].groupby(source_domain[is_checked])
    source_table = pd.DataFrame(
        {"n_articles": source_groups.size(), "median_residual_minutes": source_groups.median()}
    )
    source_table = source_table[
        source_table["n_articles"] >= check_config["min_articles_per_source"]
    ]
    is_flagged = (
        source_table["median_residual_minutes"].abs() >= check_config["flag_median_minutes"]
    )
    flagged_table = source_table[is_flagged].sort_values("median_residual_minutes")

    return {
        "acquisition_flag": check_config["acquisition_flag"],
        "n_articles_checked": int(is_checked.sum()),
        "rank_correlation": round(float(rank_correlation), 6),
        "residual_minutes_quantiles": {
            str(quantile): round(float(value), 1)
            for quantile, value in residual_minutes[is_checked]
            .quantile(RESIDUAL_QUANTILES)
            .items()
        },
        "n_sources_checked": int(len(source_table)),
        "median_residual_minutes_by_source": {
            domain: round(float(median_value), 1)
            for domain, median_value in source_table["median_residual_minutes"].items()
        },
        "flag_median_minutes": check_config["flag_median_minutes"],
        "flagged_sources": [
            {
                "source_domain": domain,
                "n_articles": int(row["n_articles"]),
                "median_residual_minutes": round(float(row["median_residual_minutes"]), 1),
            }
            for domain, row in flagged_table.iterrows()
        ],
        "n_articles_in_flagged_sources": int(flagged_table["n_articles"].sum()),
    }
