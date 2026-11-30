"""B-2 (앞부분). 뉴스 기사를 UTC 로 변환하고, 기간으로 거르고, 중복을 없애 기사 표를 만드는 모듈.

연구자가 발행 시각의 시간대를 확정한 뒤에만 실행된다 (pipeline_gates.require_confirmed_timezone).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config_loader import PeriodBounds, get_period_bounds
from src.news_loader import parse_published_at_naive, read_news_table, read_sql_dump_news_flags
from src.pipeline_gates import require_confirmed_timezone
from src.time_blocks import DATETIME_UNIT

UTC_TIMEZONE = "UTC"


def convert_published_at_to_utc(published_at_naive: pd.Series, timezone_name: str) -> pd.Series:
    """시간대 정보가 없는 발행 시각에 확정된 시간대를 붙이고 UTC 로 바꾼다.

    서머타임 때문에 존재하지 않거나 두 번 나오는 시각이 있으면 오류를 낸다 (임의로 고르지 않는다).
    """
    localized = published_at_naive.dt.tz_localize(
        timezone_name, ambiguous="raise", nonexistent="raise"
    )
    return localized.dt.tz_convert(UTC_TIMEZONE).dt.as_unit(DATETIME_UNIT)


def select_period_rows(published_at_utc: pd.Series, period_bounds: PeriodBounds) -> pd.Series:
    """발행 시각이 [기간 시작, 기간 끝) 안에 드는 행을 표시한다."""
    return (published_at_utc >= period_bounds.start_utc) & (
        published_at_utc < period_bounds.end_exclusive_utc
    )


def clean_description(description: pd.Series) -> pd.Series:
    """본문 요약이 비어 있거나 공백뿐이면 결측으로 바꾼다 (있는 경우에만 남긴다)."""
    is_blank = description.notna() & (description.str.strip() == "")
    return description.mask(is_blank, pd.NA)


def load_articles_with_utc_time(config: dict[str, Any], project_root: Path) -> pd.DataFrame:
    """기사 표를 읽어 숫자 id, UTC 발행 시각, 수집 경로 표시를 붙인다 (아직 거르지 않는다)."""
    news_config = config["news"]
    column_names = news_config["columns"]
    timezone_name = require_confirmed_timezone(config)

    news_df = read_news_table(config, project_root, "news")
    # 수집 경로 표시(api 열)는 SQL 덤프에만 있으므로 id 로 붙인다
    news_df = news_df.merge(
        read_sql_dump_news_flags(config, project_root)[
            [column_names["news_id"], column_names["acquisition_flag"]]
        ],
        on=column_names["news_id"],
        how="left",
        validate="one_to_one",
    )
    # 원본 표기(시간대 없음)에 확정된 시간대를 붙여 UTC 로 바꾼다
    published_at_utc = convert_published_at_to_utc(
        parse_published_at_naive(news_df, config), timezone_name
    )
    return news_df.assign(
        news_id=news_df[column_names["news_id"]].astype("int64"),
        published_at_utc=published_at_utc,
    )


def deduplicate_articles(article_df: pd.DataFrame, title_column: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """중복 기사를 없앤다: (1) 같은 ID, (2) 같은 제목 + 같은 발행 시각.

    남기는 행은 언제나 기사 id 가 가장 작은 것이다. 돌려주는 표에는 kept_news_id 열이 있어,
    없앤 기사의 코인 목록을 남긴 기사로 합칠 때 쓴다 (없앤 행까지 모두 들어 있다).
    """
    # 1) id 순으로 정렬해 "가장 작은 id 를 남긴다"는 규칙이 행 순서와 무관하게 지켜지게 한다
    sorted_df = article_df.sort_values("news_id", kind="stable")

    # 2) 같은 ID 가 여러 번 나오면 첫 행만 남긴다
    is_repeated_id = sorted_df["news_id"].duplicated(keep="first")
    unique_id_df = sorted_df[~is_repeated_id]

    # 3) 같은 제목 + 같은 발행 시각인 묶음마다 가장 작은 id 를 대표로 정한다
    kept_news_id = unique_id_df.groupby([title_column, "published_at_utc"], sort=False)[
        "news_id"
    ].transform("min")
    unique_id_df = unique_id_df.assign(kept_news_id=kept_news_id)
    is_same_title_and_time_duplicate = unique_id_df["news_id"] != unique_id_df["kept_news_id"]

    removal_counts = {
        "n_removed_same_id": int(is_repeated_id.sum()),
        "n_removed_same_title_and_published_at": int(is_same_title_and_time_duplicate.sum()),
    }
    return unique_id_df, removal_counts


def build_coin_codes_by_kept_news_id(
    link_df: pd.DataFrame,
    currency_df: pd.DataFrame,
    kept_news_id_by_news_id: pd.Series,
    config: dict[str, Any],
) -> pd.Series:
    """남긴 기사마다 연결된 코인 코드 목록을 만든다 (없앤 중복 기사의 코인도 합친다).

    목록은 알파벳순이고 같은 코드는 한 번만 넣는다.
    """
    column_names = config["news"]["columns"]
    code_by_currency_id = currency_df.set_index(column_names["currency_id"])[
        column_names["currency_code"]
    ]
    # 1) 연결 표의 기사 id 를 "남긴 기사 id" 로 바꾼다 (기간 밖 기사의 연결은 여기서 빠진다)
    link_kept_news_id = (
        link_df[column_names["link_news_id"]].astype("int64").map(kept_news_id_by_news_id)
    )
    link_coin_code = link_df[column_names["link_currency_id"]].map(code_by_currency_id)
    is_usable_link = link_kept_news_id.notna()

    # 2) 남긴 기사별로 코인 코드를 모아 정렬한다
    return (
        link_coin_code[is_usable_link]
        .groupby(link_kept_news_id[is_usable_link].astype("int64"))
        .agg(lambda coin_codes: sorted(set(coin_codes)))
    )


def build_article_table(
    kept_df: pd.DataFrame,
    coin_codes_by_news_id: pd.Series,
    source_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """남긴 기사로 결과 표의 열(식별자, 시각, 제목, 본문 요약, 코인 목록, 투표, 출처)을 만든다."""
    news_config = config["news"]
    column_names = news_config["columns"]
    local_time_config = news_config["local_time_column"]
    coin_list_column = news_config["coin_list_column"]

    # 행 번호를 0 부터 다시 매겨, 아래에서 만드는 열들이 같은 순서로 맞물리게 한다
    kept_df = kept_df.reset_index(drop=True)
    article_table = pd.DataFrame(
        {"news_id": kept_df["news_id"], "published_at_utc": kept_df["published_at_utc"]}
    )
    # 한국 시각 열: 같은 순간을 현지 시각으로 적은 것일 뿐이며 계산에는 쓰지 않는다
    article_table[local_time_config["column_name"]] = article_table[
        "published_at_utc"
    ].dt.tz_convert(local_time_config["timezone"])
    article_table["title"] = kept_df[column_names["title"]]
    article_table["description"] = clean_description(kept_df[column_names["description"]])

    # 코인 목록: 연결된 코인이 없으면 빈 목록
    coin_codes = kept_df["news_id"].map(coin_codes_by_news_id)
    article_table[coin_list_column] = [
        codes if isinstance(codes, list) else [] for codes in coin_codes
    ]
    article_table["n_coins"] = article_table[coin_list_column].map(len).astype("int64")
    btc_code = news_config["btc_currency_code"]
    article_table["is_btc_tagged"] = article_table[coin_list_column].map(
        lambda codes: btc_code in codes
    )

    # 투표·라벨 수 (발행 뒤에 쌓인 누적값이므로 예측 변수로 쓰면 미래 정보가 샌다)
    for vote_column in column_names["vote_columns"]:
        article_table[news_config["vote_column_prefix"] + vote_column] = kept_df[
            vote_column
        ].astype("int64")

    if news_config["keep_source_domain"]:
        domain_by_source_id = source_df.set_index(column_names["source_table_id"])[
            column_names["source_domain"]
        ]
        article_table["source_domain"] = kept_df[column_names["source_id"]].map(
            domain_by_source_id
        )
    if news_config["keep_acquisition_flag"]:
        article_table["acquisition_flag"] = kept_df[column_names["acquisition_flag"]].astype(
            "int64"
        )
    return article_table.sort_values(["published_at_utc", "news_id"], kind="stable").reset_index(
        drop=True
    )


def build_clean_news_articles(
    config: dict[str, Any], project_root: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """변환 → 기간 필터 → 중복 제거 → 열 정리를 거친 전체 기사 표 (b) 와 처리 요약을 돌려준다.

    버전 (a) 는 이 표에서 is_btc_tagged 인 행만 고르면 된다.
    """
    news_config = config["news"]
    column_names = news_config["columns"]
    period_bounds = get_period_bounds(config)

    # 1) 읽고 UTC 로 변환한다
    article_df = load_articles_with_utc_time(config, project_root)
    n_articles_raw = len(article_df)

    # 2) 기간으로 거른다: 발행 시각이 [시작, 끝) 인 기사만
    in_period_df = article_df[select_period_rows(article_df["published_at_utc"], period_bounds)]
    n_articles_in_period = len(in_period_df)

    # 3) 중복을 없앤다 (전체 기사 기준). kept_news_id 가 자기 id 인 행이 남는 기사다.
    marked_df, removal_counts = deduplicate_articles(in_period_df, column_names["title"])
    kept_df = marked_df[marked_df["news_id"] == marked_df["kept_news_id"]]

    # 4) 코인 목록을 만든다 (없앤 기사의 코인도 남긴 기사로 합친다)
    coin_codes_by_news_id = build_coin_codes_by_kept_news_id(
        read_news_table(config, project_root, "news_currency"),
        read_news_table(config, project_root, "currency"),
        marked_df.set_index("news_id")["kept_news_id"],
        config,
    )

    # 5) 결과 표의 열을 만든다
    article_table = build_article_table(
        kept_df, coin_codes_by_news_id, read_news_table(config, project_root, "source"), config
    )
    clean_summary = {
        "published_at_timezone": news_config["published_at_timezone"],
        "n_articles_raw": int(n_articles_raw),
        "n_articles_in_period_before_dedup": int(n_articles_in_period),
        **removal_counts,
        "n_articles_after_dedup": int(len(article_table)),
    }
    return article_table, clean_summary
