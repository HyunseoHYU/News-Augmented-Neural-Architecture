"""B-1. 뉴스 원본의 구조를 조사하는 모듈 (파일 형식, 표·필드, 기사-코인 연결, 발행 시각 표기).

여기서 세는 "기간 내 기사 수"는 발행 시각이 UTC 라고 가정했을 때의 잠정 수치다.
변환·필터 결과를 data/processed 에 저장하는 일은 이 모듈에서 하지 않는다.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config_loader import PeriodBounds, get_period_bounds
from src.news_ingest_order import summarize_ingest_order_consistency
from src.news_loader import (
    SQL_INSERT_PREFIX,
    get_sql_dump_path,
    parse_published_at_naive,
    read_news_table,
    read_sql_dump_news_flags,
)

# SQL 덤프에서 표 정의가 시작되는 줄과 열 정의 줄의 모양
SQL_CREATE_TABLE_PATTERN = re.compile(r"^CREATE TABLE `(?P<table_name>[^`]+)` \($")
SQL_COLUMN_DEFINITION_PATTERN = re.compile(r"^\s+`(?P<column_name>[^`]+)` (?P<definition>.+?),?$")
SQL_TIME_ZONE_KEYWORD = "time_zone"
# 숫자를 모두 9 로 바꿔 표기 모양만 남길 때 쓰는 글자
DIGIT_PLACEHOLDER = "9"
MINUTES_PER_HOUR = 60
SECONDS_PER_DAY = 86400.0
PERCENT = 100.0


def summarize_table(table_df: pd.DataFrame) -> dict[str, Any]:
    """표 하나의 행 수, 열 이름, 열별 결측 수와 빈 문자열 수를 정리한다."""
    null_count_by_column = table_df.isna().sum()
    empty_text_count_by_column = (table_df == "").sum()
    return {
        "n_rows": int(len(table_df)),
        "columns": list(table_df.columns),
        "null_count_by_column": {
            column_name: int(null_count)
            for column_name, null_count in null_count_by_column.items()
            if null_count > 0
        },
        "empty_text_count_by_column": {
            column_name: int(empty_count)
            for column_name, empty_count in empty_text_count_by_column.items()
            if empty_count > 0
        },
    }


def inspect_sql_dump(sql_dump_path: Path) -> dict[str, Any]:
    """SQL 덤프의 머리말, 시간대 설정 문장, 표 정의(열 이름과 자료형), 표별 행 수를 읽는다."""
    header_comment_lines: list[str] = []
    time_zone_statements: list[str] = []
    column_definitions_by_table: dict[str, dict[str, str]] = {}
    row_count_by_table: dict[str, int] = {}

    table_being_defined = None
    table_being_filled = None
    has_seen_first_table = False
    with open(sql_dump_path, encoding="utf-8", newline="") as sql_file:
        for raw_line in sql_file:
            line = raw_line.rstrip("\r\n")
            # 1) 값 줄: 어느 표의 행인지 세기만 한다 (내용은 읽지 않는다)
            if line.startswith("("):
                if table_being_filled is not None:
                    row_count_by_table[table_being_filled] = (
                        row_count_by_table.get(table_being_filled, 0) + 1
                    )
                continue
            if line.startswith(SQL_INSERT_PREFIX):
                table_being_filled = line.split("`")[1]
                continue
            # 2) 표 정의 블록: "CREATE TABLE `이름` (" 부터 ")" 로 시작하는 줄까지
            create_match = SQL_CREATE_TABLE_PATTERN.match(line)
            if create_match is not None:
                has_seen_first_table = True
                table_being_defined = create_match.group("table_name")
                column_definitions_by_table[table_being_defined] = {}
                continue
            if table_being_defined is not None:
                column_match = SQL_COLUMN_DEFINITION_PATTERN.match(line)
                if column_match is not None:
                    column_definitions_by_table[table_being_defined][
                        column_match.group("column_name")
                    ] = column_match.group("definition")
                if line.startswith(")"):
                    table_being_defined = None
                continue
            # 3) 값이 아닌 줄 가운데 시간대를 언급하는 문장을 모두 모은다
            if SQL_TIME_ZONE_KEYWORD in line.lower():
                time_zone_statements.append(line)
            # 4) 첫 표 정의 앞의 주석(덤프 도구, 만든 시각, 서버 버전)을 모은다
            if not has_seen_first_table and line.startswith("-- ") and line[3:].strip():
                header_comment_lines.append(line[3:].strip())

    return {
        "header_comment_lines": header_comment_lines,
        "time_zone_statements": time_zone_statements,
        "column_definitions_by_table": column_definitions_by_table,
        "row_count_by_table": row_count_by_table,
    }


def find_time_like_columns(
    column_names_by_table: dict[str, list[str]], keywords: list[str]
) -> dict[str, list[str]]:
    """표마다 이름에 시각 관련 낱말이 들어 있는 열을 찾는다 (수집 시각 같은 다른 시각 열 탐색용)."""
    return {
        table_name: [
            column_name
            for column_name in column_names
            if any(keyword in column_name.lower() for keyword in keywords)
        ]
        for table_name, column_names in column_names_by_table.items()
    }


def inspect_published_at_notation(news_df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """발행 시각 열의 표기 모양(자릿수 패턴), 시간대 표시 유무, 최솟값·최댓값을 정리한다."""
    published_at_text = news_df[config["news"]["columns"]["published_at"]]
    # 숫자를 모두 9 로 바꾸면 "9999-99-99 99:99:99" 같은 표기 모양만 남는다
    notation_patterns = published_at_text.str.replace(r"\d", DIGIT_PLACEHOLDER, regex=True)
    # 시간대 표시(Z, UTC, GMT, +hh:mm, T 구분자)가 하나라도 있는지 본다
    has_timezone_marker = published_at_text.str.contains(
        r"Z$|UTC|GMT|[+-]\d\d:?\d\d$|T", regex=True
    )
    return {
        "column_name": published_at_text.name,
        "notation_pattern_counts": {
            pattern: int(count) for pattern, count in notation_patterns.value_counts().items()
        },
        "n_values_with_timezone_marker": int(has_timezone_marker.sum()),
        "min_text": str(published_at_text.min()),
        "max_text": str(published_at_text.max()),
        "example_values": published_at_text.head(3).tolist(),
    }


def compare_csv_and_sql_published_at(
    news_df: pd.DataFrame, sql_flag_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """CSV 와 SQL 덤프의 기사 id 집합과 발행 시각 표기가 서로 같은지 확인한다."""
    column_names = config["news"]["columns"]
    merged_df = news_df[[column_names["news_id"], column_names["published_at"]]].merge(
        sql_flag_df,
        on=column_names["news_id"],
        how="outer",
        suffixes=("_csv", "_sql"),
        indicator=True,
    )
    is_in_both = merged_df["_merge"] == "both"
    is_same_text = (
        merged_df[column_names["published_at"] + "_csv"]
        == merged_df[column_names["published_at"] + "_sql"]
    )
    return {
        "n_ids_only_in_csv": int((merged_df["_merge"] == "left_only").sum()),
        "n_ids_only_in_sql": int((merged_df["_merge"] == "right_only").sum()),
        "n_ids_in_both": int(is_in_both.sum()),
        "n_published_at_text_mismatch": int((is_in_both & ~is_same_text).sum()),
    }


def build_coin_codes_by_news_id(
    link_df: pd.DataFrame, currency_df: pd.DataFrame, config: dict[str, Any]
) -> pd.Series:
    """연결 표와 코인 표를 이어 기사 id 별 코인 코드 집합(frozenset)을 만든다."""
    column_names = config["news"]["columns"]
    code_by_currency_id = currency_df.set_index(column_names["currency_id"])[
        column_names["currency_code"]
    ]
    link_codes = link_df[column_names["link_currency_id"]].map(code_by_currency_id)
    return link_codes.groupby(link_df[column_names["link_news_id"]]).agg(frozenset)


def inspect_article_coin_linkage(
    news_df: pd.DataFrame,
    link_df: pd.DataFrame,
    currency_df: pd.DataFrame,
    joined_df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """기사와 코인이 어떻게 연결되는지(연결 표의 구조, 기사당 코인 수, 고아 행)를 조사한다."""
    news_config = config["news"]
    column_names = news_config["columns"]
    news_ids = news_df[column_names["news_id"]]
    link_news_ids = link_df[column_names["link_news_id"]]
    link_currency_ids = link_df[column_names["link_currency_id"]]

    # 1) 기사 한 건에 연결된 코인 수 (연결이 없는 기사는 0)
    n_coins_by_news_id = link_news_ids.value_counts().reindex(news_ids, fill_value=0)
    coin_count_distribution = n_coins_by_news_id.value_counts().sort_index()

    # 2) BTC 코인 행과 BTC 가 연결된 기사 수
    is_btc_currency = currency_df[column_names["currency_code"]] == news_config["btc_currency_code"]
    btc_currency_ids = currency_df.loc[is_btc_currency, column_names["currency_id"]].tolist()
    btc_news_ids = set(link_news_ids[link_currency_ids.isin(btc_currency_ids)])

    # 3) joined 표의 쉼표로 이은 코인 열이 연결 표와 같은 내용인지 확인한다
    codes_from_links = build_coin_codes_by_news_id(link_df, currency_df, config)
    joined_codes_text = joined_df.set_index(column_names["news_id"])[
        column_names["joined_currencies"]
    ]
    separator = news_config["joined_currencies_separator"]
    codes_from_joined = joined_codes_text.dropna().map(
        lambda codes_text: frozenset(codes_text.split(separator))
    )
    empty_code_set: frozenset[str] = frozenset()
    n_joined_mismatch = sum(
        codes_from_joined.get(news_id, empty_code_set)
        != codes_from_links.get(news_id, empty_code_set)
        for news_id in news_ids
    )

    return {
        "n_links": int(len(link_df)),
        "n_duplicate_links": int(link_df.duplicated().sum()),
        "n_links_with_unknown_news_id": int((~link_news_ids.isin(news_ids)).sum()),
        "n_links_with_unknown_currency_id": int(
            (~link_currency_ids.isin(currency_df[column_names["currency_id"]])).sum()
        ),
        "n_currencies": int(len(currency_df)),
        "n_duplicate_currency_codes": int(
            currency_df[column_names["currency_code"]].duplicated().sum()
        ),
        "n_news_with_coin": int((n_coins_by_news_id > 0).sum()),
        "n_news_without_coin": int((n_coins_by_news_id == 0).sum()),
        "n_coins_per_news_distribution": {
            str(n_coins): int(n_news) for n_coins, n_news in coin_count_distribution.items()
        },
        "btc_currency_rows": currency_df.loc[is_btc_currency].to_dict(orient="records"),
        "n_news_tagged_btc_total": len(btc_news_ids),
        "n_joined_currencies_mismatch": int(n_joined_mismatch),
    }


def get_btc_news_id_set(
    link_df: pd.DataFrame, currency_df: pd.DataFrame, config: dict[str, Any]
) -> set[str]:
    """BTC 코인이 연결된 기사 id 집합을 돌려준다."""
    news_config = config["news"]
    column_names = news_config["columns"]
    is_btc_currency = currency_df[column_names["currency_code"]] == news_config["btc_currency_code"]
    btc_currency_ids = currency_df.loc[is_btc_currency, column_names["currency_id"]]
    is_btc_link = link_df[column_names["link_currency_id"]].isin(btc_currency_ids)
    return set(link_df.loc[is_btc_link, column_names["link_news_id"]])


def select_in_period(
    published_at_naive: pd.Series, period_bounds: PeriodBounds, assumed_offset_hours: float
) -> pd.Series:
    """발행 시각 표기가 UTC+assumed_offset_hours 라고 가정했을 때 기간 안에 드는지 표시한다.

    표기 시각에서 가정한 차이를 빼면 UTC 시각이 된다. 기간은 [시작, 끝) 이다.
    """
    assumed_utc = published_at_naive - pd.Timedelta(minutes=assumed_offset_hours * MINUTES_PER_HOUR)
    period_start_naive = period_bounds.start_utc.tz_localize(None)
    period_end_naive = period_bounds.end_exclusive_utc.tz_localize(None)
    return (assumed_utc >= period_start_naive) & (assumed_utc < period_end_naive)


def count_provisional_in_period(
    published_at_naive: pd.Series,
    is_btc_tagged: pd.Series,
    period_bounds: PeriodBounds,
    offset_hours_list: list[float],
) -> list[dict[str, Any]]:
    """가정한 시간대 차이별로 기간 내 기사 수를 (a) BTC 태그, (b) 전체로 센다 (잠정)."""
    count_rows = []
    for assumed_offset_hours in offset_hours_list:
        is_in_period = select_in_period(published_at_naive, period_bounds, assumed_offset_hours)
        count_rows.append(
            {
                "assumed_offset_hours": assumed_offset_hours,
                "n_articles_all": int(is_in_period.sum()),
                "n_articles_btc": int((is_in_period & is_btc_tagged).sum()),
            }
        )
    return count_rows


def summarize_coverage(
    in_period_df: pd.DataFrame,
    published_at_naive: pd.Series,
    period_bounds: PeriodBounds,
    config: dict[str, Any],
) -> dict[str, Any]:
    """기간 내 기사가 달·날짜·수집 경로별로 얼마나 고르게 있는지 정리한다 (UTC 가정, 잠정)."""
    news_config = config["news"]
    acquisition_flag = in_period_df[news_config["columns"]["acquisition_flag"]]
    year_month = published_at_naive.dt.strftime("%Y-%m")

    # 1) 달별 기사 수: 전체, BTC 태그, 수집 경로 표시별
    monthly_df = pd.DataFrame(
        {
            "n_articles_all": year_month.value_counts(),
            "n_articles_btc": year_month[in_period_df["is_btc_tagged"]].value_counts(),
        }
    )
    monthly_by_flag = pd.crosstab(year_month, acquisition_flag).add_prefix("n_acquisition_flag_")
    monthly_df = monthly_df.join(monthly_by_flag).fillna(0).astype(int).sort_index()

    # 2) 날짜별 기사 수: 기간의 모든 날짜를 격자로 두고 빈 날은 0 으로 센다
    all_days = pd.date_range(
        period_bounds.start_utc.tz_localize(None),
        period_bounds.end_exclusive_utc.tz_localize(None),
        freq="D",
        inclusive="left",
    )
    daily_counts = published_at_naive.dt.floor("D").value_counts().reindex(all_days, fill_value=0)
    low_coverage_threshold = news_config["inspection"]["low_coverage_daily_threshold"]
    low_coverage_days = daily_counts[daily_counts < low_coverage_threshold]

    # 3) 수집 경로 표시별로 발행 시각의 처음과 끝
    flag_ranges = {
        str(flag_value): {
            "n_articles": int(len(group_times)),
            "first_published_at": str(group_times.min()),
            "last_published_at": str(group_times.max()),
        }
        for flag_value, group_times in published_at_naive.groupby(acquisition_flag)
    }

    return {
        "monthly": [
            {"year_month": index_value, **row_values}
            for index_value, row_values in monthly_df.to_dict(orient="index").items()
        ],
        "daily_count_summary": {
            "n_days": int(len(daily_counts)),
            "min": int(daily_counts.min()),
            "median": float(daily_counts.median()),
            "mean": float(daily_counts.mean()),
            "max": int(daily_counts.max()),
            "n_days_with_zero_articles": int((daily_counts == 0).sum()),
        },
        "low_coverage_daily_threshold": low_coverage_threshold,
        "n_low_coverage_days": int(len(low_coverage_days)),
        "first_low_coverage_day": None
        if low_coverage_days.empty
        else str(low_coverage_days.index.min().date()),
        "low_coverage_days_by_month": {
            month: int(n_days)
            for month, n_days in low_coverage_days.index.strftime("%Y-%m")
            .value_counts()
            .sort_index()
            .items()
        },
        "by_acquisition_flag": flag_ranges,
        "tail_after_main_acquisition_path": summarize_tail_after_main_acquisition_path(
            in_period_df, published_at_naive, period_bounds, config
        ),
    }


def summarize_tail_after_main_acquisition_path(
    in_period_df: pd.DataFrame,
    published_at_naive: pd.Series,
    period_bounds: PeriodBounds,
    config: dict[str, Any],
) -> dict[str, Any]:
    """기사가 가장 많은 수집 경로가 끝난 뒤의 구간(꼬리)이 얼마나 길고 성긴지 정리한다 (UTC 가정, 잠정).

    꼬리 = 주된 수집 경로의 마지막 기사 발행 시각부터 기간 끝까지.
    """
    acquisition_flag = in_period_df[config["news"]["columns"]["acquisition_flag"]]
    main_flag = acquisition_flag.value_counts().idxmax()
    tail_start = published_at_naive[acquisition_flag == main_flag].max()
    period_start = period_bounds.start_utc.tz_localize(None)
    period_end = period_bounds.end_exclusive_utc.tz_localize(None)
    test_start = period_bounds.test_start_utc.tz_localize(None)

    # 꼬리와 그 앞 구간의 길이(일)와 기사 수로 하루 평균을 구한다
    is_in_tail = published_at_naive > tail_start
    n_days_tail = (period_end - tail_start).total_seconds() / SECONDS_PER_DAY
    n_days_before = (tail_start - period_start).total_seconds() / SECONDS_PER_DAY
    n_days_test = (period_end - test_start).total_seconds() / SECONDS_PER_DAY
    # 꼬리 가운데 테스트 구간과 겹치는 길이
    n_days_tail_in_test = (period_end - max(tail_start, test_start)).total_seconds() / SECONDS_PER_DAY
    n_articles_tail = int(is_in_tail.sum())
    n_articles_before = int((~is_in_tail).sum())
    return {
        "main_acquisition_flag": str(main_flag),
        "tail_start": str(tail_start),
        "n_days_tail": round(n_days_tail, 1),
        "n_articles_tail": n_articles_tail,
        "n_articles_btc_tail": int((is_in_tail & in_period_df["is_btc_tagged"]).sum()),
        "mean_daily_articles_tail": round(n_articles_tail / n_days_tail, 1) if n_days_tail > 0 else None,
        "mean_daily_articles_before": round(n_articles_before / n_days_before, 1),
        "tail_share_of_test_period_percent": round(n_days_tail_in_test / n_days_test * PERCENT, 1),
    }


def summarize_time_of_day(published_at_naive: pd.Series) -> dict[str, Any]:
    """발행 시각의 시(hour)·분·초 분포를 정리한다 (시간대 판단의 보조 자료)."""
    hour_share = published_at_naive.dt.hour.value_counts(normalize=True).sort_index() * PERCENT
    minute_share = published_at_naive.dt.minute.value_counts(normalize=True) * PERCENT
    return {
        "hour_share_percent": {str(hour): round(float(share), 2) for hour, share in hour_share.items()},
        "peak_hour": int(hour_share.idxmax()),
        "minute_00_share_percent": round(float(minute_share.get(0, 0.0)), 2),
        "minute_30_share_percent": round(float(minute_share.get(30, 0.0)), 2),
        "second_00_share_percent": round(
            float((published_at_naive.dt.second == 0).mean() * PERCENT), 2
        ),
    }


def summarize_field_availability(in_period_df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """기간 내 기사에서 본문 요약·원문 주소가 얼마나 비어 있는지, 투표 수 합계가 얼마인지 정리한다."""
    column_names = config["news"]["columns"]
    n_articles = len(in_period_df)
    availability = {"n_articles": int(n_articles)}
    for field_key in ("description", "source_url"):
        field_values = in_period_df[column_names[field_key]]
        n_missing = int(field_values.isna().sum() + (field_values == "").sum())
        availability[f"n_missing_{field_key}"] = n_missing
        availability[f"missing_rate_{field_key}_percent"] = round(n_missing / n_articles * PERCENT, 2)
    vote_totals = in_period_df[column_names["vote_columns"]].astype("int64").sum()
    availability["vote_column_totals"] = {name: int(total) for name, total in vote_totals.items()}
    return availability


def count_duplicate_candidates(in_period_df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """기간 내 기사에서 중복 후보(같은 ID, 같은 제목+같은 발행 시각)의 수를 센다 (제거는 하지 않는다)."""
    column_names = config["news"]["columns"]
    title_and_time = [column_names["title"], column_names["published_at"]]
    return {
        "n_duplicate_news_id": int(in_period_df[column_names["news_id"]].duplicated().sum()),
        "n_duplicate_title_and_published_at": int(in_period_df.duplicated(subset=title_and_time).sum()),
        "n_duplicate_title_only": int(in_period_df[column_names["title"]].duplicated().sum()),
        "n_duplicate_cryptopanic_url": int(
            in_period_df[column_names["cryptopanic_url"]].duplicated().sum()
        ),
    }


def map_source_domain(
    article_df: pd.DataFrame, source_df: pd.DataFrame, config: dict[str, Any]
) -> pd.Series:
    """기사마다 출처 표의 도메인을 붙인다 (출처 id 로 연결)."""
    column_names = config["news"]["columns"]
    domain_by_source_id = source_df.set_index(column_names["source_table_id"])[
        column_names["source_domain"]
    ]
    return article_df[column_names["source_id"]].map(domain_by_source_id)


def summarize_source_domains(
    in_period_df: pd.DataFrame, source_df: pd.DataFrame, config: dict[str, Any], n_top: int
) -> dict[str, Any]:
    """기간 내 기사의 출처(도메인) 상위 목록을 수집 경로 표시별로 정리한다."""
    column_names = config["news"]["columns"]
    source_domain = map_source_domain(in_period_df, source_df, config)
    acquisition_flag = in_period_df[column_names["acquisition_flag"]]
    # 출처 이름이 Reddit 게시판·트위터 계정 등의 모양이면 기사가 아닌 글로 센다 (빼지는 않는다)
    social_pattern = "|".join(config["news"]["inspection"]["social_source_domain_patterns"])
    is_social_source = source_domain.str.contains(social_pattern, case=False, regex=True, na=False)
    return {
        "n_distinct_sources": int(source_domain.nunique()),
        "n_articles_from_social_sources": int(is_social_source.sum()),
        "n_btc_articles_from_social_sources": int(
            (is_social_source & in_period_df["is_btc_tagged"]).sum()
        ),
        "top_social_sources": {
            domain: int(count)
            for domain, count in source_domain[is_social_source].value_counts().head(n_top).items()
        },
        "top_domains_by_acquisition_flag": {
            str(flag_value): {
                domain: int(count)
                for domain, count in group_domains.value_counts().head(n_top).items()
            }
            for flag_value, group_domains in source_domain.groupby(acquisition_flag)
        },
    }


def run_news_inspection(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """뉴스 원본의 구조 조사를 모두 실행하고 요약(dict)을 돌려준다. 아무것도 변환·저장하지 않는다."""
    news_config = config["news"]
    column_names = news_config["columns"]
    inspection_config = news_config["inspection"]
    period_bounds = get_period_bounds(config)

    # 1) CSV 표와 SQL 덤프를 읽는다
    table_by_name = {
        table_name: read_news_table(config, project_root, table_name)
        for table_name in news_config["tables"]
    }
    news_df = table_by_name["news"]
    sql_dump_summary = inspect_sql_dump(get_sql_dump_path(config, project_root))
    sql_flag_df = read_sql_dump_news_flags(config, project_root)

    # 2) 수집 경로 표시(SQL 덤프에만 있음)와 BTC 태그 여부를 기사 표에 붙인다
    news_df = news_df.merge(
        sql_flag_df[[column_names["news_id"], column_names["acquisition_flag"]]],
        on=column_names["news_id"],
        how="left",
        validate="one_to_one",
    )
    btc_news_ids = get_btc_news_id_set(
        table_by_name["news_currency"], table_by_name["currency"], config
    )
    news_df["is_btc_tagged"] = news_df[column_names["news_id"]].isin(btc_news_ids)

    # 3) 발행 시각을 표기 그대로(시간대 없이) 읽고, UTC 라고 가정했을 때의 기간 내 기사를 고른다
    published_at_naive = parse_published_at_naive(news_df, config)
    is_in_period_if_utc = select_in_period(published_at_naive, period_bounds, 0.0)
    in_period_df = news_df[is_in_period_if_utc]
    in_period_published_at = published_at_naive[is_in_period_if_utc]

    column_names_by_table = {
        table_name: list(table_df.columns) for table_name, table_df in table_by_name.items()
    }
    column_names_by_table.update(
        {
            f"sql:{table_name}": list(column_definitions)
            for table_name, column_definitions in sql_dump_summary[
                "column_definitions_by_table"
            ].items()
        }
    )

    return {
        "csv_tables": {
            table_name: summarize_table(table_df) for table_name, table_df in table_by_name.items()
        },
        "sql_dump": sql_dump_summary,
        "time_like_columns": find_time_like_columns(
            column_names_by_table, inspection_config["time_like_column_keywords"]
        ),
        "published_at_notation": inspect_published_at_notation(news_df, config),
        "csv_vs_sql_published_at": compare_csv_and_sql_published_at(news_df, sql_flag_df, config),
        "acquisition_flag_counts_total": {
            str(flag_value): int(count)
            for flag_value, count in news_df[column_names["acquisition_flag"]]
            .value_counts()
            .sort_index()
            .items()
        },
        "article_coin_linkage": inspect_article_coin_linkage(
            table_by_name["news"],
            table_by_name["news_currency"],
            table_by_name["currency"],
            table_by_name["joined"],
            config,
        ),
        "provisional_in_period_counts": count_provisional_in_period(
            published_at_naive,
            news_df["is_btc_tagged"],
            period_bounds,
            inspection_config["offset_sensitivity_hours"],
        ),
        "provisional_coverage_if_utc": summarize_coverage(
            in_period_df, in_period_published_at, period_bounds, config
        ),
        "provisional_time_of_day_if_utc": summarize_time_of_day(in_period_published_at),
        "provisional_field_availability_if_utc": summarize_field_availability(in_period_df, config),
        "provisional_duplicate_candidates_if_utc": count_duplicate_candidates(in_period_df, config),
        "provisional_source_domains_if_utc": summarize_source_domains(
            in_period_df,
            table_by_name["source"],
            config,
            n_top=inspection_config["n_top_source_domains"],
        ),
        "provisional_ingest_order_consistency_if_utc": summarize_ingest_order_consistency(
            in_period_df,
            in_period_published_at,
            map_source_domain(in_period_df, table_by_name["source"], config),
            config,
        ),
    }
