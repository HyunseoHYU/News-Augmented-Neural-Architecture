"""압축을 푼 뉴스 원본(CSV 표, SQL 덤프)을 읽는 모듈. 값은 바꾸지 않고 읽기만 한다."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.news_extract import get_interim_news_dir

# SQL 덤프에서 표 하나의 값 묶음이 시작되는 줄 ("INSERT INTO `표이름` (...) VALUES")
SQL_INSERT_PREFIX = "INSERT INTO `"
# 값 한 줄의 맨 앞: "(123, " 처럼 숫자 id 로 시작한다
SQL_ROW_ID_PATTERN = re.compile(r"^\((\d+), ")
# 기사 표 값 한 줄의 맨 끝: 발행 시각, 주소, 수집 경로 표시(api), 투표 수 9개 순서로 끝난다.
# 줄 끝에 고정해서 찾으므로 제목·본문 안에 비슷한 글자가 있어도 영향을 받지 않는다.
SQL_NEWS_ROW_TAIL_PATTERN = re.compile(
    r"'(?P<published_at>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', "
    r"(?:'(?:[^'\\]|\\.|'')*'|NULL), "
    r"(?P<acquisition_flag>\d)"
    r"(?:, \d+){9}\)[,;]\s*$"
)


def get_news_table_path(config: dict[str, Any], project_root: Path, table_name: str) -> Path:
    """표 이름(news, news_currency, currency, source, joined)에 해당하는 CSV 경로를 돌려준다."""
    interim_news_dir = get_interim_news_dir(config, project_root)
    return interim_news_dir / config["news"]["tables"][table_name]


def get_sql_dump_path(config: dict[str, Any], project_root: Path) -> Path:
    """압축을 푼 SQL 덤프 파일의 경로를 돌려준다."""
    return get_interim_news_dir(config, project_root) / config["news"]["sql_dump_path"]


def read_news_table(config: dict[str, Any], project_root: Path, table_name: str) -> pd.DataFrame:
    """CSV 표 하나를 모든 열이 문자열인 DataFrame 으로 읽는다 (NULL 은 결측으로).

    숫자·날짜로 바꾸는 일은 여기서 하지 않는다. 원본 표기를 그대로 조사할 수 있게 하기 위해서다.
    주의: pandas 는 따옴표로 감싼 "NULL" 과 감싸지 않은 NULL 을 구분하지 못하므로,
    값이 정확히 NULL 네 글자인 문자열도 결측으로 읽힌다.
    """
    csv_format = config["news"]["csv_format"]
    return pd.read_csv(
        get_news_table_path(config, project_root, table_name),
        dtype=str,
        encoding=csv_format["encoding"],
        quotechar=csv_format["quote_character"],
        doublequote=True,
        # 빈 문자열이나 "NA" 같은 글자를 결측으로 바꾸지 않고, NULL 표시만 결측으로 읽는다
        keep_default_na=False,
        na_values=[csv_format["null_token"]],
    )


def read_sql_dump_news_flags(config: dict[str, Any], project_root: Path) -> pd.DataFrame:
    """SQL 덤프의 기사 표에서 id, 발행 시각, 수집 경로 표시(api 열)를 읽는다.

    api 열은 CSV 에 없고 SQL 덤프에만 있다. 덤프는 기사 한 건을 한 줄에 적으므로
    줄의 맨 앞(id)과 맨 끝(발행 시각 … api … 투표 수)만 정규식으로 읽는다.
    읽지 못한 줄이 하나라도 있으면 오류를 낸다.
    """
    news_config = config["news"]
    column_names = news_config["columns"]
    news_table_name = news_config["sql_dump_news_table"]

    row_records = []
    current_table_name = None
    with open(get_sql_dump_path(config, project_root), encoding="utf-8", newline="") as sql_file:
        for line in sql_file:
            if line.startswith(SQL_INSERT_PREFIX):
                # 지금부터 나오는 값 줄이 어느 표의 것인지 기억한다
                current_table_name = line.split("`")[1]
                continue
            if not line.startswith("(") or current_table_name != news_table_name:
                continue
            id_match = SQL_ROW_ID_PATTERN.match(line)
            tail_match = SQL_NEWS_ROW_TAIL_PATTERN.search(line)
            if id_match is None or tail_match is None:
                raise ValueError(f"SQL 덤프의 기사 줄을 읽지 못했습니다: {line[:120]!r}")
            row_records.append(
                (
                    id_match.group(1),
                    tail_match.group("published_at"),
                    tail_match.group("acquisition_flag"),
                )
            )
    return pd.DataFrame(
        row_records,
        columns=[
            column_names["news_id"],
            column_names["published_at"],
            column_names["acquisition_flag"],
        ],
    )


def parse_published_at_naive(news_df: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """발행 시각 문자열을 시간대 정보가 없는 datetime 으로 바꾼다 (표기 그대로, 변환 없음).

    시간대를 붙이거나 UTC 로 옮기는 일은 사용자가 시간대를 확정한 뒤의 단계에서만 한다.
    """
    news_config = config["news"]
    return pd.to_datetime(
        news_df[news_config["columns"]["published_at"]],
        format=news_config["published_at_format"],
    )
