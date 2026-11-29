"""월별 1분 캔들 zip 을 읽어 UTC 시각이 붙은 하나의 1분 시계열로 만드는 모듈."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.time_blocks import DATETIME_UNIT


def detect_timestamp_unit(
    open_time_values: pd.Series, timestamp_unit_by_digits: dict[int, str]
) -> str:
    """open_time 정수의 자릿수로 타임스탬프 단위(ms, us 등)를 판별한다.

    한 파일 안에서 자릿수가 섞여 있거나 설정에 없는 자릿수면 오류를 낸다.
    """
    min_digit_count = len(str(int(open_time_values.min())))
    max_digit_count = len(str(int(open_time_values.max())))
    if min_digit_count != max_digit_count:
        raise ValueError(
            f"한 파일 안에 타임스탬프 자릿수가 섞여 있습니다: {min_digit_count} ~ {max_digit_count}"
        )
    if min_digit_count not in timestamp_unit_by_digits:
        raise ValueError(
            f"설정(timestamp_unit_by_digits)에 없는 타임스탬프 자릿수입니다: {min_digit_count}"
        )
    return timestamp_unit_by_digits[min_digit_count]


def get_single_csv_member_name(zip_file: zipfile.ZipFile, zip_path: Path) -> str:
    """zip 안에 CSV 가 정확히 하나인지 확인하고 그 이름을 돌려준다."""
    csv_member_names = [
        member_name
        for member_name in zip_file.namelist()
        if member_name.lower().endswith(".csv")
    ]
    if len(csv_member_names) != 1:
        raise ValueError(f"zip 안의 CSV 가 하나가 아닙니다: {zip_path} → {csv_member_names}")
    return csv_member_names[0]


def csv_has_header_row(zip_file: zipfile.ZipFile, csv_member_name: str) -> bool:
    """CSV 첫 줄이 헤더인지 판별한다 (첫 칸이 숫자가 아니면 헤더로 본다)."""
    with zip_file.open(csv_member_name) as csv_file:
        first_line = csv_file.readline().decode("utf-8")
    first_field = first_line.split(",")[0].strip()
    return not first_field.isdigit()


def read_monthly_kline_zip(
    zip_path: Path, year_month: str, market_config: dict[str, Any]
) -> tuple[pd.DataFrame, str]:
    """한 달치 zip 을 읽어 1분 캔들 DataFrame 과 판별된 타임스탬프 단위를 돌려준다.

    open_time_utc 열(UTC, 캔들 시작 시각)을 추가한다.
    """
    kline_columns = market_config["kline_columns"]
    integer_columns = set(market_config["kline_integer_columns"])
    # 정수 열은 int64, 나머지는 float64 로 고정해 파일마다 타입이 달라지지 않게 한다
    column_dtypes = {
        column_name: ("int64" if column_name in integer_columns else "float64")
        for column_name in kline_columns
    }

    with zipfile.ZipFile(zip_path) as zip_file:
        csv_member_name = get_single_csv_member_name(zip_file, zip_path)
        has_header_row = csv_has_header_row(zip_file, csv_member_name)
        with zip_file.open(csv_member_name) as csv_file:
            kline_df = pd.read_csv(
                csv_file,
                header=0 if has_header_row else None,
                names=kline_columns,
                dtype=column_dtypes,
            )

    # 자릿수로 단위를 판별해 UTC 시각으로 바꾼다 (2025-01-01 부터 현물은 마이크로초)
    timestamp_unit = detect_timestamp_unit(
        kline_df["open_time"], market_config["timestamp_unit_by_digits"]
    )
    kline_df["open_time_utc"] = pd.to_datetime(
        kline_df["open_time"], unit=timestamp_unit, utc=True
    ).dt.as_unit(DATETIME_UNIT)

    # 변환이 맞았다면 모든 캔들이 파일명의 월 안에 있어야 한다 (단위 판별 오류 방지용 검사)
    observed_year_months = kline_df["open_time_utc"].dt.strftime("%Y-%m").unique().tolist()
    if observed_year_months != [year_month]:
        raise ValueError(
            f"{zip_path.name}: 변환된 시각의 월이 파일명과 다릅니다 → {observed_year_months}"
        )
    return kline_df, timestamp_unit


def load_one_minute_klines(
    file_manifest: list[dict[str, Any]], market_config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, str]]:
    """여러 달의 zip 을 읽어 시각순으로 이어 붙인 1분 캔들과 파일별 타임스탬프 단위를 돌려준다."""
    monthly_dataframes = []
    timestamp_unit_by_file: dict[str, str] = {}
    for file_record in file_manifest:
        monthly_df, timestamp_unit = read_monthly_kline_zip(
            Path(file_record["file_path"]), file_record["year_month"], market_config
        )
        monthly_dataframes.append(monthly_df)
        timestamp_unit_by_file[file_record["file_name"]] = timestamp_unit

    # 월별 조각을 이어 붙이고 시각순으로 정렬한다
    one_minute_df = (
        pd.concat(monthly_dataframes, ignore_index=True)
        .sort_values("open_time_utc", kind="stable")
        .reset_index(drop=True)
    )

    # 같은 분이 두 번 나오면 수익률이 틀어지므로 임의로 고르지 않고 멈춘다
    duplicated_minute_count = int(one_minute_df["open_time_utc"].duplicated().sum())
    if duplicated_minute_count > 0:
        raise ValueError(f"중복된 1분 캔들이 {duplicated_minute_count}개 있습니다.")
    # 로그를 취하기 전에 종가가 양수인지 확인한다
    if not (one_minute_df["close"] > 0).all():
        raise ValueError("종가가 0 이하인 1분 캔들이 있습니다.")
    return one_minute_df, timestamp_unit_by_file


def find_missing_minutes(
    one_minute_df: pd.DataFrame,
    window_start_utc: pd.Timestamp,
    window_end_exclusive_utc: pd.Timestamp,
    kline_interval_minutes: int,
) -> pd.DatetimeIndex:
    """[window_start, window_end) 에서 캔들이 없는 분(캔들 시작 시각)의 목록을 돌려준다."""
    expected_minutes = pd.date_range(
        start=window_start_utc,
        end=window_end_exclusive_utc,
        freq=f"{kline_interval_minutes}min",
        inclusive="left",
    ).as_unit(DATETIME_UNIT)
    observed_minutes = pd.DatetimeIndex(one_minute_df["open_time_utc"])
    return expected_minutes.difference(observed_minutes)
