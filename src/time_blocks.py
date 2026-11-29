"""고정 길이 시간 블록(예: 30분)의 격자를 만들고 시각을 블록에 배정하는 모듈.

시장 데이터와 뉴스 데이터가 같은 규약을 쓰도록 한곳에 모았다.
블록은 항상 [block_start, block_end) 반열린 구간이다.
"""

from __future__ import annotations

import pandas as pd

# 모든 시각 열의 내부 정밀도. Binance 현물은 2025년부터 마이크로초를 쓰므로 마이크로초로 통일한다.
DATETIME_UNIT = "us"


def build_block_grid(
    grid_start_utc: pd.Timestamp,
    grid_end_exclusive_utc: pd.Timestamp,
    block_minutes: int,
) -> pd.DatetimeIndex:
    """[grid_start, grid_end) 를 block_minutes 길이로 나눈 블록 시작 시각 격자를 만든다."""
    block_grid = pd.date_range(
        start=grid_start_utc,
        end=grid_end_exclusive_utc,
        freq=f"{block_minutes}min",
        inclusive="left",
    )
    return block_grid.as_unit(DATETIME_UNIT).rename("block_start_utc")


def assign_block_start(timestamps_utc: pd.Series, block_minutes: int) -> pd.Series:
    """각 시각이 속한 블록의 시작 시각을 구한다.

    시각 t 는 block_start <= t < block_end 인 블록에 들어간다 (내림).
    따라서 블록 종료 시각 이후의 관측이 앞 블록에 들어가는 일은 없다.
    """
    return timestamps_utc.dt.floor(f"{block_minutes}min")


def get_block_length(block_minutes: int) -> pd.Timedelta:
    """블록 길이를 Timedelta 로 돌려준다."""
    return pd.Timedelta(minutes=block_minutes)
