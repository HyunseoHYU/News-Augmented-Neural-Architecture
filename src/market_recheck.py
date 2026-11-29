"""C. 검증 (시장): 저장된 블록 값을 원본 1분 캔들에서 다른 방식으로 다시 계산해 대조하는 모듈.

market_blocks 는 pandas 의 groupby·shift 로 계산한다. 여기서는 블록을 하나씩 잘라 numpy 배열에
정의식을 그대로 적용한다. 계산 방식이 다르므로 한쪽 구현의 실수가 그대로 통과하기 어렵다.
입력 변수(rv, bv, ret, vol)와 타깃(y_h)이 정의대로 만들어졌는지 확인하는 데 쓴다.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import get_period_bounds
from src.market_blocks import get_required_candle_window
from src.market_download import download_monthly_kline_zips
from src.market_loader import load_one_minute_klines
from src.time_blocks import get_block_length

# 블록마다 다시 계산하는 열 (저장 파일의 열 이름과 같다)
BLOCK_MEASURE_COLUMNS = [
    "rv",
    "bv",
    "ret",
    "vol",
    "quote_volume",
    "n_trades",
    "taker_buy_base",
    "n_obs",
]


def load_one_minute_candles(config: dict[str, Any], project_root: Path) -> pd.DataFrame:
    """재계산에 필요한 달의 1분 캔들을 시각순으로 읽는다 (이미 받은 zip 을 그대로 쓴다)."""
    market_config = config["market"]
    seed_candle_time_utc, extended_end_exclusive_utc = get_required_candle_window(config)
    last_needed_candle_time_utc = extended_end_exclusive_utc - pd.Timedelta(
        minutes=market_config["kline_interval_minutes"]
    )
    file_manifest = download_monthly_kline_zips(
        config, project_root, seed_candle_time_utc, last_needed_candle_time_utc
    )
    one_minute_df, _ = load_one_minute_klines(file_manifest, market_config)
    return one_minute_df


def compute_block_numbers(
    open_time_utc: pd.Series, grid_start_utc: pd.Timestamp, block_minutes: int
) -> np.ndarray:
    """각 캔들이 격자 시작에서 몇 번째 블록에 드는지 구한다 (0 부터, 격자 앞의 캔들은 음수).

    (시각 − 격자 시작) 을 블록 길이로 나눈 몫이다. 내림 나눗셈이므로 블록은 [시작, 끝) 이다.
    """
    elapsed_since_grid_start = open_time_utc - grid_start_utc
    return (elapsed_since_grid_start // get_block_length(block_minutes)).to_numpy()


def compute_one_block_measures(
    one_min_log_returns: np.ndarray,
    volume: np.ndarray,
    quote_volume: np.ndarray,
    n_trades: np.ndarray,
    taker_buy_base: np.ndarray,
) -> dict[str, float]:
    """한 블록의 1분 값 배열에서 rv, bv, ret, vol 과 보관용 합계를 정의식대로 계산한다.

    더할 값이 하나도 없는 항목은 0 이 아니라 NaN 으로 둔다 (market_blocks 와 같은 규칙).
    """
    n_obs = len(one_min_log_returns)
    # 수익률이 없는 값(데이터 맨 첫 캔들)은 합에서 뺀다
    valid_returns = one_min_log_returns[~np.isnan(one_min_log_returns)]
    has_return = len(valid_returns) > 0
    has_adjacent_pair = len(valid_returns) > 1
    has_candle = n_obs > 0

    # rv = Σ r_j²
    realized_variance = float(np.sum(valid_returns**2)) if has_return else math.nan
    # bv = (π/2) · Σ_{j=2}^{n} |r_j|·|r_{j-1}|  (같은 블록 안에서 바로 이웃한 두 수익률의 곱)
    absolute_returns = np.abs(valid_returns)
    bipower_variation = (
        math.pi / 2 * float(np.sum(absolute_returns[1:] * absolute_returns[:-1]))
        if has_adjacent_pair
        else math.nan
    )
    # ret = Σ r_j
    block_return = float(np.sum(valid_returns)) if has_return else math.nan
    return {
        "rv": realized_variance,
        "bv": bipower_variation,
        "ret": block_return,
        # vol 과 보관용 값은 1분 값의 단순 합
        "vol": float(np.sum(volume)) if has_candle else math.nan,
        "quote_volume": float(np.sum(quote_volume)) if has_candle else math.nan,
        "n_trades": float(np.sum(n_trades)) if has_candle else math.nan,
        "taker_buy_base": float(np.sum(taker_buy_base)) if has_candle else math.nan,
        "n_obs": float(n_obs),
    }


def recompute_block_measures(one_minute_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """모든 블록의 값을 블록마다 따로 다시 계산한다.

    돌려주는 표의 행은 격자 순서(0 번이 표본 첫 블록)이고, 기간 끝 타깃을 다시 계산할 수 있게
    표본 끝에서 max(h) 블록만큼 더 길다.
    """
    market_config = config["market"]
    block_minutes = market_config["block_minutes"]
    period_bounds = get_period_bounds(config)
    _, extended_end_exclusive_utc = get_required_candle_window(config)
    n_extended_blocks = int(
        (extended_end_exclusive_utc - period_bounds.start_utc) // get_block_length(block_minutes)
    )

    # 1) 1분 로그수익률: 바로 앞에 관측된 캔들의 종가 대비 (데이터 맨 첫 캔들은 짝이 없어 NaN)
    log_close = np.log(one_minute_df["close"].to_numpy())
    one_min_log_returns = np.concatenate([[np.nan], np.diff(log_close)])

    # 2) 캔들마다 블록 번호를 매긴다. 캔들이 시각순이라 번호도 오름차순이므로,
    #    블록 b 의 캔들은 배열에서 이어진 한 구간 [첫 위치, 끝 위치) 를 차지한다.
    block_numbers = compute_block_numbers(
        one_minute_df["open_time_utc"], period_bounds.start_utc, block_minutes
    )
    wanted_block_numbers = np.arange(n_extended_blocks)
    first_positions = np.searchsorted(block_numbers, wanted_block_numbers, side="left")
    end_positions = np.searchsorted(block_numbers, wanted_block_numbers, side="right")

    volume = one_minute_df["volume"].to_numpy()
    quote_volume = one_minute_df["quote_asset_volume"].to_numpy()
    n_trades = one_minute_df["number_of_trades"].to_numpy()
    taker_buy_base = one_minute_df["taker_buy_base_asset_volume"].to_numpy()

    # 3) 블록을 하나씩 잘라 계산한다
    block_records = []
    for first_position, end_position in zip(first_positions, end_positions):
        block_slice = slice(first_position, end_position)
        block_records.append(
            compute_one_block_measures(
                one_min_log_returns[block_slice],
                volume[block_slice],
                quote_volume[block_slice],
                n_trades[block_slice],
                taker_buy_base[block_slice],
            )
        )
    return pd.DataFrame(block_records, columns=BLOCK_MEASURE_COLUMNS)


def log_of_positive(values: np.ndarray) -> np.ndarray:
    """양수에만 자연로그를 취한다. 0 이하와 결측은 NaN 으로 둔다."""
    log_values = np.full(values.shape, np.nan)
    is_positive = values > 0
    log_values[is_positive] = np.log(values[is_positive])
    return log_values


def recompute_logs_and_targets(
    extended_measure_df: pd.DataFrame, horizons: list[int], n_period_blocks: int
) -> pd.DataFrame:
    """다시 계산한 rv, bv 에서 log_rv, log_bv 와 타깃 y_h 를 만든다 (표본 기간의 블록만 돌려준다).

    y_h(t) = ln(rv_{t+1} + … + rv_{t+h}). 길이 h 의 창을 한 칸씩 밀어 합을 구한다.
    """
    extended_rv = extended_measure_df["rv"].to_numpy()
    recomputed_df = extended_measure_df.iloc[:n_period_blocks].copy()
    recomputed_df["log_rv"] = log_of_positive(recomputed_df["rv"].to_numpy())
    recomputed_df["log_bv"] = log_of_positive(recomputed_df["bv"].to_numpy())
    for horizon in horizons:
        # rv 를 한 칸 당긴 배열(= t+1 부터)에서 길이 h 의 창 합: t 번째 값이 rv_{t+1} + … + rv_{t+h}
        future_rv_sums = np.lib.stride_tricks.sliding_window_view(extended_rv[1:], horizon).sum(
            axis=1
        )
        recomputed_df[f"y_{horizon}"] = log_of_positive(future_rv_sums[:n_period_blocks])
    return recomputed_df


def compare_column(
    column_name: str, saved_values: pd.Series, recomputed_values: pd.Series, tolerance: float
) -> dict[str, Any]:
    """한 열의 저장값과 재계산값을 대조한다.

    두 계산은 더하는 순서가 달라 마지막 자리에서 어긋날 수 있다. 그래서 가장 큰 차이를
    그 열의 대표 크기(저장값 절댓값의 중앙값)로 나눈 값이 허용 오차 이하인지로 판정한다.
    한쪽만 결측인 블록이 있으면 통과시키지 않는다.
    """
    saved_array = saved_values.to_numpy(dtype="float64", na_value=np.nan)
    recomputed_array = recomputed_values.to_numpy(dtype="float64", na_value=np.nan)
    is_saved_missing = np.isnan(saved_array)
    is_recomputed_missing = np.isnan(recomputed_array)
    n_missing_mismatch = int((is_saved_missing != is_recomputed_missing).sum())
    is_comparable = ~is_saved_missing & ~is_recomputed_missing

    if is_comparable.any():
        max_abs_difference = float(
            np.max(np.abs(saved_array[is_comparable] - recomputed_array[is_comparable]))
        )
        typical_magnitude = float(np.median(np.abs(saved_array[is_comparable])))
    else:
        max_abs_difference = 0.0
        typical_magnitude = 0.0
    # 대표 크기가 0 인 열은 비율을 낼 수 없으므로 차이가 정확히 0 일 때만 통과시킨다
    if typical_magnitude > 0:
        max_scaled_difference = max_abs_difference / typical_magnitude
        is_close_enough = max_scaled_difference <= tolerance
    else:
        max_scaled_difference = None
        is_close_enough = max_abs_difference == 0.0
    return {
        "column": column_name,
        "n_compared": int(is_comparable.sum()),
        "n_missing_mismatch": n_missing_mismatch,
        "typical_magnitude": typical_magnitude,
        "max_abs_difference": max_abs_difference,
        "max_scaled_difference": max_scaled_difference,
        "is_within_tolerance": bool(is_close_enough and n_missing_mismatch == 0),
    }


def run_market_recheck(
    market_block_df: pd.DataFrame, config: dict[str, Any], project_root: Path
) -> dict[str, Any]:
    """저장된 시장 블록의 모든 수치 열을 원본 1분 캔들에서 다시 계산해 대조하고 요약을 돌려준다."""
    market_config = config["market"]
    horizons = list(market_config["horizons"])
    period_bounds = get_period_bounds(config)
    tolerance = config["validation"]["market_recheck_relative_tolerance"]

    # 1) 원본에서 다시 계산한다
    one_minute_df = load_one_minute_candles(config, project_root)
    extended_measure_df = recompute_block_measures(one_minute_df, config)
    recomputed_df = recompute_logs_and_targets(extended_measure_df, horizons, len(market_block_df))

    # 2) 저장 파일의 행이 격자 순서 그대로인지 본다 (행 번호로 맞대어 비교하기 때문이다)
    saved_block_numbers = compute_block_numbers(
        market_block_df["block_start_utc"], period_bounds.start_utc, market_config["block_minutes"]
    )
    is_grid_aligned = bool(
        len(recomputed_df) == len(market_block_df)
        and (saved_block_numbers == np.arange(len(market_block_df))).all()
    )

    # 3) 열마다 대조한다
    compared_columns = [
        *BLOCK_MEASURE_COLUMNS,
        "log_rv",
        "log_bv",
        *[f"y_{horizon}" for horizon in horizons],
    ]
    missing_columns = [name for name in compared_columns if name not in market_block_df.columns]
    column_results = [
        compare_column(
            column_name,
            market_block_df[column_name].reset_index(drop=True),
            recomputed_df[column_name].reset_index(drop=True),
            tolerance,
        )
        for column_name in compared_columns
        if column_name not in missing_columns and is_grid_aligned
    ]
    is_all_matched = (
        is_grid_aligned
        and not missing_columns
        and all(column_result["is_within_tolerance"] for column_result in column_results)
    )
    return {
        "tolerance": tolerance,
        "n_blocks": int(len(market_block_df)),
        "n_one_minute_candles_read": int(len(one_minute_df)),
        "is_grid_aligned": is_grid_aligned,
        "missing_columns": missing_columns,
        "columns": column_results,
        "is_all_matched": bool(is_all_matched),
    }
