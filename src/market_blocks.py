"""1분 캔들에서 블록(예: 30분)별 RV, BV, RET, VOL 과 다중 시평 타깃을 만드는 모듈."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import get_period_bounds, resolve_project_path
from src.file_download import compute_sha256
from src.market_download import download_monthly_kline_zips
from src.market_loader import find_missing_minutes, load_one_minute_klines
from src.time_blocks import assign_block_start, build_block_grid, get_block_length

logger = logging.getLogger(__name__)

# 이중멱 변동(BV) 추정량의 상수 π/2 (= μ1^-2, μ1 = E|Z| = sqrt(2/π)). 설정값이 아니라 수식의 일부다.
BIPOWER_SCALE = math.pi / 2
TIMESTAMP_TEXT_FORMAT = "%Y-%m-%d %H:%M"


def get_required_candle_window(config: dict[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """계산에 필요한 1분 캔들 구간을 (첫 캔들 시각, 끝 시각(포함하지 않음)) 으로 돌려준다.

    첫 수익률에는 표본 시작 직전 캔들의 종가가, 기간 끝 타깃에는 끝 이후 max(h) 블록이 필요하다.
    """
    market_config = config["market"]
    period_bounds = get_period_bounds(config)
    # 표본 시작 바로 앞의 캔들 (첫 분의 수익률을 내는 데 쓴다)
    seed_candle_time_utc = period_bounds.start_utc - pd.Timedelta(
        minutes=market_config["kline_interval_minutes"]
    )
    # 표본 끝에서 가장 긴 시평만큼 더 간 시각 (기간 끝 타깃에 쓴다)
    extended_end_exclusive_utc = period_bounds.end_exclusive_utc + max(
        market_config["horizons"]
    ) * get_block_length(market_config["block_minutes"])
    return seed_candle_time_utc, extended_end_exclusive_utc


def add_one_minute_log_return(one_minute_df: pd.DataFrame) -> pd.DataFrame:
    """1분 로그수익률 r_j = log(close_j) - log(close_{j-1}) 열을 추가한다.

    블록 경계와 상관없이, 관측된 바로 앞 캔들과 연속으로 차분한다.
    빠진 분이 있으면 그 공백을 건너뛴 수익률이 다음 캔들에 붙는다 (가공하지 않음).
    """
    result_df = one_minute_df.copy()
    # 로그 종가의 1계 차분 = 1분 로그수익률
    result_df["one_min_log_return"] = np.log(result_df["close"]).diff()
    # 바로 앞 관측 캔들과의 간격(분). 캔들 주기보다 크면 공백을 건너뛴 수익률이다.
    result_df["minutes_since_previous_candle"] = (
        result_df["open_time_utc"].diff().dt.total_seconds() / 60
    )
    return result_df


def aggregate_one_minute_to_blocks(
    one_minute_df: pd.DataFrame, block_minutes: int
) -> pd.DataFrame:
    """1분 캔들을 블록으로 묶어 rv, bv, ret, vol 과 보관용 합계를 계산한다.

    캔들은 시작 시각(open_time) 기준으로 블록에 배정한다. open_time 이 hh:29 인 캔들의
    종가는 hh:30 직전 가격이므로, 블록 [hh:00, hh:30) 의 수익률 30개가 그 30분을 정확히 덮는다.
    """
    working_df = one_minute_df.copy()
    working_df["block_start_utc"] = assign_block_start(
        working_df["open_time_utc"], block_minutes
    )

    # rv 용: 수익률 제곱
    working_df["squared_return"] = working_df["one_min_log_return"] ** 2
    # bv 용: |r_j| * |r_{j-1}|. 같은 블록 안의 인접 쌍만 쓰도록 블록 안에서만 한 칸 민다
    # (블록의 첫 수익률은 짝이 없어 NaN 이 되고 합계에서 빠진다 → j = 2..n).
    working_df["abs_return"] = working_df["one_min_log_return"].abs()
    working_df["previous_abs_return_in_block"] = working_df.groupby("block_start_utc")[
        "abs_return"
    ].shift(1)
    working_df["adjacent_abs_return_product"] = (
        working_df["abs_return"] * working_df["previous_abs_return_in_block"]
    )

    grouped = working_df.groupby("block_start_utc", sort=True)
    # min_count=1: 더할 값이 하나도 없으면 0 이 아니라 NaN 으로 둔다
    block_df = pd.DataFrame(
        {
            # rv = Σ r_j²
            "rv": grouped["squared_return"].sum(min_count=1),
            # bv = (π/2) · Σ_{j=2}^{n} |r_j|·|r_{j-1}|
            "bv": BIPOWER_SCALE * grouped["adjacent_abs_return_product"].sum(min_count=1),
            # ret = Σ r_j
            "ret": grouped["one_min_log_return"].sum(min_count=1),
            # vol = 1분 거래량(base, BTC 기준)의 합
            "vol": grouped["volume"].sum(min_count=1),
            # 보관용: quote 거래대금 합, 체결 수 합, taker 매수 base 거래량 합
            "quote_volume": grouped["quote_asset_volume"].sum(min_count=1),
            "n_trades": grouped["number_of_trades"].sum(min_count=1),
            "taker_buy_base": grouped["taker_buy_base_asset_volume"].sum(min_count=1),
            # 블록 안의 1분 관측 수
            "n_obs": grouped["open_time_utc"].count(),
        }
    )
    return block_df


def reindex_to_block_grid(
    block_df: pd.DataFrame, block_grid: pd.DatetimeIndex
) -> pd.DataFrame:
    """블록 격자 전체에 맞춰 행을 채운다 (관측이 없는 블록도 n_obs=0 행으로 남긴다)."""
    grid_df = block_df.reindex(block_grid)
    # 관측이 하나도 없는 블록: 관측 수는 0, 나머지 값은 모르므로 NaN 그대로 둔다
    grid_df["n_obs"] = grid_df["n_obs"].fillna(0).astype("int64")
    # 체결 수는 정수지만 빈 블록의 결측을 표현할 수 있게 nullable 정수로 둔다
    grid_df["n_trades"] = grid_df["n_trades"].astype("Int64")
    return grid_df


def safe_log(values: pd.Series) -> pd.Series:
    """양수에만 자연로그를 취한다. 0 이하와 결측은 NaN 으로 둔다 (−inf 를 만들지 않는다)."""
    positive_values = values.where(values > 0)
    return np.log(positive_values)


def add_log_measures(block_df: pd.DataFrame) -> pd.DataFrame:
    """log_rv, log_bv 열을 추가한다 (rv, bv 원래 값은 바꾸지 않는다)."""
    result_df = block_df.copy()
    result_df["log_rv"] = safe_log(result_df["rv"])
    result_df["log_bv"] = safe_log(result_df["bv"])
    return result_df


def add_multi_horizon_targets(
    block_df: pd.DataFrame, horizons: list[int]
) -> pd.DataFrame:
    """다중 시평 타깃 y_h(t) = log(Σ_{k=1}^{h} rv_{t+k}) 열을 추가한다.

    행 t 의 y_h 는 t 다음 블록부터 h 개 블록의 누적 RV 다. 필요한 블록 중 하나라도
    없거나 결측이면 NaN 이 된다.
    """
    result_df = block_df.copy()
    for horizon in horizons:
        # t+1, t+2, ..., t+h 블록의 rv 를 차례로 더한다 (shift(-k) = k 블록 뒤의 값)
        cumulative_future_rv = result_df["rv"].shift(-1)
        for blocks_ahead in range(2, horizon + 1):
            cumulative_future_rv = cumulative_future_rv + result_df["rv"].shift(-blocks_ahead)
        result_df[f"y_{horizon}"] = safe_log(cumulative_future_rv)
    return result_df


def add_post_period_flags(
    block_df: pd.DataFrame,
    period_end_exclusive_utc: pd.Timestamp,
    horizons: list[int],
    block_minutes: int,
) -> pd.DataFrame:
    """타깃 계산에 표본 기간 밖(끝 이후) 데이터를 쓴 행을 표시하는 열을 추가한다.

    - target_uses_post_period: y_h 중 하나라도 기간 밖 블록의 rv 를 썼으면 True
    - post_period_min_horizon: 기간 밖 데이터를 쓰기 시작하는 가장 짧은 시평 h
      (이 값 이상의 시평은 모두 기간 밖 데이터를 쓴다. 해당 없으면 <NA>)
    """
    result_df = block_df.copy()
    block_length = get_block_length(block_minutes)
    block_start_utc = result_df.index.to_series()

    # 이 행 뒤에 기간 안에 남아 있는 블록 수 (마지막 행은 0)
    blocks_remaining_in_period = (
        (period_end_exclusive_utc - block_start_utc) // block_length - 1
    ).astype("int64")
    # y_h 는 t+h 블록까지 쓰므로, h 가 남은 블록 수보다 크면 기간 밖 데이터를 쓴다
    min_horizon_using_post_period = blocks_remaining_in_period + 1
    uses_post_period = min_horizon_using_post_period <= max(horizons)

    # 두 Series 는 result_df 와 같은 인덱스(블록 시작 시각)를 가지므로 그대로 붙인다.
    # 해당 없는 행은 결측이어야 하므로 nullable 정수(Int64)로 둔다.
    result_df["target_uses_post_period"] = uses_post_period
    result_df["post_period_min_horizon"] = min_horizon_using_post_period.where(
        uses_post_period
    ).astype("Int64")
    return result_df


def finalize_block_columns(
    block_df: pd.DataFrame,
    test_start_utc: pd.Timestamp,
    horizons: list[int],
    block_minutes: int,
) -> pd.DataFrame:
    """블록 종료 시각과 테스트 구간 표시를 붙이고 열 순서를 정리해 저장용 표를 만든다."""
    result_df = block_df.reset_index()
    result_df["block_end_utc"] = result_df["block_start_utc"] + get_block_length(block_minutes)
    result_df["is_test_period"] = result_df["block_start_utc"] >= test_start_utc

    target_columns = [f"y_{horizon}" for horizon in horizons]
    ordered_columns = [
        "block_start_utc",
        "block_end_utc",
        "rv",
        "bv",
        "ret",
        "vol",
        "quote_volume",
        "n_trades",
        "taker_buy_base",
        "n_obs",
        "log_rv",
        "log_bv",
        *target_columns,
        "target_uses_post_period",
        "post_period_min_horizon",
        "is_test_period",
    ]
    return result_df[ordered_columns]


def find_incomplete_blocks(
    block_df: pd.DataFrame,
    missing_minutes: pd.DatetimeIndex,
    expected_obs_per_block: int,
    block_minutes: int,
) -> list[dict[str, Any]]:
    """n_obs 가 기대 관측 수보다 적은 블록과 그 블록에서 빠진 분의 목록을 만든다."""
    # 빠진 분을 블록별로 모은다
    missing_minutes_series = pd.Series(missing_minutes)
    missing_block_starts = assign_block_start(missing_minutes_series, block_minutes)
    missing_minutes_by_block = missing_minutes_series.groupby(missing_block_starts).apply(
        lambda minutes: [minute.strftime(TIMESTAMP_TEXT_FORMAT) for minute in minutes]
    )

    incomplete_df = block_df[block_df["n_obs"] < expected_obs_per_block]
    incomplete_blocks = []
    for block_row in incomplete_df.itertuples(index=False):
        incomplete_blocks.append(
            {
                "block_start_utc": block_row.block_start_utc.strftime(TIMESTAMP_TEXT_FORMAT),
                "n_obs": int(block_row.n_obs),
                "is_test_period": bool(block_row.is_test_period),
                "missing_minutes_utc": missing_minutes_by_block.get(
                    block_row.block_start_utc, []
                ),
            }
        )
    return incomplete_blocks


def list_gap_spanning_returns(
    one_minute_df: pd.DataFrame, kline_interval_minutes: int
) -> list[dict[str, Any]]:
    """빠진 분을 건너뛰어 계산된 1분 수익률(간격이 캔들 주기보다 큰 것)의 목록을 만든다."""
    gap_df = one_minute_df[
        one_minute_df["minutes_since_previous_candle"] > kline_interval_minutes
    ]
    return [
        {
            "open_time_utc": gap_row.open_time_utc.strftime(TIMESTAMP_TEXT_FORMAT),
            "minutes_since_previous_candle": float(gap_row.minutes_since_previous_candle),
            "one_min_log_return": float(gap_row.one_min_log_return),
        }
        for gap_row in gap_df.itertuples(index=False)
    ]


def count_log_issues(block_df: pd.DataFrame, horizons: list[int]) -> dict[str, int]:
    """로그를 취할 수 없었던 값(0 또는 결측)의 개수를 열별로 센다."""
    issue_counts = {
        "rv_zero": int((block_df["rv"] == 0).sum()),
        "rv_missing": int(block_df["rv"].isna().sum()),
        "bv_zero": int((block_df["bv"] == 0).sum()),
        "bv_missing": int(block_df["bv"].isna().sum()),
        "log_rv_nan": int(block_df["log_rv"].isna().sum()),
        "log_bv_nan": int(block_df["log_bv"].isna().sum()),
    }
    for horizon in horizons:
        issue_counts[f"y_{horizon}_nan"] = int(block_df[f"y_{horizon}"].isna().sum())
    return issue_counts


def build_market_blocks(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """시장 단계 전체: 다운로드 → 1분 수익률 → 블록 집계 → 타깃 → parquet 저장.

    Returns:
        보고서용 요약 (파일 검증 결과, 빠진 분, 불완전 블록, 로그 불가 건수 등).
    """
    market_config = config["market"]
    period_bounds = get_period_bounds(config)
    block_minutes = market_config["block_minutes"]
    kline_interval_minutes = market_config["kline_interval_minutes"]
    horizons = list(market_config["horizons"])
    kline_interval_length = pd.Timedelta(minutes=kline_interval_minutes)
    expected_obs_per_block = block_minutes // kline_interval_minutes

    # 불완전 블록 처리 규칙은 연구자가 정하기 전까지 구현하지 않는다 (보고만 한다)
    if market_config["incomplete_block_policy"] is not None:
        raise NotImplementedError(
            "market.incomplete_block_policy 는 아직 null(보고만)만 지원합니다. "
            "처리 규칙을 정한 뒤 구현을 추가하세요."
        )

    # --- 필요한 1분 캔들 구간을 정한다 ---
    seed_candle_time_utc, extended_end_exclusive_utc = get_required_candle_window(config)
    last_needed_candle_time_utc = extended_end_exclusive_utc - kline_interval_length

    # --- 1) 다운로드와 체크섬 검증 ---
    file_manifest = download_monthly_kline_zips(
        config, project_root, seed_candle_time_utc, last_needed_candle_time_utc
    )

    # --- 2) 읽기와 UTC 변환 ---
    one_minute_df, timestamp_unit_by_file = load_one_minute_klines(
        file_manifest, market_config
    )

    # --- 3) 1분 로그수익률 (읽은 전체 구간에서 연속으로 계산한 뒤 필요한 구간만 자른다) ---
    one_minute_df = add_one_minute_log_return(one_minute_df)
    has_seed_candle = bool((one_minute_df["open_time_utc"] == seed_candle_time_utc).any())
    in_window = (one_minute_df["open_time_utc"] >= period_bounds.start_utc) & (
        one_minute_df["open_time_utc"] < extended_end_exclusive_utc
    )
    window_df = one_minute_df[in_window].reset_index(drop=True)

    # --- 빠진 분 찾기 (표본 기간과, 타깃에만 쓰는 기간 밖 구간을 나눠서) ---
    missing_minutes_in_period = find_missing_minutes(
        window_df,
        period_bounds.start_utc,
        period_bounds.end_exclusive_utc,
        kline_interval_minutes,
    )
    missing_minutes_post_period = find_missing_minutes(
        window_df,
        period_bounds.end_exclusive_utc,
        extended_end_exclusive_utc,
        kline_interval_minutes,
    )

    # --- 4) 블록 집계 (기간 끝 타깃을 위해 max(h) 블록만큼 더 긴 격자에서 계산) ---
    extended_block_grid = build_block_grid(
        period_bounds.start_utc, extended_end_exclusive_utc, block_minutes
    )
    extended_block_df = reindex_to_block_grid(
        aggregate_one_minute_to_blocks(window_df, block_minutes), extended_block_grid
    )
    extended_block_df = add_log_measures(extended_block_df)

    # --- 5) 다중 시평 타깃 (기간 끝 행은 기간 밖 블록의 rv 로 채운다) ---
    extended_block_df = add_multi_horizon_targets(extended_block_df, horizons)

    # 표본 기간의 블록만 남기고(격자 행 수는 그대로), 기간 밖 데이터를 쓴 행을 표시한다
    period_block_df = extended_block_df[
        extended_block_df.index < period_bounds.end_exclusive_utc
    ]
    period_block_df = add_post_period_flags(
        period_block_df, period_bounds.end_exclusive_utc, horizons, block_minutes
    )
    market_block_df = finalize_block_columns(
        period_block_df, period_bounds.test_start_utc, horizons, block_minutes
    )

    # --- 저장 ---
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / market_config["output_file"]
    market_block_df.to_parquet(output_path, index=False)
    logger.info("저장: %s (%d행)", output_path, len(market_block_df))

    # --- 6) 불완전 블록 보고용 목록 ---
    incomplete_blocks = find_incomplete_blocks(
        market_block_df, missing_minutes_in_period, expected_obs_per_block, block_minutes
    )
    period_minute_count = int(
        (window_df["open_time_utc"] < period_bounds.end_exclusive_utc).sum()
    )

    return {
        "symbol": market_config["symbol"],
        "market_type": market_config["market_type"],
        "output_file": str(output_path.relative_to(project_root)),
        "sha256": compute_sha256(output_path),
        # 결과 파일의 열 목록 (이름, 자료형, 결측이 아닌 값의 수)
        "columns": [
            {
                "name": column_name,
                "dtype": str(market_block_df[column_name].dtype),
                "n_non_null": int(market_block_df[column_name].notna().sum()),
            }
            for column_name in market_block_df.columns
        ],
        "file_manifest": [
            {key: value for key, value in file_record.items() if key != "file_path"}
            for file_record in file_manifest
        ],
        "timestamp_unit_by_file": timestamp_unit_by_file,
        "seed_candle_time_utc": seed_candle_time_utc.strftime(TIMESTAMP_TEXT_FORMAT),
        "has_seed_candle": has_seed_candle,
        "expected_obs_per_block": expected_obs_per_block,
        "n_one_minute_candles_in_period": period_minute_count,
        "n_one_minute_candles_expected": len(market_block_df) * expected_obs_per_block,
        "missing_minutes_in_period_utc": [
            minute.strftime(TIMESTAMP_TEXT_FORMAT) for minute in missing_minutes_in_period
        ],
        "missing_minutes_post_period_utc": [
            minute.strftime(TIMESTAMP_TEXT_FORMAT) for minute in missing_minutes_post_period
        ],
        "gap_spanning_returns": list_gap_spanning_returns(window_df, kline_interval_minutes),
        "n_blocks": len(market_block_df),
        "n_incomplete_blocks": len(incomplete_blocks),
        "incomplete_blocks": incomplete_blocks,
        "log_issue_counts": count_log_issues(market_block_df, horizons),
        "n_rows_target_uses_post_period": int(
            market_block_df["target_uses_post_period"].sum()
        ),
        "post_period_rows": [
            {
                "block_start_utc": row.block_start_utc.strftime(TIMESTAMP_TEXT_FORMAT),
                "post_period_min_horizon": int(row.post_period_min_horizon),
            }
            for row in market_block_df[market_block_df["target_uses_post_period"]].itertuples(
                index=False
            )
        ],
    }
