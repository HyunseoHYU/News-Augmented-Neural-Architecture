"""Binance 공개 데이터에서 월별 1분 캔들 zip 을 내려받고 체크섬으로 검증하는 모듈."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config_loader import resolve_project_path
from src.file_download import compute_sha256, download_to_path

logger = logging.getLogger(__name__)


def list_required_year_months(
    first_needed_utc: pd.Timestamp, last_needed_utc: pd.Timestamp
) -> list[str]:
    """first_needed ~ last_needed 구간의 캔들이 들어 있는 월(YYYY-MM) 목록을 만든다."""
    month_periods = pd.period_range(
        start=first_needed_utc.tz_localize(None),
        end=last_needed_utc.tz_localize(None),
        freq="M",
    )
    return [str(month_period) for month_period in month_periods]


def get_raw_market_dir(config: dict[str, Any], project_root: Path) -> Path:
    """시장 원본 zip 을 두는 폴더(거래소/상품/심볼/주기)를 돌려준다."""
    market_config = config["market"]
    raw_dir = resolve_project_path(project_root, config["paths"]["raw_dir"])
    return (
        raw_dir
        / market_config["exchange"]
        / market_config["market_type"]
        / market_config["symbol"]
        / market_config["kline_interval"]
    )


def build_kline_zip_url(market_config: dict[str, Any], year_month: str) -> str:
    """한 달치 캔들 zip 의 주소를 설정의 url_template 으로 만든다."""
    return market_config["url_template"].format(
        market_type=market_config["market_type"],
        symbol=market_config["symbol"],
        kline_interval=market_config["kline_interval"],
        year_month=year_month,
    )


def parse_checksum_file(checksum_path: Path, target_file_name: str) -> str:
    """.CHECKSUM 파일("<sha256>  <파일명>")에서 target_file_name 의 SHA-256 을 읽는다."""
    with open(checksum_path, "r", encoding="utf-8") as checksum_file:
        for line in checksum_file:
            line_parts = line.split()
            if len(line_parts) == 2 and line_parts[1].lstrip("*") == target_file_name:
                return line_parts[0].lower()
    raise ValueError(
        f"체크섬 파일에서 {target_file_name} 항목을 찾지 못했습니다: {checksum_path}"
    )


def ensure_checksum_file(
    checksum_url: str, checksum_path: Path, market_config: dict[str, Any]
) -> bool:
    """.CHECKSUM 파일이 없으면 내려받는다. 서버에도 없으면 False 를 돌려준다."""
    if checksum_path.exists():
        return True
    return download_to_path(
        url=checksum_url,
        destination_path=checksum_path,
        timeout_seconds=market_config["request_timeout_seconds"],
        max_retries=market_config["download_max_retries"],
        allow_missing=True,
    )


def ensure_monthly_kline_zip(
    year_month: str, market_config: dict[str, Any], raw_market_dir: Path
) -> dict[str, Any]:
    """한 달치 zip 을 준비하고(없을 때만 다운로드) 체크섬 검증 결과를 돌려준다.

    이미 받은 파일은 다시 받지 않는다. 받은 파일이 체크섬과 다르면 원본을 고치지 않고
    오류를 낸다 (data/raw 는 수정 금지이므로 사람이 확인해야 한다).
    """
    zip_url = build_kline_zip_url(market_config, year_month)
    zip_file_name = zip_url.rsplit("/", 1)[-1]
    zip_path = raw_market_dir / zip_file_name
    checksum_path = raw_market_dir / (zip_file_name + market_config["checksum_suffix"])

    # 1) 체크섬 파일을 먼저 준비한다 (없으면 "검증 불가"로 기록하고 진행)
    has_checksum = ensure_checksum_file(
        zip_url + market_config["checksum_suffix"], checksum_path, market_config
    )

    # 2) zip 이 없을 때만 내려받는다
    if zip_path.exists():
        logger.info("이미 있음, 건너뜀: %s", zip_file_name)
    else:
        logger.info("다운로드: %s", zip_url)
        download_to_path(
            url=zip_url,
            destination_path=zip_path,
            timeout_seconds=market_config["request_timeout_seconds"],
            max_retries=market_config["download_max_retries"],
        )

    # 3) SHA-256 을 계산해 체크섬 파일과 비교한다
    actual_sha256 = compute_sha256(zip_path)
    if has_checksum:
        expected_sha256 = parse_checksum_file(checksum_path, zip_file_name)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"체크섬 불일치: {zip_path}\n"
                f"  기대값 {expected_sha256}\n  실제값 {actual_sha256}\n"
                "파일을 직접 확인한 뒤 지우고 다시 실행하세요 (원본은 자동으로 고치지 않습니다)."
            )
        checksum_status = "verified"
    else:
        checksum_status = "unavailable"

    return {
        "year_month": year_month,
        "file_name": zip_file_name,
        "file_path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "sha256": actual_sha256,
        "checksum_status": checksum_status,
    }


def download_monthly_kline_zips(
    config: dict[str, Any],
    project_root: Path,
    first_needed_utc: pd.Timestamp,
    last_needed_utc: pd.Timestamp,
) -> list[dict[str, Any]]:
    """필요한 구간을 덮는 모든 월별 zip 을 준비하고 파일별 검증 결과 목록을 돌려준다."""
    market_config = config["market"]
    raw_market_dir = get_raw_market_dir(config, project_root)
    raw_market_dir.mkdir(parents=True, exist_ok=True)

    year_months = list_required_year_months(first_needed_utc, last_needed_utc)
    return [
        ensure_monthly_kline_zip(year_month, market_config, raw_market_dir)
        for year_month in year_months
    ]
