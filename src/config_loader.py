"""config.yaml 을 읽고, 여러 단계가 함께 쓰는 파생값(기간·경로)을 만드는 모듈."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


@dataclass(frozen=True)
class PeriodBounds:
    """표본 기간의 경계 시각(UTC)을 담는 묶음."""

    start_utc: pd.Timestamp
    end_exclusive_utc: pd.Timestamp
    test_start_utc: pd.Timestamp


def load_config(config_path: Path) -> dict[str, Any]:
    """config.yaml 을 읽어 dict 로 돌려준다."""
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"설정 파일의 최상위가 매핑이 아닙니다: {config_path}")
    return config


def parse_utc_timestamp(timestamp_text: str) -> pd.Timestamp:
    """설정 파일의 시각 문자열을 UTC 시간대가 붙은 Timestamp 로 바꾼다."""
    return pd.Timestamp(timestamp_text, tz="UTC")


def get_period_bounds(config: dict[str, Any]) -> PeriodBounds:
    """설정에서 표본 시작·끝·테스트 시작 시각을 읽어 PeriodBounds 로 돌려준다."""
    period_config = config["period"]
    period_bounds = PeriodBounds(
        start_utc=parse_utc_timestamp(period_config["start_utc"]),
        end_exclusive_utc=parse_utc_timestamp(period_config["end_exclusive_utc"]),
        test_start_utc=parse_utc_timestamp(period_config["test_start_utc"]),
    )
    # 경계의 순서가 뒤집혀 있으면 이후 계산이 조용히 틀어지므로 여기서 막는다
    if not (
        period_bounds.start_utc
        < period_bounds.test_start_utc
        < period_bounds.end_exclusive_utc
    ):
        raise ValueError("period 설정은 start < test_start < end_exclusive 순서여야 합니다.")
    return period_bounds


def resolve_project_path(project_root: Path, relative_path: str) -> Path:
    """프로젝트 루트 기준 상대 경로를 절대 경로로 바꾼다."""
    return (project_root / relative_path).resolve()


def get_stage_summary_path(
    config: dict[str, Any], project_root: Path, stage_name: str
) -> Path:
    """단계별 요약(JSON)을 저장할 경로를 돌려준다."""
    interim_dir = resolve_project_path(project_root, config["paths"]["interim_dir"])
    return interim_dir / "stage_summaries" / f"{stage_name}.json"


def write_stage_summary(
    config: dict[str, Any],
    project_root: Path,
    stage_name: str,
    stage_summary: dict[str, Any],
) -> Path:
    """단계 요약을 JSON 으로 저장한다 (보고서 단계가 이 파일들을 읽어 조립한다)."""
    summary_path = get_stage_summary_path(config, project_root, stage_name)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(stage_summary, summary_file, ensure_ascii=False, indent=2)
        summary_file.write("\n")
    return summary_path


def read_stage_summary(
    config: dict[str, Any], project_root: Path, stage_name: str
) -> dict[str, Any] | None:
    """저장된 단계 요약을 읽는다. 아직 그 단계를 실행하지 않았으면 None."""
    summary_path = get_stage_summary_path(config, project_root, stage_name)
    if not summary_path.exists():
        return None
    with open(summary_path, "r", encoding="utf-8") as summary_file:
        return json.load(summary_file)
