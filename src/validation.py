"""C. 검증: 블록 수 확인, 논문 Table 1 기술통계 비교, 입력 변수·타깃의 재계산 대조, Table 4 형식의 기사 수 분포 계산."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config_loader import get_period_bounds, resolve_project_path
from src.market_recheck import run_market_recheck

STATUS_VERIFIED = "검증 완료"
STATUS_NEEDS_REVIEW = "추가 검증 필요"
PERCENT = 100.0
# 구간 비율의 합이 100 인지 볼 때 허용하는 부동소수점 오차
PERCENT_SUM_TOLERANCE = 1e-9


def load_market_blocks(config: dict[str, Any], project_root: Path) -> pd.DataFrame:
    """저장된 시장 블록 parquet 을 읽는다."""
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    return pd.read_parquet(processed_dir / config["market"]["output_file"])


def validate_block_counts(
    market_block_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """전체 블록 수와 테스트 구간 블록 수가 기대값과 정확히 같은지 확인한다."""
    validation_config = config["validation"]
    period_bounds = get_period_bounds(config)

    # 테스트 구간 = 블록 시작 시각이 test_start 이후인 블록
    n_total_blocks = len(market_block_df)
    n_test_blocks = int(
        (market_block_df["block_start_utc"] >= period_bounds.test_start_utc).sum()
    )
    # 격자에 빠지거나 겹친 블록이 없는지도 함께 본다 (시작 시각이 유일하고 간격이 일정)
    block_start_differences = market_block_df["block_start_utc"].diff().dropna().unique()
    has_regular_grid = bool(
        market_block_df["block_start_utc"].is_unique and len(block_start_differences) == 1
    )

    is_total_matched = n_total_blocks == validation_config["expected_total_blocks"]
    is_test_matched = n_test_blocks == validation_config["expected_test_blocks"]
    return {
        "n_total_blocks": n_total_blocks,
        "expected_total_blocks": validation_config["expected_total_blocks"],
        "total_status": STATUS_VERIFIED
        if (is_total_matched and has_regular_grid)
        else STATUS_NEEDS_REVIEW,
        "n_test_blocks": n_test_blocks,
        "expected_test_blocks": validation_config["expected_test_blocks"],
        "test_status": STATUS_VERIFIED if is_test_matched else STATUS_NEEDS_REVIEW,
        "has_regular_grid": has_regular_grid,
    }


def compute_descriptive_statistics(values: pd.Series) -> dict[str, float]:
    """평균, 표준편차, 최솟값, 중앙값, 최댓값, 왜도, 초과첨도를 계산한다 (결측 제외).

    표준편차는 표본 표준편차(n-1), 왜도와 초과첨도는 pandas 기본인 표본 보정 추정량이다.
    초과첨도는 정규분포가 0 이 되는 정의다.
    """
    valid_values = values.dropna()
    return {
        "mean": float(valid_values.mean()),
        "std": float(valid_values.std()),
        "min": float(valid_values.min()),
        "median": float(valid_values.median()),
        "max": float(valid_values.max()),
        "skewness": float(valid_values.skew()),
        "excess_kurtosis": float(valid_values.kurt()),
    }


def compare_variable_with_paper(
    values: pd.Series,
    paper_values: list[float],
    statistic_names: list[str],
    validation_config: dict[str, Any],
) -> dict[str, Any]:
    """한 변수의 기술통계를 논문 값과 비교하고 허용 오차로 판정한다."""
    tolerance_by_statistic = validation_config["table_1_tolerance"]
    reference_only_statistics = set(validation_config["table_1_reference_only_statistics"])
    our_statistics = compute_descriptive_statistics(values)

    statistic_rows = []
    exceeded_statistics = []
    for statistic_name, paper_value in zip(statistic_names, paper_values):
        our_value = our_statistics[statistic_name]
        difference = our_value - paper_value
        if statistic_name in reference_only_statistics:
            # 최솟값·최댓값은 참고용이라 판정에 넣지 않는다
            judgement = "참고"
        elif abs(difference) <= tolerance_by_statistic[statistic_name]:
            judgement = "허용 오차 이내"
        else:
            judgement = "허용 오차 초과"
            exceeded_statistics.append(statistic_name)
        statistic_rows.append(
            {
                "statistic": statistic_name,
                "ours": our_value,
                "paper": paper_value,
                "difference": difference,
                "tolerance": tolerance_by_statistic.get(statistic_name),
                "judgement": judgement,
            }
        )

    return {
        "n_valid": int(values.notna().sum()),
        "n_missing": int(values.isna().sum()),
        "statistics": statistic_rows,
        "exceeded_statistics": exceeded_statistics,
        "status": STATUS_VERIFIED if not exceeded_statistics else STATUS_NEEDS_REVIEW,
    }


def compare_with_paper_table_1(
    market_block_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """log_rv 와 y_h 의 기술통계를 논문 Table 1 과 변수별로 비교한다."""
    paper_table_1 = config["paper_reference"]["table_1"]
    statistic_names = paper_table_1["statistics"]

    comparison_by_variable = {
        variable_name: compare_variable_with_paper(
            market_block_df[variable_name],
            paper_values,
            statistic_names,
            config["validation"],
        )
        for variable_name, paper_values in paper_table_1["values"].items()
    }
    is_all_verified = all(
        comparison["status"] == STATUS_VERIFIED
        for comparison in comparison_by_variable.values()
    )
    return {
        "statistic_names": statistic_names,
        "variables": comparison_by_variable,
        "status": STATUS_VERIFIED if is_all_verified else STATUS_NEEDS_REVIEW,
        # 허용 오차를 넘은 변수가 있을 때만 원인 후보를 함께 싣는다
        "mismatch_cause_candidates": []
        if is_all_verified
        else list(config["validation"]["table_1_mismatch_cause_candidates"]),
    }


def summarize_input_variables(
    market_block_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """입력 변수(rv, bv, ret, vol 등)의 기술통계와 bv·rv 의 관계를 요약한다.

    논문에 이 변수들의 기준값이 없으므로 판정은 하지 않고, 값이 그럴듯한지 볼 수 있게 싣기만 한다.
    """
    statistics_by_column = {
        column_name: {
            "n_valid": int(market_block_df[column_name].notna().sum()),
            "n_missing": int(market_block_df[column_name].isna().sum()),
            **compute_descriptive_statistics(market_block_df[column_name]),
        }
        for column_name in config["validation"]["input_summary_columns"]
    }
    # bv 는 점프에 덜 민감한 추정치라 대체로 rv 보다 조금 작고, 두 값은 함께 움직여야 한다
    bv_to_rv_ratio = market_block_df["bv"] / market_block_df["rv"]
    return {
        "statistics_by_column": statistics_by_column,
        "bv_to_rv": {
            "median_ratio": float(bv_to_rv_ratio.median()),
            "share_bv_below_rv_percent": float(
                (market_block_df["bv"] < market_block_df["rv"]).mean() * PERCENT
            ),
            "log_correlation": float(market_block_df["log_rv"].corr(market_block_df["log_bv"])),
        },
    }


def run_market_validation(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """시장 데이터 검증(블록 수, Table 1 비교, 입력 변수·타깃의 재계산 대조)을 실행하고 요약을 돌려준다."""
    market_block_df = load_market_blocks(config, project_root)
    # 저장된 값을 원본 1분 캔들에서 다른 방식으로 다시 계산해 대조한다
    definition_recheck = run_market_recheck(market_block_df, config, project_root)
    definition_recheck["status"] = (
        STATUS_VERIFIED if definition_recheck["is_all_matched"] else STATUS_NEEDS_REVIEW
    )
    return {
        "block_counts": validate_block_counts(market_block_df, config),
        "table_1": compare_with_paper_table_1(market_block_df, config),
        "definition_recheck": definition_recheck,
        "input_variables": summarize_input_variables(market_block_df, config),
    }


def compute_count_distribution(
    n_news_by_block: pd.Series, count_bins: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """블록당 기사 수를 논문 Table 4 의 구간(0, 1, …, 6-10, >=11)으로 나눠 블록 수와 비율(%)을 구한다."""
    n_blocks = len(n_news_by_block)
    distribution_rows = []
    for count_bin in count_bins:
        # max 가 null 이면 상한이 없는 구간이다
        is_in_bin = n_news_by_block >= count_bin["min"]
        if count_bin["max"] is not None:
            is_in_bin &= n_news_by_block <= count_bin["max"]
        n_blocks_in_bin = int(is_in_bin.sum())
        distribution_rows.append(
            {
                "label": count_bin["label"],
                "n_blocks": n_blocks_in_bin,
                "percent": n_blocks_in_bin / n_blocks * PERCENT,
            }
        )
    return distribution_rows


def summarize_news_count_sample(
    n_news_by_block: pd.Series, count_bins: list[dict[str, Any]]
) -> dict[str, Any]:
    """한 표본(전체 기간 또는 테스트 구간)의 블록당 기사 수 분포와 요약값을 만든다."""
    return {
        "n_blocks": int(len(n_news_by_block)),
        "n_articles": int(n_news_by_block.sum()),
        "mean_articles_per_block": float(n_news_by_block.mean()),
        "max_articles_per_block": int(n_news_by_block.max()),
        "distribution": compute_count_distribution(n_news_by_block, count_bins),
    }


def check_news_outputs_consistency(
    block_count_df: pd.DataFrame,
    all_article_df: pd.DataFrame,
    btc_article_df: pd.DataFrame,
    market_block_df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, bool]:
    """저장된 뉴스 결과 파일들이 서로, 그리고 시장 블록 격자와 맞물리는지 확인한다."""
    validation_config = config["validation"]
    test_start_utc = get_period_bounds(config).test_start_utc
    # 기사 파일에서 블록별 기사 수를 다시 세어 블록 수 파일과 비교한다 (독립 재계산)
    recounted_all = (
        all_article_df["block_start_utc"]
        .value_counts()
        .reindex(block_count_df["block_start_utc"], fill_value=0)
    )
    recounted_btc = (
        btc_article_df["block_start_utc"]
        .value_counts()
        .reindex(block_count_df["block_start_utc"], fill_value=0)
    )

    def is_inside_own_block(article_df: pd.DataFrame) -> bool:
        """모든 기사의 발행 시각이 자기 블록의 [시작, 종료) 안에 있는지 본다."""
        return bool(
            (
                (article_df["published_at_utc"] >= article_df["block_start_utc"])
                & (article_df["published_at_utc"] < article_df["block_end_utc"])
            ).all()
        )

    return {
        "전체 블록 수가 기대값과 같다": len(block_count_df) == validation_config["expected_total_blocks"],
        "테스트 구간 블록 수가 기대값과 같다": int(
            (block_count_df["block_start_utc"] >= test_start_utc).sum()
        )
        == validation_config["expected_test_blocks"],
        "블록 격자가 시장 데이터의 격자와 같다": block_count_df["block_start_utc"].equals(
            market_block_df["block_start_utc"]
        ),
        "블록별 전체 기사 수의 합이 전체 기사 파일의 행 수와 같다": int(block_count_df["n_news_all"].sum())
        == len(all_article_df),
        "블록별 BTC 기사 수의 합이 BTC 기사 파일의 행 수와 같다": int(block_count_df["n_news_btc"].sum())
        == len(btc_article_df),
        "기사 파일에서 다시 센 블록별 전체 기사 수가 같다": bool(
            (recounted_all.to_numpy() == block_count_df["n_news_all"].to_numpy()).all()
        ),
        "기사 파일에서 다시 센 블록별 BTC 기사 수가 같다": bool(
            (recounted_btc.to_numpy() == block_count_df["n_news_btc"].to_numpy()).all()
        ),
        "모든 블록에서 BTC 기사 수가 전체 기사 수 이하다": bool(
            (block_count_df["n_news_btc"] <= block_count_df["n_news_all"]).all()
        ),
        "BTC 기사가 모두 전체 기사에 들어 있다": bool(
            btc_article_df["news_id"].isin(all_article_df["news_id"]).all()
        ),
        "기사 id 가 겹치지 않는다": bool(all_article_df["news_id"].is_unique),
        "전체 기사의 발행 시각이 자기 블록 안에 있다 (블록 종료 이후 발행 기사 없음)": is_inside_own_block(
            all_article_df
        ),
        "BTC 기사의 발행 시각이 자기 블록 안에 있다 (블록 종료 이후 발행 기사 없음)": is_inside_own_block(
            btc_article_df
        ),
    }


def run_news_validation(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """뉴스 검증: 결과 파일의 계산 일관성 확인과 Table 4 형식의 블록당 기사 수 분포.

    논문 Table 4 는 CryptoPanic 과 Bitget 을 합친 표본이라 값이 같을 수 없다.
    그래서 논문 값과의 차이로 판정하지 않고, 계산이 서로 맞물리는지로만 판정한다.
    """
    news_config = config["news"]
    count_bins = config["validation"]["news_count_bins"]
    processed_dir = resolve_project_path(project_root, config["paths"]["processed_dir"])
    block_count_df = pd.read_parquet(processed_dir / news_config["output_file_block_counts"])
    all_article_df = pd.read_parquet(processed_dir / news_config["output_file_all"])
    btc_article_df = pd.read_parquet(processed_dir / news_config["output_file_btc"])

    # 1) 계산 일관성
    consistency_checks = check_news_outputs_consistency(
        block_count_df, all_article_df, btc_article_df, load_market_blocks(config, project_root), config
    )

    # 2) 버전 (a)·(b) × 전체 기간·테스트 구간의 분포
    is_test_block = block_count_df["is_test_period"]
    samples = {
        "btc_full": summarize_news_count_sample(block_count_df["n_news_btc"], count_bins),
        "btc_test": summarize_news_count_sample(block_count_df.loc[is_test_block, "n_news_btc"], count_bins),
        "all_full": summarize_news_count_sample(block_count_df["n_news_all"], count_bins),
        "all_test": summarize_news_count_sample(block_count_df.loc[is_test_block, "n_news_all"], count_bins),
    }
    # 비율의 합이 100 인지도 일관성 항목으로 본다
    consistency_checks["모든 표본에서 구간 비율의 합이 100% 다"] = all(
        abs(sum(row["percent"] for row in sample["distribution"]) - PERCENT) < PERCENT_SUM_TOLERANCE
        for sample in samples.values()
    )

    # 3) 논문 값과의 차이 (참고용, 판정에는 쓰지 않는다): 전체 기간 표본의 구간별 차이 중 가장 큰 것
    paper_percent = config["paper_reference"]["table_4"]["full_sample_percent"]
    max_abs_difference_from_paper = {
        sample_key: max(
            abs(row["percent"] - paper_percent[row["label"]])
            for row in samples[sample_key]["distribution"]
        )
        for sample_key in ("btc_full", "all_full")
    }

    is_all_consistent = all(consistency_checks.values())
    return {
        "consistency_checks": consistency_checks,
        "max_abs_difference_from_paper_percent_points": max_abs_difference_from_paper,
        "status": STATUS_VERIFIED if is_all_consistent else STATUS_NEEDS_REVIEW,
        "bin_labels": [count_bin["label"] for count_bin in count_bins],
        "samples": samples,
        "paper_full_sample_percent": config["paper_reference"]["table_4"]["full_sample_percent"],
        "paper_n_articles_total": config["paper_reference"]["table_4"]["n_articles_total"],
        "paper_sources": config["paper_reference"]["table_4"]["sources"],
    }
