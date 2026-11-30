"""단계별 요약(JSON)을 모아 reports/data_report.md 를 만드는 모듈.

보고서의 숫자는 모두 단계 요약에서 읽는다. 아직 실행하지 않은 단계는 "아직 하지 않음"으로 적는다.
실행 시각 같은 값은 넣지 않으므로, 같은 입력이면 같은 보고서가 나온다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config_loader import get_stage_summary_path, resolve_project_path

REPORT_FILE_NAME = "data_report.md"
STATISTIC_LABELS = {
    "mean": "평균",
    "std": "표준편차",
    "min": "최솟값",
    "median": "중앙값",
    "max": "최댓값",
    "skewness": "왜도",
    "excess_kurtosis": "초과첨도",
}
VERDICT_UTC = "UTC 로 판단"
VERDICT_ON_HOLD = "판단 보류"
VERDICT_UNVERIFIABLE = "확인 불가"
OUTCOME_MATCH = "일치"
OUTCOME_MISMATCH = "불일치"
OUTCOME_UNVERIFIABLE = "확인 불가"
HOURS_PER_DAY = 24
PERCENT = 100.0
# 기사당 코인 수 분포를 보고서에 적을 때, 이 값 이상은 한 줄로 묶는다
COIN_COUNT_GROUP_FROM = 5
# 원문 대조 예시로 보고서 본문에 싣는 건수
N_EXAMPLE_ROWS = 6
# 임베딩: 설정값 → 보고서에 적는 설명
POOLING_LABELS = {
    "mean_over_non_padding_tokens": "마지막 은닉층에서 attention_mask 로 패딩을 뺀 토큰 평균",
    "builtin": "모델에 내장된 방식 (첫 토큰)",
}
LOADER_LABELS = {
    "transformers": "AutoModel (분류 헤드를 뺀 base 모델)",
    "sentence_transformers": "SentenceTransformer",
}
MEDIAN_QUANTILE = 0.5


def read_optional_stage_summary(
    config: dict[str, Any], project_root: Path, stage_name: str
) -> dict[str, Any] | None:
    """단계 요약을 읽는다. 아직 그 단계를 실행하지 않아 파일이 없으면 None."""
    summary_path = get_stage_summary_path(config, project_root, stage_name)
    if not summary_path.exists():
        return None
    return json.loads(summary_path.read_text(encoding="utf-8"))


def format_count(value: int) -> str:
    """정수를 천 단위 쉼표와 함께 적는다."""
    return f"{value:,}"


def format_markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    """머리글과 행 목록으로 마크다운 표의 줄들을 만든다."""
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    table_lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return table_lines


def judge_timezone_evidence(probe_summary: dict[str, Any], verdict_config: dict[str, Any]) -> str:
    """원문 대조 집계를 설정의 기준에 대어 시간대 판정 문구를 정한다.

    확인 가능한 표본이 기준보다 적으면 "확인 불가",
    일치 비율이 기준 이상이고 조사한 모든 달·모든 수집 경로에서 일치 건이 있으면 "UTC 로 판단",
    그 밖에는 "판단 보류" 다.
    """
    n_verifiable = probe_summary["n_verifiable"]
    if n_verifiable < verdict_config["min_verifiable_articles"]:
        return VERDICT_UNVERIFIABLE
    match_share = probe_summary["n_match"] / n_verifiable
    has_match_in_every_month = all(
        counts.get(OUTCOME_MATCH, 0) > 0 for counts in probe_summary["outcome_by_month"].values()
    )
    has_match_in_every_flag = all(
        counts.get(OUTCOME_MATCH, 0) > 0
        for counts in probe_summary["outcome_by_acquisition_flag"].values()
    )
    if (
        match_share >= verdict_config["min_match_share"]
        and has_match_in_every_month
        and has_match_in_every_flag
    ):
        return VERDICT_UTC
    return VERDICT_ON_HOLD


def build_status_section(
    config: dict[str, Any], summaries: dict[str, dict[str, Any] | None]
) -> list[str]:
    """보고서 맨 앞: 어디까지 진행했고 무엇을 기다리는지 적는다."""
    news_config = config["news"]
    lines = ["## 1. 현재 상태", ""]
    stage_rows = [
        ["A. 시장 데이터 (다운로드 → 30분 블록 → 타깃)", "완료" if summaries["market"] else "아직 하지 않음"],
        ["C. 검증 — 블록 수, Table 1, 입력 변수·타깃의 재계산 대조", "완료" if summaries["market_validation"] else "아직 하지 않음"],
        ["B-1. 뉴스 원본 조사와 시간대 근거 수집", "완료" if summaries["news_inspect"] else "아직 하지 않음"],
        ["B-2. 뉴스 변환·필터·중복 제거·블록 배정", "완료" if summaries["news_process"] else "아직 하지 않음"],
        ["C. 검증 — 블록당 기사 수 분포 (Table 4 형식)", "완료" if summaries["news_validation"] else "아직 하지 않음"],
    ]
    embedding_summary = summaries["embedding"]
    for encoder_name, encoder_config in config["embedding"]["encoders"].items():
        encoder_summary = embedding_summary["encoders"].get(encoder_name) if embedding_summary else None
        if encoder_summary and encoder_summary["is_run"]:
            encoder_state = f"완료 (임베딩 검증: {encoder_summary['validation']['status']})"
        else:
            encoder_state = "아직 하지 않음"
        stage_rows.append([f"D. 뉴스 임베딩 — {encoder_config['display_name']}", encoder_state])
    lines.extend(format_markdown_table(["단계", "상태"], stage_rows))
    lines.append("")
    if news_config["published_at_timezone"] is None:
        lines.append(
            "**정지 지점:** `config.yaml` 의 `news.published_at_timezone` 이 비어 있다. "
            "연구자가 5절의 시간대 근거를 확인하고 값을 정하기 전에는 B-2(변환·필터)로 넘어가지 않는다. "
            "6절의 기사 수는 모두 UTC 라고 가정한 잠정 수치다."
        )
    else:
        lines.append(
            f"발행 시각의 시간대는 연구자가 `{news_config['published_at_timezone']}` 로 확정했다. "
            f"뉴스 결과 파일에는 연구자의 결정으로 현지 시각 열 `{news_config['local_time_column']['column_name']}` "
            f"({news_config['local_time_column']['timezone']})을 함께 넣었다."
        )
    lines.append("")
    return lines


def describe_target_formula(horizon: int) -> str:
    """타깃 y_h 의 계산식을 글로 적는다 (더하는 항의 수에 맞춰 줄여 쓴다)."""
    if horizon == 1:
        return "ln(rv_{t+1})"
    if horizon == 2:
        return "ln(rv_{t+1} + rv_{t+2})"
    return f"ln(rv_{{t+1}} + … + rv_{{t+{horizon}}})"


def describe_market_columns(config: dict[str, Any]) -> dict[str, str]:
    """시장 결과 파일의 열마다 뜻과 계산식을 적는다. 블록 길이와 시평은 설정에서 읽는다."""
    market_config = config["market"]
    block_minutes = market_config["block_minutes"]
    expected_obs_per_block = block_minutes // market_config["kline_interval_minutes"]
    descriptions = {
        "block_start_utc": "블록 시작 시각 (UTC, 이 시각을 포함)",
        "block_end_utc": f"블록 종료 시각 (UTC, 이 시각은 포함하지 않음) = 시작 + {block_minutes}분",
        "rv": "**입력 변수 RV** — 실현분산. 블록 안 1분 로그수익률 r_j 의 제곱합 Σ r_j²",
        "bv": "**입력 변수 BV** — 이중멱 변동(bipower variation). "
        "(π/2)·Σ abs(r_j)·abs(r_{j−1}), j = 2..n (같은 블록 안에서 이웃한 두 수익률의 곱의 합)",
        "ret": "**입력 변수 RET** — 블록 로그수익률 Σ r_j",
        "vol": "**입력 변수 VOL** — 거래량. 1분 거래량(기초자산 수량)의 합",
        "quote_volume": "거래대금(quote 자산 기준)의 합 — 보관용",
        "n_trades": "체결 수의 합 — 보관용",
        "taker_buy_base": "taker 매수 거래량(기초자산 수량)의 합 — 보관용",
        "n_obs": f"블록 안의 1분 캔들 수 (모두 있으면 {expected_obs_per_block})",
        "log_rv": "ln(rv). rv 가 0 이면 결측",
        "log_bv": "ln(bv). bv 가 0 이면 결측",
        "target_uses_post_period": "타깃 계산에 표본 기간 밖(끝 이후) 블록의 rv 를 썼으면 True",
        "post_period_min_horizon": "기간 밖 데이터를 쓰기 시작하는 가장 짧은 시평 h (해당 없으면 결측)",
        "is_test_period": f"블록 시작이 테스트 시작({config['period']['test_start_utc']} UTC) 이후면 True",
    }
    for horizon in market_config["horizons"]:
        descriptions[f"y_{horizon}"] = (
            f"**예측 타깃 y_t({horizon})** — 다음 {horizon}개 블록({horizon * block_minutes}분)의 "
            f"rv 합의 로그 {describe_target_formula(horizon)}"
        )
    return descriptions


def build_market_column_lines(market_summary: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """2.6 결과 파일의 열 목록: 이름, 자료형, 값이 있는 행 수, 뜻."""
    market_config = config["market"]
    column_descriptions = describe_market_columns(config)
    target_names = [f"`y_{horizon}`" for horizon in market_config["horizons"]]
    lines = ["### 2.6 결과 파일의 열", ""]
    lines.append(
        f"`{market_summary['output_file']}` 은 블록 하나가 한 행이다 "
        f"({format_count(market_summary['n_blocks'])}행, SHA-256 `{market_summary['sha256']}`). "
        f"입력 변수 RV·BV·RET·VOL 은 `rv`, `bv`, `ret`, `vol` 열이고, "
        f"예측 타깃 y_t(h) 는 {', '.join(target_names)} 열이다."
    )
    lines.append("")
    lines.extend(
        format_markdown_table(
            ["열", "자료형", "값이 있는 행", "뜻"],
            [
                [
                    f"`{column['name']}`",
                    column["dtype"],
                    format_count(column["n_non_null"]),
                    column_descriptions.get(column["name"], ""),
                ]
                for column in market_summary["columns"]
            ],
        )
    )
    lines.extend(
        [
            "",
            "- r_j 는 1분 로그수익률(직전 캔들 종가 대비)이고, 행 t 의 타깃은 t 다음 블록부터의 값만 쓴다 (행 t 자신의 rv 는 들어가지 않는다).",
            "- 로그 열은 rv 와 bv 에만 만들었다. vol 과 ret 은 원래 값만 있다.",
            "- 이 열들이 정의대로 계산되었는지는 3.3절에서 원본 1분 캔들로 다시 계산해 대조했다.",
            "",
        ]
    )
    return lines


def build_market_section(market_summary: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """A. 시장 데이터: 원본 파일, 빠진 분, 불완전 블록, 로그 불가 값, 기간 끝 타깃, 결과 파일의 열."""
    market_config = config["market"]
    lines = ["## 2. A. 시장 데이터", ""]
    lines.append(
        f"- 대상: {market_config['exchange']} {market_summary['market_type']} "
        f"{market_summary['symbol']} {market_config['kline_interval']} 캔들 "
        f"(현물 {market_summary['symbol']} 은 연구자의 가정이다)"
    )
    lines.append(f"- 결과 파일: `{market_summary['output_file']}` ({format_count(market_summary['n_blocks'])}행)")
    lines.append(
        f"- 기간 내 1분 캔들: {format_count(market_summary['n_one_minute_candles_in_period'])}개 "
        f"(있어야 하는 수 {format_count(market_summary['n_one_minute_candles_expected'])}개)"
    )
    lines.append(
        f"- 기간 첫 분의 수익률에 쓰는 직전 캔들({market_summary['seed_candle_time_utc']} UTC): "
        + ("있음" if market_summary["has_seed_candle"] else "**없음**")
    )
    lines.append("")

    # 2.1 원본 파일
    lines.extend(["### 2.1 원본 파일과 체크섬", ""])
    file_rows = [
        [
            file_record["file_name"],
            format_count(file_record["size_bytes"]),
            market_summary["timestamp_unit_by_file"][file_record["file_name"]],
            file_record["checksum_status"],
            f"`{file_record['sha256']}`",
        ]
        for file_record in market_summary["file_manifest"]
    ]
    lines.extend(format_markdown_table(["파일", "바이트", "시각 단위", "체크섬", "SHA-256"], file_rows))
    lines.extend(
        [
            "",
            "시각 단위는 파일마다 open_time 의 자릿수로 판별했다 (13자리 = 밀리초, 16자리 = 마이크로초).",
            "",
        ]
    )

    # 2.2 빠진 분
    missing_in_period = market_summary["missing_minutes_in_period_utc"]
    missing_post_period = market_summary["missing_minutes_post_period_utc"]
    lines.extend(["### 2.2 빠진 분 목록", ""])
    lines.append(f"- 기간 안에서 빠진 1분 캔들: **{format_count(len(missing_in_period))}개**")
    lines.append(f"- 기간 끝 타깃에 쓰는 기간 밖 구간에서 빠진 1분 캔들: {format_count(len(missing_post_period))}개")
    lines.append(
        f"- 빠진 분을 건너뛰어 계산된 수익률(간격이 1분보다 긴 수익률): "
        f"{format_count(len(market_summary['gap_spanning_returns']))}개"
    )
    if missing_in_period or missing_post_period:
        lines.extend(["", "빠진 분 (UTC):", ""])
        lines.extend(f"- {missing_minute}" for missing_minute in missing_in_period + missing_post_period)
    lines.append("")

    # 2.3 불완전 블록
    expected_obs = market_summary["expected_obs_per_block"]
    lines.extend([f"### 2.3 불완전 블록 (n_obs < {expected_obs})", ""])
    lines.append(f"- 해당 블록: **{format_count(market_summary['n_incomplete_blocks'])}개**")
    if market_summary["incomplete_blocks"]:
        lines.append("")
        block_headers = list(market_summary["incomplete_blocks"][0])
        lines.extend(
            format_markdown_table(
                block_headers,
                [[block[header] for header in block_headers] for block in market_summary["incomplete_blocks"]],
            )
        )
        lines.append("")
        lines.append("가격 보간이나 블록 삭제는 하지 않았다. 처리 규칙은 연구자의 결정을 기다린다.")
    else:
        lines.append("- 불완전 블록이 없으므로 가격 보간·블록 삭제 규칙을 정할 일이 없다. 아무 처리도 하지 않았다.")
    lines.append("")

    # 2.4 로그 불가 값
    lines.extend(["### 2.4 로그를 낼 수 없는 값", ""])
    issue_counts = market_summary["log_issue_counts"]
    lines.extend(
        format_markdown_table(
            ["항목", "블록 수"], [[issue_name, format_count(count)] for issue_name, count in issue_counts.items()]
        )
    )
    lines.extend(["", "rv 나 bv 가 0 이면 값은 그대로 두고 로그 열만 NaN 으로 둔다는 규칙이지만, 해당하는 블록이 없었다.", ""])

    # 2.5 기간 끝 타깃
    lines.extend(["### 2.5 기간 끝 타깃", ""])
    lines.append(
        f"기간 마지막 블록들의 y_h 는 기간 밖(2025-06-30) 데이터로 채웠다. "
        f"기간 밖 데이터를 쓴 행은 {format_count(market_summary['n_rows_target_uses_post_period'])}개이고 "
        "`target_uses_post_period = True` 로 표시했다. `post_period_min_horizon` 은 기간 밖 데이터를 쓰기 시작하는 가장 짧은 시평이다."
    )
    lines.append("")
    lines.extend(
        format_markdown_table(
            ["block_start_utc", "post_period_min_horizon"],
            [[row["block_start_utc"], row["post_period_min_horizon"]] for row in market_summary["post_period_rows"]],
        )
    )
    lines.append("")

    # 2.6 결과 파일의 열
    lines.extend(build_market_column_lines(market_summary, config))
    return lines


def build_definition_recheck_lines(definition_recheck: dict[str, Any]) -> list[str]:
    """3.3 입력 변수와 타깃을 원본 1분 캔들에서 다시 계산해 저장값과 대조한 결과."""
    lines = [f"### 3.3 입력 변수와 타깃의 재계산 대조 — {definition_recheck['status']}", ""]
    lines.append(
        "저장된 값이 정의대로 계산되었는지 보려고, 원본 1분 캔들에서 다른 방식으로 다시 계산해 맞대었다. "
        "파이프라인(`src/market_blocks.py`)은 pandas 의 묶음 연산으로 계산하고, "
        "대조 쪽(`src/market_recheck.py`)은 블록을 하나씩 잘라 정의식을 그대로 적용한다. "
        f"읽은 1분 캔들은 {format_count(definition_recheck['n_one_minute_candles_read'])}개, "
        f"대조한 블록은 {format_count(definition_recheck['n_blocks'])}개다."
    )
    lines.append("")
    lines.append(
        "두 계산은 더하는 순서가 달라 마지막 자리에서 어긋날 수 있다. 그래서 열마다 "
        "(가장 큰 |저장값 − 재계산값|) ÷ (그 열 절댓값의 중앙값) 을 구해 "
        f"{definition_recheck['tolerance']:.0e} 이하면 일치로 본다. 한쪽만 결측인 블록이 있으면 불일치다."
    )
    lines.append("")
    if not definition_recheck["is_grid_aligned"]:
        lines.extend(["**저장 파일의 행이 블록 격자 순서와 달라 열을 대조하지 못했다.**", ""])
    if definition_recheck["missing_columns"]:
        missing_names = ", ".join(f"`{name}`" for name in definition_recheck["missing_columns"])
        lines.extend([f"**저장 파일에 없는 열:** {missing_names}", ""])
    lines.extend(
        format_markdown_table(
            ["열", "대조한 블록", "한쪽만 결측", "가장 큰 차이", "중앙값 대비", "판정"],
            [
                [
                    f"`{column['column']}`",
                    format_count(column["n_compared"]),
                    format_count(column["n_missing_mismatch"]),
                    f"{column['max_abs_difference']:.1e}",
                    "—"
                    if column["max_scaled_difference"] is None
                    else f"{column['max_scaled_difference']:.1e}",
                    "일치" if column["is_within_tolerance"] else "**불일치**",
                ]
                for column in definition_recheck["columns"]
            ],
        )
    )
    lines.append("")
    return lines


def build_input_variable_lines(input_variables: dict[str, Any]) -> list[str]:
    """3.4 입력 변수의 기술통계 (논문 기준값이 없어 판정하지 않고 참고로 싣는다)."""
    lines = ["### 3.4 입력 변수의 기술통계 (참고)", ""]
    lines.append("논문에 이 변수들의 기준값이 없어 판정은 하지 않는다. 값의 크기가 그럴듯한지 보기 위한 표다.")
    lines.append("")
    lines.extend(
        format_markdown_table(
            ["변수", "유효", "결측", "평균", "표준편차", "최솟값", "중앙값", "최댓값"],
            [
                [
                    f"`{column_name}`",
                    format_count(statistics["n_valid"]),
                    format_count(statistics["n_missing"]),
                    f"{statistics['mean']:.4g}",
                    f"{statistics['std']:.4g}",
                    f"{statistics['min']:.4g}",
                    f"{statistics['median']:.4g}",
                    f"{statistics['max']:.4g}",
                ]
                for column_name, statistics in input_variables["statistics_by_column"].items()
            ],
        )
    )
    bv_to_rv = input_variables["bv_to_rv"]
    lines.extend(
        [
            "",
            "bv 는 가격 점프에 덜 민감한 변동성 추정치라, rv 와 함께 움직이되 대체로 조금 작게 나오는 것이 정상이다:",
            "",
            f"- bv ÷ rv 의 중앙값: {bv_to_rv['median_ratio']:.3f}",
            f"- bv 가 rv 보다 작은 블록: {bv_to_rv['share_bv_below_rv_percent']:.1f}%",
            f"- log_rv 와 log_bv 의 상관계수: {bv_to_rv['log_correlation']:.3f}",
            "",
        ]
    )
    return lines


def build_market_validation_section(validation_summary: dict[str, Any]) -> list[str]:
    """C. 검증(시장): 블록 수, 논문 Table 1 비교, 입력 변수·타깃의 재계산 대조."""
    block_counts = validation_summary["block_counts"]
    table_1 = validation_summary["table_1"]
    lines = ["## 3. C. 검증 — 시장 데이터", "", "### 3.1 블록 수", ""]
    lines.extend(
        format_markdown_table(
            ["항목", "계산값", "기대값", "판정"],
            [
                [
                    "전체 30분 블록",
                    format_count(block_counts["n_total_blocks"]),
                    format_count(block_counts["expected_total_blocks"]),
                    block_counts["total_status"],
                ],
                [
                    "테스트 구간 블록",
                    format_count(block_counts["n_test_blocks"]),
                    format_count(block_counts["expected_test_blocks"]),
                    block_counts["test_status"],
                ],
            ],
        )
    )
    lines.extend(["", f"### 3.2 논문 Table 1 과의 비교 — {table_1['status']}", ""])
    lines.append(
        "표준편차는 표본 표준편차(n−1), 왜도와 초과첨도는 표본 보정 추정량이다. "
        "초과첨도는 정규분포가 0 이 되는 정의다. 최솟값·최댓값은 참고용이라 판정에 넣지 않는다."
    )
    lines.append("")
    for variable_name, comparison in table_1["variables"].items():
        lines.extend([f"**{variable_name}** — {comparison['status']} (유효 {format_count(comparison['n_valid'])}개, 결측 {format_count(comparison['n_missing'])}개)", ""])
        statistic_rows = [
            [
                STATISTIC_LABELS[row["statistic"]],
                f"{row['ours']:.4f}",
                f"{row['paper']:.2f}",
                f"{row['difference']:+.4f}",
                "—" if row["tolerance"] is None else f"{row['tolerance']:.2f}",
                row["judgement"],
            ]
            for row in comparison["statistics"]
        ]
        lines.extend(format_markdown_table(["통계량", "계산값", "논문", "차이", "허용 오차", "판정"], statistic_rows))
        lines.append("")
    if table_1["mismatch_cause_candidates"]:
        lines.append("허용 오차를 넘은 항목이 있다. 원인 후보:")
        lines.extend(f"- {cause}" for cause in table_1["mismatch_cause_candidates"])
        lines.append("")
    lines.extend(build_definition_recheck_lines(validation_summary["definition_recheck"]))
    lines.extend(build_input_variable_lines(validation_summary["input_variables"]))
    return lines


def build_news_structure_section(
    inspection_summary: dict[str, Any],
    download_summary: dict[str, Any],
    extraction_summary: dict[str, Any],
    config: dict[str, Any],
) -> list[str]:
    """B-1. 뉴스 원본: 파일, 형식, 표·필드, 기사-코인 연결, 발행 시각 필드."""
    news_config = config["news"]
    column_names = news_config["columns"]
    sql_dump = inspection_summary["sql_dump"]
    lines = ["## 4. B-1. 뉴스 원본 조사", "", "### 4.1 원본 파일", ""]
    lines.append(f"- 저장소: `{download_summary['repository']}`, 고정한 커밋: `{download_summary['commit_sha']}`")
    lines.append(f"- 원본 위치(수정하지 않음): `{download_summary['raw_news_dir']}`")
    lines.append("")
    lines.extend(
        format_markdown_table(
            ["파일", "바이트", "git 해시 대조", "SHA-256"],
            [
                [file_record["path"], format_count(file_record["size_bytes"]), file_record["integrity_status"], f"`{file_record['sha256']}`"]
                for file_record in download_summary["file_manifest"]
            ],
        )
    )
    lines.extend(["", "압축을 푼 파일 (`data/interim` 아래):", ""])
    lines.extend(
        format_markdown_table(
            ["압축 파일", "안에 든 파일", "바이트"],
            [
                [archive["archive_path"], extracted_file["file_name"], format_count(extracted_file["size_bytes"])]
                for archive in extraction_summary["archives"]
                for extracted_file in archive["extracted_files"]
            ],
        )
    )

    # 4.2 파일 형식
    csv_format = news_config["csv_format"]
    lines.extend(["", "### 4.2 파일 형식", ""])
    lines.append(
        f"- CSV: 표마다 파일 하나. 인코딩 {csv_format['encoding']}, 첫 줄이 열 이름, 모든 값을 큰따옴표로 감싸고 "
        f"값 안의 큰따옴표는 두 번 적는다. 값이 없으면 따옴표 없는 `{csv_format['null_token']}`. 본문 요약 안에 줄바꿈이 들어 있는 행이 있다."
    )
    lines.append("- joined CSV: 기사 표에 출처 도메인과 코인 코드 목록(쉼표로 이음)을 붙인 한 장짜리 표.")
    lines.append("- SQL 덤프: " + ", ".join(sql_dump["header_comment_lines"][:7]) + ".")
    lines.append("")

    # 4.3 표와 필드
    lines.extend(["### 4.3 표와 필드", ""])
    lines.extend(
        format_markdown_table(
            ["CSV 표", "행 수", "열", "결측이 있는 열 (결측 수)"],
            [
                [
                    table_name,
                    format_count(table_summary["n_rows"]),
                    ", ".join(table_summary["columns"]),
                    ", ".join(f"{name} ({format_count(count)})" for name, count in table_summary["null_count_by_column"].items()) or "없음",
                ]
                for table_name, table_summary in inspection_summary["csv_tables"].items()
            ],
        )
    )
    lines.extend(["", "SQL 덤프의 표 정의 (자료형):", ""])
    for table_name, column_definitions in sql_dump["column_definitions_by_table"].items():
        lines.append(
            f"- `{table_name}` ({format_count(sql_dump['row_count_by_table'].get(table_name, 0))}행): "
            + ", ".join(f"{name} {definition.split(' ')[0]}" for name, definition in column_definitions.items())
        )
    comparison = inspection_summary["csv_vs_sql_published_at"]
    lines.extend(
        [
            "",
            f"- CSV 와 SQL 덤프의 기사 id 는 {format_count(comparison['n_ids_in_both'])}건이 서로 같고 "
            f"(한쪽에만 있는 id {comparison['n_ids_only_in_csv'] + comparison['n_ids_only_in_sql']}건), "
            f"발행 시각 표기가 다른 기사는 {comparison['n_published_at_text_mismatch']}건이다.",
            f"- `{column_names['acquisition_flag']}` 열은 SQL 덤프에만 있다. 설명 문서는 없지만 값에 따라 cryptopanic 주소의 모양과 "
            "기사 밀도가 달라, 수집 경로를 구분하는 표시로 보인다 (6.3절). 전체 기사에서 값별 건수: "
            + ", ".join(f"{flag}={format_count(count)}" for flag, count in inspection_summary["acquisition_flag_counts_total"].items())
            + ".",
            "",
        ]
    )

    # 4.4 기사-코인 연결
    linkage = inspection_summary["article_coin_linkage"]
    grouped_distribution: dict[str, int] = {}
    for n_coins_text, n_news in linkage["n_coins_per_news_distribution"].items():
        group_label = (
            f"{n_coins_text}개" if int(n_coins_text) < COIN_COUNT_GROUP_FROM else f"{COIN_COUNT_GROUP_FROM}개 이상"
        )
        grouped_distribution[group_label] = grouped_distribution.get(group_label, 0) + n_news
    btc_row = linkage["btc_currency_rows"][0]
    lines.extend(["### 4.4 기사와 코인의 연결 방식", ""])
    lines.append(
        f"- 연결 표 `news__currency` 의 한 행이 (기사 id, 코인 id) 한 쌍이다. 기사 하나에 코인이 여러 개 붙을 수 있다 (다대다)."
    )
    lines.append(
        f"- 연결 {format_count(linkage['n_links'])}쌍, 중복 쌍 {linkage['n_duplicate_links']}개, "
        f"기사 표에 없는 기사 id {linkage['n_links_with_unknown_news_id']}개, 코인 표에 없는 코인 id {linkage['n_links_with_unknown_currency_id']}개."
    )
    lines.append(
        f"- 코인이 하나도 붙지 않은 기사 {format_count(linkage['n_news_without_coin'])}건, 하나 이상 붙은 기사 {format_count(linkage['n_news_with_coin'])}건."
    )
    lines.append("- 기사당 코인 수: " + ", ".join(f"{label} {format_count(count)}건" for label, count in grouped_distribution.items()) + ".")
    lines.append(
        f"- BTC 는 코인 표의 id {btc_row[column_names['currency_id']]} "
        f"(code {btc_row[column_names['currency_code']]}, name {btc_row[column_names['currency_name']]}) 한 행이고, "
        f"BTC 가 붙은 기사는 전체 기간에 {format_count(linkage['n_news_tagged_btc_total'])}건이다."
    )
    lines.append(
        f"- joined CSV 의 코인 코드 목록이 연결 표와 다른 기사: {linkage['n_joined_currencies_mismatch']}건 (두 형식이 같은 내용이다)."
    )
    lines.append("")

    # 4.5 발행 시각 필드
    notation = inspection_summary["published_at_notation"]
    other_time_columns = sorted(
        {
            column_name
            for column_list in inspection_summary["time_like_columns"].values()
            for column_name in column_list
            if column_name != notation["column_name"]
        }
    )
    lines.extend(["### 4.5 발행 시각 필드", ""])
    lines.append(
        f"- 필드: `{notation['column_name']}` (SQL 자료형 "
        f"{sql_dump['column_definitions_by_table'][news_config['sql_dump_news_table']][notation['column_name']]})."
    )
    lines.append(
        "- 표기 모양: "
        + ", ".join(f"`{pattern}` {format_count(count)}건" for pattern, count in notation["notation_pattern_counts"].items())
        + f". 예: {', '.join(notation['example_values'])}."
    )
    lines.append(
        f"- 시간대 표시(Z, UTC, +hh:mm 등)가 붙은 값: **{notation['n_values_with_timezone_marker']}건**. "
        "표기만으로는 시간대를 알 수 없다."
    )
    lines.append(f"- 값의 범위: {notation['min_text']} ~ {notation['max_text']}.")
    lines.append(
        "- 발행 시각 외에 시각으로 보이는 열(수집 시각 등): "
        + (", ".join(f"`{name}`" for name in other_time_columns) if other_time_columns else "**없음**. 기사가 cryptopanic 에 실린 시각은 데이터에 없다.")
    )
    lines.append("")
    return lines


def build_timezone_section(
    inspection_summary: dict[str, Any], probe_summary: dict[str, Any], config: dict[str, Any]
) -> list[str]:
    """발행 시각의 시간대 판단 근거: 판정, 원문 대조, 불일치 건, 보조 근거, 한계."""
    probe_config = config["news"]["timezone_probe"]
    counts = probe_summary["summary"]
    method = probe_summary["method"]
    results = probe_summary["results"]
    verdict = judge_timezone_evidence(counts, probe_config["verdict"])
    sql_dump = inspection_summary["sql_dump"]
    ingest_order = inspection_summary["provisional_ingest_order_consistency_if_utc"]

    lines = ["## 5. 발행 시각의 시간대 판단 근거", ""]
    lines.append(f"**판정: {verdict}.** 연구자의 확인을 기다린다 (확인 전에는 변환·필터를 하지 않는다).")
    lines.append("")
    lines.append(
        f"판정 규칙(설정값): 확인 가능한 표본이 {probe_config['verdict']['min_verifiable_articles']}건 이상이고, "
        f"그중 일치 비율이 {probe_config['verdict']['min_match_share'] * PERCENT:.0f}% 이상이며, "
        "조사한 모든 달과 모든 수집 경로에서 일치 건이 있으면 \"UTC 로 판단\"."
    )
    lines.append("")

    # 5.1 문서·형식에서 찾은 것
    lines.extend(["### 5.1 문서와 형식에서 찾은 것 — 시간대를 밝힌 곳이 없다", ""])
    lines.append("- README 3개(저장소, csvOutput, mysqldump)에 시간대 설명이 없다.")
    lines.append("- 발행 시각 표기에 시간대 표시가 없고, SQL 자료형 datetime 은 시간대를 담지 않는다.")
    lines.append(
        "- SQL 덤프에 "
        + ", ".join(f"`{statement}`" for statement in sql_dump["time_zone_statements"])
        + " 문장이 있다. 그러나 이것은 phpMyAdmin 이 덤프마다 넣는 머리말이고, MySQL 에서 이 설정은 timestamp 자료형에만 적용되며 "
        "datetime 값은 저장된 그대로 나온다. 따라서 이 문장은 **근거가 되지 못한다.**"
    )
    lines.append("- 그래서 아래처럼 원문 페이지와 직접 대조했다.")
    lines.append("")

    # 5.2 원문 대조
    lines.extend(["### 5.2 근거 1 — 원문 페이지가 밝힌 발행 시각과의 대조", ""])
    lines.append(
        "방법: 원문 페이지의 메타데이터(`article:published_time`, JSON-LD `datePublished`)에서 시간대가 붙은 발행 시각을 읽어 "
        "UTC 로 바꾸고, 데이터의 표기와 비교했다. 표기가 UTC 면 차이가 0 이고, UTC+N 이면 모든 건에서 같은 +N시간 차이가 나야 한다."
    )
    lines.append(
        f"표본 규칙(난수 없음): 원문 주소가 있는 기사가 많은 도메인 상위 {method['n_top_domains']}개 × "
        f"{len(method['probe_months'])}개 달({', '.join(method['probe_months'])})마다 기사 id 가 가장 작은 "
        f"{method['articles_per_month_and_domain']}건. 원문 주소가 없는 {', '.join(method['guessed_url_months'])} 은 "
        f"제목으로 주소를 추정해 출처마다 {method['guessed_url_articles_per_domain']}건 (받은 페이지의 제목이 같을 때만 인정)."
    )
    lines.append("")
    lines.extend(
        format_markdown_table(
            ["항목", "건수"],
            [
                ["고른 표본", format_count(counts["n_selected"])],
                ["확인 가능 (페이지에 시간대가 붙은 발행 시각이 있음)", format_count(counts["n_verifiable"])],
                [f"　일치 (차이 {method['match_tolerance_seconds']}초 이내)", format_count(counts["n_match"])],
                ["　　그중 차이가 정확히 0초", format_count(counts["n_exact_zero_difference"])],
                ["　　그중 원문이 UTC 가 아닌 시간대(−04:00, −05:00 등)로 적은 것", format_count(counts["n_match_with_non_utc_source_offset"])],
                ["　불일치", format_count(counts["n_mismatch"])],
                ["확인 불가 (페이지를 받지 못했거나 발행 시각이 없음)", format_count(counts["n_unverifiable"])],
                ["일치한 도메인 수", format_count(counts["n_distinct_domains_matched"])],
            ],
        )
    )
    lines.extend(["", "달별 (겨울과 여름을 함께 넣어, 서머타임을 쓰는 현지 시각일 가능성도 본다):", ""])
    lines.extend(
        format_markdown_table(
            ["달", OUTCOME_MATCH, OUTCOME_MISMATCH, OUTCOME_UNVERIFIABLE],
            [
                [month, outcome_counts.get(OUTCOME_MATCH, 0), outcome_counts.get(OUTCOME_MISMATCH, 0), outcome_counts.get(OUTCOME_UNVERIFIABLE, 0)]
                for month, outcome_counts in counts["outcome_by_month"].items()
            ],
        )
    )
    lines.extend(["", f"수집 경로 표시(`{config['news']['columns']['acquisition_flag']}`)별:", ""])
    lines.extend(
        format_markdown_table(
            ["값", OUTCOME_MATCH, OUTCOME_MISMATCH, OUTCOME_UNVERIFIABLE],
            [
                [flag, outcome_counts.get(OUTCOME_MATCH, 0), outcome_counts.get(OUTCOME_MISMATCH, 0), outcome_counts.get(OUTCOME_UNVERIFIABLE, 0)]
                for flag, outcome_counts in counts["outcome_by_acquisition_flag"].items()
            ],
        )
    )
    lines.extend(["", "도메인별:", ""])
    lines.extend(
        format_markdown_table(
            ["도메인", OUTCOME_MATCH, OUTCOME_MISMATCH, OUTCOME_UNVERIFIABLE],
            [
                [domain, outcome_counts.get(OUTCOME_MATCH, 0), outcome_counts.get(OUTCOME_MISMATCH, 0), outcome_counts.get(OUTCOME_UNVERIFIABLE, 0)]
                for domain, outcome_counts in counts["outcome_by_domain"].items()
            ],
        )
    )
    non_utc_examples = [
        row
        for row in results
        if row["outcome"] == OUTCOME_MATCH
        and not row["source_published_raw"].endswith(("Z", "+00:00", "+0000", "-00:00"))
    ][:N_EXAMPLE_ROWS]
    if non_utc_examples:
        lines.extend(
            [
                "",
                "원문이 현지 시각으로 적은 예 (데이터가 원문의 현지 시각을 그대로 옮긴 것이 아니라 UTC 로 바뀐 값임을 보여 준다):",
                "",
            ]
        )
        lines.extend(
            format_markdown_table(
                ["기사 id", "데이터 표기", "원문 표기", "원문을 UTC 로", "차이(초)"],
                [
                    [row["news_id"], row["published_at_text"], row["source_published_raw"], row["source_published_utc"], f"{row['difference_seconds']:.0f}"]
                    for row in non_utc_examples
                ],
            )
        )
    lines.append("")

    # 5.3 불일치 건
    mismatch_rows = [row for row in results if row["outcome"] == OUTCOME_MISMATCH]
    lines.extend([f"### 5.3 불일치 {len(mismatch_rows)}건", ""])
    if mismatch_rows:
        lines.extend(
            format_markdown_table(
                ["기사 id", "도메인", "데이터 표기", "원문 표기", "차이(시간)", "수집 순서 이웃 대비(분)"],
                [
                    [
                        row["news_id"],
                        row["probe_domain"],
                        row["published_at_text"],
                        row["source_published_raw"],
                        f"{row['difference_hours']:+.2f}",
                        "—" if row["ingest_order_residual_minutes"] is None else f"{row['ingest_order_residual_minutes']:+.1f}",
                    ]
                    for row in mismatch_rows
                ],
            )
        )
        day_or_more_rows = [row for row in mismatch_rows if abs(row["difference_hours"]) >= HOURS_PER_DAY]
        under_day_rows = [row for row in mismatch_rows if abs(row["difference_hours"]) < HOURS_PER_DAY]
        lines.append("")
        lines.append(
            f"- {len(day_or_more_rows)}건은 원문 페이지의 시각이 데이터와 하루 이상 다르다. "
            "페이지 메타데이터가 최초 발행 시각이 아니라 나중에 고쳐 올린 시각으로 보이며, 시간대 차이로 설명되는 크기가 아니다."
        )
        lines.append(f"- 차이가 하루 미만인 것은 {len(under_day_rows)}건이다. 도메인별로 보면:")
        for domain in sorted({row["probe_domain"] for row in under_day_rows}):
            domain_counts = counts["outcome_by_domain"][domain]
            domain_rows = [row for row in under_day_rows if row["probe_domain"] == domain]
            source_median = ingest_order["median_residual_minutes_by_source"].get(domain)
            lines.append(
                f"  - {domain}: 같은 도메인에서 일치 {domain_counts.get(OUTCOME_MATCH, 0)}건, 하루 미만 불일치 {len(domain_rows)}건 ("
                + ", ".join(f"{row['published_year_month']} {row['difference_hours']:+.2f}시간" for row in domain_rows)
                + ")."
                + (
                    ""
                    if source_median is None
                    else f" 이 출처 전체 기사의 수집 순서 이웃 대비 중앙값은 {source_median:+.1f}분이다."
                )
            )
        lines.append(
            "- 표기가 UTC 가 아닌 시간대라면 확인 가능한 모든 건에서 같은 차이가 나와야 한다. "
            "위의 차이는 특정 도메인에만 나타나고 같은 도메인 안에서도 일치 건과 섞여 있으므로, "
            "데이터 전체의 시간대가 아니라 그 출처(또는 그 출처 페이지의 표기)에 한정된 차이다."
        )
        lines.append(
            "- 표의 마지막 열은 그 기사의 발행 시각이 cryptopanic 글 번호 순으로 앞뒤에 놓인 기사들의 발행 시각 중앙값과 얼마나 다른지다. "
            "원문 페이지와 차이가 나더라도 이 값이 0 에 가까우면, 데이터의 시각은 같은 때 수집된 다른 출처 기사들과 같은 기준이고 "
            "원문 페이지 쪽 표기가 다른 것이다 (5.4절)."
        )
    else:
        lines.append("불일치 건이 없다.")
    lines.append("")

    # 5.4 수집 순서 일관성
    lines.extend(["### 5.4 근거 2 (보조) — cryptopanic 글 번호 순서와의 일관성", ""])
    lines.append(
        "cryptopanic 주소의 글 번호는 기사를 받아들인 순서대로 커진다. 글 번호 순서와 발행 시각 순서가 같다면 데이터 전체가 한 가지 시각 기준을 쓴다는 뜻이다. "
        "이 비교는 절대적인 시간대를 알려 주지는 않으므로, 근거 1 이 닿지 않는 기사(원문 주소가 없는 기사)가 같은 기준인지 보는 데에만 쓴다."
    )
    lines.append(
        f"- 대상: 수집 경로 표시 {ingest_order['acquisition_flag']} 인 기간 내 기사 {format_count(ingest_order['n_articles_checked'])}건."
    )
    lines.append(f"- 글 번호 순위와 발행 시각 순위의 상관: {ingest_order['rank_correlation']:.4f}.")
    lines.append(
        "- (발행 시각 − 이웃 중앙값)의 분위수(분): "
        + ", ".join(f"{float(quantile) * PERCENT:.0f}% = {value:+.1f}" for quantile, value in ingest_order["residual_minutes_quantiles"].items())
        + "."
    )
    if ingest_order["flagged_sources"]:
        lines.append(
            f"- 기사 {format_count(config['news']['ingest_order_check']['min_articles_per_source'])}건 이상인 출처 {ingest_order['n_sources_checked']}곳 가운데 "
            f"중앙값이 ±{ingest_order['flag_median_minutes']}분 이상 벗어난 출처:"
        )
        lines.append("")
        lines.extend(
            format_markdown_table(
                ["출처", "기사 수", "중앙값(분)"],
                [[source["source_domain"], format_count(source["n_articles"]), f"{source['median_residual_minutes']:+.1f}"] for source in ingest_order["flagged_sources"]],
            )
        )
        lines.append("")
        lines.append(
            f"  음수는 발행 시각이 수집 순서보다 이르다는 뜻이다. 이 출처들(합계 {format_count(ingest_order['n_articles_in_flagged_sources'])}건)은 "
            "출처가 발행 시각을 앞당겨 적었거나 cryptopanic 이 늦게 받아들인 것이고, 어느 쪽인지는 데이터로 구분할 수 없다. "
            "발행 시각 기준으로 블록에 넣으면 이 기사들은 실제로 cryptopanic 에 보인 시점보다 앞선 블록에 들어갈 수 있다 (10절)."
        )
    time_of_day = inspection_summary["provisional_time_of_day_if_utc"]
    lines.append(
        f"- 참고: 기간 내 발행 시각은 {time_of_day['peak_hour']}시대에 가장 많고, 분이 00 인 기사가 {time_of_day['minute_00_share_percent']:.1f}%, "
        f"30 인 기사가 {time_of_day['minute_30_share_percent']:.1f}% 다 (정각·30분 예약 발행). 시간대를 가리는 근거로는 약하다."
    )
    lines.append("")

    # 5.5 한계
    lines.extend(["### 5.5 한계", ""])
    lines.append(
        f"- 직접 대조한 것은 표본 {format_count(counts['n_verifiable'])}건이다. 기간 내 기사의 대부분은 원문 주소가 없어 같은 방법으로 전수 확인할 수 없다."
    )
    unverifiable_domains = [
        domain
        for domain, outcome_counts in counts["outcome_by_domain"].items()
        if outcome_counts.get(OUTCOME_MATCH, 0) + outcome_counts.get(OUTCOME_MISMATCH, 0) == 0
    ]
    if unverifiable_domains:
        lines.append("- 한 건도 확인하지 못한 도메인(접속 차단 등): " + ", ".join(unverifiable_domains) + ".")
    lines.append("- 데이터를 만든 사람이 시간대를 문서로 밝힌 곳은 찾지 못했다. 판정은 위의 실측 대조에 근거한다.")
    lines.append(
        "- 건별 결과 전체는 부록 A 와 `data/interim/stage_summaries/news_timezone_probe.json` 에 있다. "
        f"조회한 날짜(UTC): {', '.join(sorted({row['fetched_on_utc_date'] for row in results}))}."
    )
    lines.append("")
    return lines


def build_provisional_count_section(inspection_summary: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """UTC 가정에서의 잠정 기사 수, 달별 분포, 수집 경로 변화, 필드 결측, 중복 후보."""
    period_config = config["period"]
    acquisition_flag_name = config["news"]["columns"]["acquisition_flag"]
    coverage = inspection_summary["provisional_coverage_if_utc"]
    availability = inspection_summary["provisional_field_availability_if_utc"]
    duplicates = inspection_summary["provisional_duplicate_candidates_if_utc"]
    count_rows = inspection_summary["provisional_in_period_counts"]
    utc_row = next(row for row in count_rows if row["assumed_offset_hours"] == 0)

    lines = ["## 6. 대상 기간 내 기사 수 (B-1 조사 단계의 집계 — 발행 시각이 UTC 라고 가정, 중복 제거 전)", ""]
    lines.append(
        f"기간: {period_config['start_utc']} 이상, {period_config['end_exclusive_utc']} 미만. "
        "이 절은 시간대 확정 전에 낸 조사용 집계다. 확정 뒤의 최종 결과는 7절에 있다."
    )
    lines.append("")
    lines.extend(
        format_markdown_table(
            ["버전", "기사 수"],
            [
                ["(a) BTC 태그가 붙은 기사", f"**{format_count(utc_row['n_articles_btc'])}**"],
                ["(b) 전체 기사", f"**{format_count(utc_row['n_articles_all'])}**"],
            ],
        )
    )
    paper_total = config["paper_reference"]["table_4"]["n_articles_total"]
    lines.extend(
        [
            "",
            f"논문의 기사 수는 {format_count(paper_total)}건이다 (CryptoPanic + Bitget 을 합친 것이라 이 데이터와 같을 수 없다).",
            "",
            "### 6.1 시간대 가정에 따른 차이",
            "",
            "표기가 UTC+N 이라고 가정했을 때의 기간 내 기사 수다. 기간의 양 끝에서만 달라지므로 차이가 작다. "
            "시간대가 틀리면 달라지는 것은 기사 수가 아니라 **블록 배정**이다 (N시간 = 블록 2N개만큼 밀린다).",
            "",
        ]
    )
    lines.extend(
        format_markdown_table(
            ["가정 (UTC+N)", "(a) BTC", "(b) 전체"],
            [[f"{row['assumed_offset_hours']:+g}", format_count(row["n_articles_btc"]), format_count(row["n_articles_all"])] for row in count_rows],
        )
    )

    # 6.2 달별
    flag_columns = sorted(key for key in coverage["monthly"][0] if key.startswith("n_acquisition_flag_"))
    lines.extend(["", "### 6.2 달별 기사 수", ""])
    lines.extend(
        format_markdown_table(
            ["달", "(b) 전체", "(a) BTC"] + [f"{acquisition_flag_name}={column.rsplit('_', 1)[-1]}" for column in flag_columns],
            [
                [row["year_month"], format_count(row["n_articles_all"]), format_count(row["n_articles_btc"])]
                + [format_count(row[column]) for column in flag_columns]
                for row in coverage["monthly"]
            ],
        )
    )

    # 6.3 수집 경로 변화
    daily = coverage["daily_count_summary"]
    lines.extend(["", "### 6.3 주의 — 기간 끝의 기사 밀도가 다르다", ""])
    for flag_value, flag_range in coverage["by_acquisition_flag"].items():
        lines.append(
            f"- `{acquisition_flag_name}={flag_value}`: {format_count(flag_range['n_articles'])}건, "
            f"발행 시각 {flag_range['first_published_at']} ~ {flag_range['last_published_at']}."
        )
    lines.append(
        f"- 하루 기사 수: 중앙값 {daily['median']:.0f}건, 최소 {daily['min']}건, 최대 {daily['max']}건, 기사가 0건인 날 {daily['n_days_with_zero_articles']}일."
    )
    lines.append(
        f"- 하루 {coverage['low_coverage_daily_threshold']}건 미만인 날은 {coverage['n_low_coverage_days']}일이다. 달별: "
        + ", ".join(f"{month} {n_days}일" for month, n_days in coverage["low_coverage_days_by_month"].items())
        + "."
    )
    source_domains = inspection_summary["provisional_source_domains_if_utc"]
    for flag_value, top_domains in source_domains["top_domains_by_acquisition_flag"].items():
        lines.append(
            f"- `{acquisition_flag_name}={flag_value}` 의 출처 상위: "
            + ", ".join(f"{domain} {format_count(count)}" for domain, count in top_domains.items())
            + "."
        )
    tail = coverage["tail_after_main_acquisition_path"]
    lines.append(
        f"- **`{acquisition_flag_name}={tail['main_acquisition_flag']}` 의 마지막 기사({tail['tail_start']}) 뒤로 기간 끝까지 {tail['n_days_tail']:.1f}일 동안은 "
        f"기사가 {format_count(tail['n_articles_tail'])}건(BTC 태그 {format_count(tail['n_articles_btc_tail'])}건)뿐이다.** "
        f"하루 평균 {tail['mean_daily_articles_tail']:.1f}건으로, 그 전의 하루 평균 {tail['mean_daily_articles_before']:.1f}건보다 훨씬 적다. "
        f"이 구간은 테스트 구간 길이의 {tail['tail_share_of_test_period_percent']:.1f}% 를 차지하므로, "
        "블록당 기사 수 분포(Table 4 형식)와 뉴스 변수의 효과를 볼 때 감안해야 한다."
    )
    lines.append(
        f"- 출처 이름이 Reddit 게시판·트위터 계정 등의 모양인 글: (b) 전체에 {format_count(source_domains['n_articles_from_social_sources'])}건, "
        f"(a) BTC 에 {format_count(source_domains['n_btc_articles_from_social_sources'])}건 "
        "(" + ", ".join(f"{domain} {format_count(count)}" for domain, count in list(source_domains["top_social_sources"].items())[:N_EXAMPLE_ROWS]) + " 등). "
        "기사가 아닌 글이지만 빼지 않고 그대로 둔다."
    )

    # 6.4 필드 결측과 중복 후보
    lines.extend(["", "### 6.4 필드 결측과 중복 후보 (기간 내, 잠정)", ""])
    lines.append(
        f"- description 이 없는 기사: {format_count(availability['n_missing_description'])}건 "
        f"({availability['missing_rate_description_percent']:.2f}%). README 에 따르면 본문 요약과 원문 주소는 2021년 이후, 투표 3건 초과 기사에만 있다."
    )
    lines.append(
        f"- 원문 주소(sourceUrl)가 없는 기사: {format_count(availability['n_missing_source_url'])}건 ({availability['missing_rate_source_url_percent']:.2f}%)."
    )
    lines.append(
        f"- 중복 후보: 같은 ID {duplicates['n_duplicate_news_id']}건, 같은 제목 + 같은 발행 시각 {duplicates['n_duplicate_title_and_published_at']}건 "
        f"(참고: 발행 시각과 무관하게 제목만 같은 것 {duplicates['n_duplicate_title_only']}건)."
    )
    lines.append(
        "- 투표 수 합계: " + ", ".join(f"{name} {format_count(total)}" for name, total in availability["vote_column_totals"].items()) + "."
    )
    lines.append("")
    return lines


def build_news_process_section(process_summary: dict[str, Any] | None, config: dict[str, Any]) -> list[str]:
    """B-2. 뉴스 처리 결과: 건수의 흐름, 누출 확인, 결과 파일과 열."""
    lines = ["## 7. B-2. 뉴스 처리 결과", ""]
    if process_summary is None:
        lines.extend(["아직 하지 않음 (발행 시각의 시간대를 연구자가 확정한 뒤에 실행한다).", ""])
        return lines
    local_time = process_summary["local_time_column"]
    version_all = process_summary["version_all"]
    version_btc = process_summary["version_btc"]
    leak_check = process_summary["leak_check"]

    lines.append(
        f"- 원본 발행 시각을 `{process_summary['published_at_timezone']}` 로 해석해 `published_at_utc` 를 만들었다. "
        f"`{local_time['column_name']}` 는 같은 순간을 {local_time['timezone']} 시각으로 적은 열이다."
    )
    lines.append("")
    lines.extend(["### 7.1 건수의 흐름", ""])
    lines.extend(
        format_markdown_table(
            ["단계", "기사 수"],
            [
                ["원본 전체", format_count(process_summary["n_articles_raw"])],
                ["기간 필터 뒤 (발행 시각이 기간 안)", format_count(process_summary["n_articles_in_period_before_dedup"])],
                ["　중복 제거: 같은 ID", f"−{format_count(process_summary['n_removed_same_id'])}"],
                ["　중복 제거: 같은 제목 + 같은 발행 시각", f"−{format_count(process_summary['n_removed_same_title_and_published_at'])}"],
                ["**(b) 전체 기사**", f"**{format_count(version_all['n_articles'])}**"],
                ["**(a) BTC 태그 기사**", f"**{format_count(version_btc['n_articles'])}**"],
            ],
        )
    )
    lines.append("")
    lines.extend(
        format_markdown_table(
            ["항목", "(a) BTC", "(b) 전체"],
            [
                ["테스트 구간의 기사 수", format_count(version_btc["n_articles_test_period"]), format_count(version_all["n_articles_test_period"])],
                ["첫 발행 시각 (UTC)", version_btc["first_published_at_utc"], version_all["first_published_at_utc"]],
                ["마지막 발행 시각 (UTC)", version_btc["last_published_at_utc"], version_all["last_published_at_utc"]],
                [
                    "description 이 없는 기사",
                    f"{format_count(version_btc['n_missing_description'])} ({version_btc['missing_rate_description_percent']:.2f}%)",
                    f"{format_count(version_all['n_missing_description'])} ({version_all['missing_rate_description_percent']:.2f}%)",
                ],
                ["코인이 하나도 붙지 않은 기사", format_count(version_btc["n_articles_without_coin"]), format_count(version_all["n_articles_without_coin"])],
                ["코인 목록에 빈 코드가 든 기사", format_count(version_btc["n_articles_with_empty_coin_code"]), format_count(version_all["n_articles_with_empty_coin_code"])],
            ],
        )
    )
    lines.extend(["", "코인 표에 코드가 빈 문자열인 코인이 한 행 있어, 그 코인이 붙은 기사는 목록에 빈 코드가 들어 있다 (원본 값 그대로 두었다).", ""])

    lines.extend(["### 7.2 블록 배정과 미래 정보 누출 확인", ""])
    lines.append("- 규칙: 기사는 발행 시각이 [block_start_utc, block_end_utc) 에 드는 블록에만 넣는다 (발행 시각을 30분 단위로 내림).")
    lines.append(
        f"- 확인한 기사 {format_count(leak_check['n_articles_checked'])}건 가운데 블록 종료 시각 이후에 발행된 기사: "
        f"**{leak_check['n_published_at_or_after_block_end']}건**, 블록 시작 전에 발행된 기사: {leak_check['n_published_before_block_start']}건."
    )
    lines.append(
        f"- 블록 시작 시각과 정확히 같은 시각에 발행된 기사 {format_count(leak_check['n_published_exactly_at_block_start'])}건은 그 시각에 시작하는 블록에 들어갔다 (앞 블록이 아니다)."
    )
    lines.append("- 주의: 여기서 막는 것은 발행 시각 기준의 누출이다. 발행 시각이 실제 게시 시점보다 이르게 적힌 출처는 5.4절을 본다.")
    lines.append("")

    lines.extend(["### 7.3 결과 파일", ""])
    block_counts = process_summary["block_counts"]
    lines.extend(
        format_markdown_table(
            ["파일", "행 수", "SHA-256"],
            [
                [f"`{version_btc['file']}`", format_count(version_btc["n_articles"]), f"`{version_btc['sha256']}`"],
                [f"`{version_all['file']}`", format_count(version_all["n_articles"]), f"`{version_all['sha256']}`"],
                [f"`{block_counts['file']}`", format_count(block_counts["n_blocks"]), f"`{block_counts['sha256']}`"],
            ],
        )
    )
    lines.extend(["", "기사 파일의 열 (두 버전이 같다):", ""])
    lines.extend(format_markdown_table(["열", "자료형"], [[f"`{name}`", dtype] for name, dtype in version_all["columns"].items()]))
    lines.extend(["", "블록별 기사 수 파일의 열 (기사가 없는 블록도 0 으로 들어 있다):", ""])
    lines.extend(format_markdown_table(["열", "자료형"], [[f"`{name}`", dtype] for name, dtype in block_counts["columns"].items()]))
    lines.append("")
    return lines


def build_news_validation_section(news_validation_summary: dict[str, Any] | None) -> list[str]:
    """C. 검증(뉴스): 계산 일관성 확인과 Table 4 형식의 블록당 기사 수 분포."""
    lines = ["## 8. C. 검증 — 블록당 기사 수 분포 (논문 Table 4 형식)", ""]
    if news_validation_summary is None:
        lines.extend(["아직 하지 않음 (B-2 뒤에 실행한다).", ""])
        return lines
    samples = news_validation_summary["samples"]
    paper_percent = news_validation_summary["paper_full_sample_percent"]

    lines.append(f"**판정: {news_validation_summary['status']}** (계산 일관성 기준).")
    lines.append("")
    lines.append(
        f"논문 Table 4 는 {' + '.join(news_validation_summary['paper_sources'])} 를 합친 "
        f"{format_count(news_validation_summary['paper_n_articles_total'])}건으로 만든 표다. 이 데이터는 CryptoPanic 만이므로 "
        "**논문 값과 차이가 나는 것이 정상이다.** 그래서 논문 값과의 차이로 판정하지 않고, 아래의 계산 일관성 항목으로만 판정했다."
    )
    lines.extend(["", "### 8.1 계산 일관성", ""])
    lines.extend(
        format_markdown_table(
            ["확인 항목", "결과"],
            [[check_name, "통과" if is_passed else "**실패**"] for check_name, is_passed in news_validation_summary["consistency_checks"].items()],
        )
    )
    lines.extend(["", "### 8.2 블록당 기사 수 분포 (%)", ""])
    sample_order = [("btc_full", "(a) BTC 전체 기간"), ("btc_test", "(a) BTC 테스트"), ("all_full", "(b) 전체 전체 기간"), ("all_test", "(b) 전체 테스트")]
    distribution_rows = []
    for bin_index, bin_label in enumerate(news_validation_summary["bin_labels"]):
        distribution_rows.append(
            [bin_label.replace(">=", "≥"), f"{paper_percent[bin_label]:.2f}"]
            + [f"{samples[sample_key]['distribution'][bin_index]['percent']:.2f}" for sample_key, _ in sample_order]
        )
    distribution_rows.append(["블록 수", "—"] + [format_count(samples[sample_key]["n_blocks"]) for sample_key, _ in sample_order])
    distribution_rows.append(
        ["기사 수", format_count(news_validation_summary["paper_n_articles_total"])]
        + [format_count(samples[sample_key]["n_articles"]) for sample_key, _ in sample_order]
    )
    distribution_rows.append(["블록당 평균 기사 수", "—"] + [f"{samples[sample_key]['mean_articles_per_block']:.2f}" for sample_key, _ in sample_order])
    distribution_rows.append(["블록당 최대 기사 수", "—"] + [format_count(samples[sample_key]["max_articles_per_block"]) for sample_key, _ in sample_order])
    lines.extend(format_markdown_table(["기사 수", "논문 (전체 표본)"] + [label for _, label in sample_order], distribution_rows))
    max_difference = news_validation_summary["max_abs_difference_from_paper_percent_points"]
    zero_bin_index = 0
    lines.extend(
        [
            "",
            "- 논문 값과의 차이(참고): 전체 기간 표본에서 구간별 차이의 최댓값은 "
            f"(a) {max_difference['btc_full']:.2f}%p, (b) {max_difference['all_full']:.2f}%p 다. "
            "(a) 는 BTC 태그가 붙은 기사만 세므로 기사 수가 적고 0건 블록이 많다.",
            "- 0건 블록의 비율: "
            + ", ".join(
                f"{label} {samples[sample_key]['distribution'][zero_bin_index]['percent']:.2f}%"
                for sample_key, label in sample_order
            )
            + ". 테스트 구간에는 기사 밀도가 낮은 기간 끝 구간(6.3절)이 들어 있다.",
            "",
        ]
    )
    return lines


def build_assumption_section(
    config: dict[str, Any], summaries: dict[str, dict[str, Any] | None]
) -> list[str]:
    """구현 과정에서 정한 가정과 연구자가 정한 사항의 목록."""
    market_config = config["market"]
    validation_config = config["validation"]
    tolerance = validation_config["table_1_tolerance"]
    news_config = config["news"]
    lines = ["## 9. 가정 목록", "", "### 9.1 연구자가 정한 것", ""]
    lines.extend(
        [
            f"- 시장 데이터는 {market_config['exchange']} {market_config['market_type']} {market_config['symbol']} (연구자의 가정).",
            "- 기간 끝 타깃은 NaN 으로 두지 않고 기간 밖(2025-06-30) 데이터로 채우며, 그런 행에 `target_uses_post_period` 표시를 단다. 블록 격자는 그대로 둔다.",
            "- Table 1 기준값은 config 에 넣고, 허용 오차를 넘으면 \"추가 검증 필요\"로 표시하고 원인 후보를 적는다.",
            "- 불완전 블록의 처리 규칙과 발행 시각의 시간대는 연구자가 정한다.",
            f"- 발행 시각의 시간대: `{news_config['published_at_timezone']}`"
            + (" (아직 확정 전)" if news_config["published_at_timezone"] is None else " (연구자 확정)")
            + f". 뉴스 결과 파일에 현지 시각 열 `{news_config['local_time_column']['column_name']}` "
            f"({news_config['local_time_column']['timezone']})을 추가한다. 이 열은 보기 위한 것이고 블록 배정은 UTC 시각으로 한다.",
            "",
            "### 9.2 구현 과정에서 정한 것 (연구자가 승인한 기본값)",
            "",
            "- 캔들은 open_time 기준으로 블록에 넣는다. 블록은 [hh:00, hh:30), [hh:30, hh+1:00) 이다.",
            "- 1분 로그수익률은 직전 캔들 종가 대비로, 블록 경계를 넘어 이어서 계산한다. 기간 첫 분은 2023-10-31 23:59 종가를 쓴다.",
            "- bv 는 같은 블록 안의 인접 쌍만 쓰고, 표본 수 보정 n/(n−1) 은 하지 않는다.",
            "- 빠진 분이 있어도 가격을 채우지 않고, 빠진 분을 건너뛴 수익률은 그대로 두되 목록으로 보고한다.",
            "- 캔들이 하나도 없는 블록도 격자에 행으로 남긴다 (n_obs = 0).",
            "- rv = 0 또는 bv = 0 이면 값은 그대로 두고 로그 열만 NaN 으로 둔다.",
            f"- Table 1 허용 오차: 평균·표준편차·중앙값 ±{tolerance['mean']}, 왜도·초과첨도 ±{tolerance['skewness']}. 최솟값·최댓값은 참고용.",
            "- 초과첨도와 왜도는 표본 보정 추정량, 표준편차는 n−1 로 나눈 값.",
            "- 기간의 끝은 2025-06-30 00:00:00 UTC 미만.",
            "- 뉴스 저장소는 커밋을 고정하고, 받은 파일을 git 해시로 대조한다. 압축은 `data/interim` 에 풀고 `data/raw` 는 건드리지 않는다.",
            "- 중복 제거는 전체 기사에서 먼저 하고(같은 ID, 또는 같은 제목 + 같은 발행 시각), 가장 작은 기사 id 를 남기며 코인 목록은 합친다. 그다음 (a) 를 만든다.",
            "- 블록 배정은 발행 시각 기준이다. 기사는 발행 시각이 [블록 시작, 블록 끝) 에 드는 블록에만 넣는다.",
            "- description 은 있는 기사에만 남기고 없으면 결측으로 둔다.",
            "",
            "### 9.3 B-1·B-2·검증을 하면서 새로 정한 것",
            "",
            f"- 입력 변수·타깃의 재계산 대조는 열마다 가장 큰 차이를 그 열 절댓값의 중앙값으로 나눈 값이 "
            f"{validation_config['market_recheck_relative_tolerance']:.0e} 이하면 일치로 본다 (더하는 순서가 달라 생기는 부동소수점 오차만 허용).",
            "- 뉴스는 CSV 를 기준으로 읽고, SQL 덤프는 자료형 확인과 CSV 에 없는 수집 경로 표시(api 열)를 읽는 데에만 쓴다.",
            "- 시간대 대조 표본은 config 의 규칙으로 고르고(난수 없음), 조회 결과를 `data/interim` 에 저장해 다시 실행해도 같은 결과를 쓴다. "
            "조회에 실패한 건도 저장하므로, 새로 조회하려면 그 폴더를 지워야 한다.",
            "- 원문 페이지의 발행 시각은 시간대가 붙어 있는 것만 근거로 쓴다.",
            "- 중복 판정의 \"같은 제목\"은 글자가 완전히 같은 경우다 (대소문자·공백을 고쳐 맞추지 않는다).",
            "- 중복으로 없앤 기사의 코인은 남긴 기사의 목록에 합치고, 투표 수는 남긴 기사의 값을 쓴다.",
            "- description 이 빈 문자열이거나 공백뿐이면 결측으로 본다.",
            f"- 코인 목록(`{news_config['coin_list_column']}`)은 코인 코드를 알파벳순으로 담고, 투표·라벨 열에는 `{news_config['vote_column_prefix']}` 를 앞에 붙인다.",
            "- 기사 파일은 발행 시각, 기사 id 순으로 정렬한다. 버전 (a) 는 버전 (b) 에서 BTC 가 코인 목록에 있는 행만 고른 것이다.",
            "- 요청한 필드 외에 `source_domain`(출처), `acquisition_flag`(수집 경로 표시), `n_coins`, `is_btc_tagged`, 블록 열을 함께 넣었다.",
            "",
            "### 9.4 반드시 알고 써야 하는 점",
            "",
            "- **투표·라벨 값은 발행 뒤에 쌓인 누적값이다** (데이터를 받은 2025-12 시점의 값). 발행 시점에는 알 수 없던 정보이므로 예측 변수로 쓰면 미래 정보가 샌다.",
            "- description 이 있는지 여부도 투표 수에 달려 있어(투표 3건 초과 기사에만 있음) 같은 문제가 있다.",
            "- 데이터에는 기사가 cryptopanic 에 실린 시각이 없다. 발행 시각은 출처가 밝힌 시각이다.",
            "",
        ]
    )
    lines.extend(build_embedding_assumption_lines(config, summaries))
    return lines


def build_decision_section(config: dict[str, Any], summaries: dict[str, dict[str, Any] | None]) -> list[str]:
    """연구자의 결정이 필요한 항목."""
    lines = ["## 10. 연구자의 결정이 필요한 항목", ""]
    item_number = 1
    if config["news"]["published_at_timezone"] is None:
        lines.append(
            f"{item_number}. **발행 시각의 시간대 확정.** 5절의 근거를 보고 `config.yaml` 의 `news.published_at_timezone` 을 정한다 "
            "(UTC 로 확정하면 `\"UTC\"`). 정하기 전에는 B-2 를 실행하지 않는다."
        )
        item_number += 1
    market_summary = summaries["market"]
    if market_summary and market_summary["n_incomplete_blocks"] > 0:
        lines.append(f"{item_number}. **불완전 블록 {market_summary['n_incomplete_blocks']}개의 처리 규칙.** 2.3절의 목록을 보고 정한다.")
        item_number += 1
    inspection_summary = summaries["news_inspect"]
    default_lines: list[str] = []
    if inspection_summary:
        ingest_order = inspection_summary["provisional_ingest_order_consistency_if_utc"]
        tail = inspection_summary["provisional_coverage_if_utc"]["tail_after_main_acquisition_path"]
        if ingest_order["flagged_sources"]:
            default_lines.append(
                "**발행 시각이 수집 순서보다 이른 출처** (5.4절: "
                + ", ".join(source["source_domain"] for source in ingest_order["flagged_sources"])
                + "). 기본값: 지시대로 발행 시각 기준으로 그대로 배정한다. `source_domain` 열로 나중에 거를 수 있다."
            )
        default_lines.append(
            f"**기간 끝의 성긴 구간** ({tail['tail_start']} 이후 {tail['n_days_tail']:.1f}일, 6.3절). "
            "기본값: 아무것도 빼지 않고 그대로 둔다."
        )
        default_lines.append(
            "**수집 경로 표시(api 열).** 요청한 필드 목록에는 없지만 위의 성긴 구간을 구분하는 데 쓸 수 있다. "
            "기본값: `acquisition_flag` 열로 남긴다."
        )
    is_processed = summaries["news_process"] is not None
    if default_lines and not is_processed:
        # 아직 처리 전: 결정을 기다리는 항목으로 적는다
        for default_line in default_lines:
            lines.append(f"{item_number}. {default_line}")
            item_number += 1
    embedding_config = config["embedding"]
    waiting_encoder_names = [
        encoder_config["display_name"]
        for encoder_name, encoder_config in embedding_config["encoders"].items()
        if encoder_name not in embedding_config["encoders_to_run"]
    ]
    if summaries["embedding"] and waiting_encoder_names:
        lines.append(
            f"{item_number}. **{'·'.join(waiting_encoder_names)} 인코딩 진행 여부.** 11절의 결과에 문제가 없으면 "
            "`config.yaml` 의 `embedding.encoders_to_run` 에 추가해 같은 방식으로 진행한다."
        )
        item_number += 1
    for encoder_name, encoder_config in embedding_config["encoders"].items():
        if "keep_builtin_normalization" in encoder_config and encoder_config["keep_builtin_normalization"] is None:
            lines.append(
                f"{item_number}. **{encoder_config['display_name']} 의 내장 정규화 단계.** 이 모델은 문장 벡터를 길이 1 로 "
                "정규화하는 단계가 내장되어 있어, \"SentenceTransformer.encode 그대로\"와 \"정규화하지 않은 값으로 저장\"을 "
                f"함께 지킬 수 없다 (11.3절). `embedding.encoders.{encoder_name}.keep_builtin_normalization` 을 "
                "`true`(내장 설정 그대로, 정규화된 벡터) 또는 `false`(정규화 단계만 빼고 첫 토큰 벡터 그대로)로 정한다. "
                "정하기 전에는 이 인코더를 실행하지 않는다."
            )
            item_number += 1
    if item_number == 1:
        lines.append("지금 기다리는 결정이 없다.")
    if default_lines and is_processed:
        # 처리 후: 연구자가 따로 정하지 않아 기본값으로 처리한 항목을 밝혀 둔다
        lines.extend(["", "아래는 연구자가 따로 정하지 않아 **기본값으로 처리한 항목**이다. 바꾸려면 config 를 고치고 다시 실행한다.", ""])
        lines.extend(f"- {default_line}" for default_line in default_lines)
    lines.append("")
    return lines


def format_quantile_label(quantile_text: str) -> str:
    """분위수(예: "0.99")를 보고서의 열 이름으로 바꾼다."""
    quantile = float(quantile_text)
    if quantile == MEDIAN_QUANTILE:
        return "중앙값"
    return f"{quantile * PERCENT:g}분위수"


def build_embedding_precheck_lines(market_precheck: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """11.1 사전 점검: 1분 캔들이 모자란 시장 블록의 수와 목록."""
    expected_obs = market_precheck["expected_obs_per_block"]
    lines = ["### 11.1 사전 점검 — 1분 캔들이 모자란 시장 블록", ""]
    lines.append(
        f"`{config['market']['output_file']}` 의 블록 {format_count(market_precheck['n_blocks'])}개 가운데 "
        f"1분 캔들이 {expected_obs}개 미만인 블록: **{format_count(market_precheck['n_incomplete_blocks'])}개**"
    )
    lines.append("")
    if market_precheck["incomplete_blocks"]:
        lines.extend(
            format_markdown_table(
                ["블록 시작 (UTC)", "1분 캔들 수"],
                [[block["block_start_utc"], block["n_obs"]] for block in market_precheck["incomplete_blocks"]],
            )
        )
        lines.extend(["", "처리 방법은 정하지 않았다. 연구자의 결정을 기다린다.", ""])
    else:
        lines.extend(["해당 블록이 없어 적을 날짜와 캔들 개수가 없다 (2.3절과 같은 결과다). 아무 처리도 하지 않았다.", ""])
    return lines


def build_embedding_title_check_lines(title_check: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """11.2 제목 점검: 빈 제목, 같은 제목, 인코더별 토큰 길이 분포."""
    blank_titles = title_check["blank_titles"]
    duplicate_titles = title_check["duplicate_titles"]
    max_length = title_check["max_length"]
    n_articles = title_check["n_articles"]
    lines = ["### 11.2 제목 점검", ""]
    lines.extend(
        [
            f"- 제목이 결측인 기사: {format_count(blank_titles['n_missing'])}건",
            f"- 제목이 비어 있거나 공백뿐인 기사: {format_count(blank_titles['n_empty_or_whitespace_only'])}건",
            f"- 같은 제목(글자가 완전히 같음)을 가진 기사: {format_count(duplicate_titles['n_articles_with_shared_title'])}건 "
            f"(두 번 이상 나오는 제목 {format_count(duplicate_titles['n_titles_shared_by_multiple_articles'])}개, "
            f"서로 다른 제목 {format_count(duplicate_titles['n_unique_titles'])}개). 제거하지 않았다.",
            "",
            f"토큰 길이 (인코더별, 문장 앞뒤의 특수 토큰을 포함한 수). max_length = {max_length} 를 넘는 제목은 뒤쪽이 잘린다:",
            "",
        ]
    )
    quantile_texts = list(next(iter(title_check["token_lengths_by_encoder"].values()))["quantiles"])
    lines.extend(
        format_markdown_table(
            ["인코더", "특수 토큰", *[format_quantile_label(text) for text in quantile_texts], "최댓값", "잘리는 기사", "비율"],
            [
                [
                    config["embedding"]["encoders"][encoder_name]["display_name"],
                    f"{token_lengths['n_special_tokens']}개",
                    *[f"{token_lengths['quantiles'][text]:g}" for text in quantile_texts],
                    token_lengths["max"],
                    f"{format_count(token_lengths['n_truncated'])}건",
                    f"{token_lengths['n_truncated'] / n_articles * PERCENT:.2f}%",
                ]
                for encoder_name, token_lengths in title_check["token_lengths_by_encoder"].items()
            ],
        )
    )
    lines.append("")
    return lines


def build_embedding_setting_lines(embedding_summary: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """11.3 인코더 설정, 모델 파일, 실행 환경."""
    settings = embedding_summary["settings"]
    environment = embedding_summary["environment"]
    lines = ["### 11.3 설정과 실행 환경", ""]
    lines.extend(
        format_markdown_table(
            ["인코더", "모델 ID", "revision (commit)", "읽는 방식", "문장 벡터 추출", "상태"],
            [
                [
                    encoder_summary["display_name"],
                    f"`{encoder_summary['model_id']}`",
                    f"`{encoder_summary['revision']}`",
                    LOADER_LABELS[encoder_summary["loader"]],
                    POOLING_LABELS[encoder_summary["pooling"]],
                    "인코딩함" if encoder_summary["is_run"] else "아직 하지 않음",
                ]
                for encoder_summary in embedding_summary["encoders"].values()
            ],
        )
    )
    lines.extend(
        [
            "",
            f"- 입력 텍스트: `{settings['text_column']}` 열만 쓴다 (description 은 쓰지 않는다).",
            f"- max_length = {settings['max_length']} (특수 토큰 포함), 배치 크기 {settings['batch_size']}.",
            "- 모델은 eval 모드에서 그래디언트 없이 실행했다. 난수는 쓰지 않는다.",
            f"- 벡터는 정규화하지 않은 원래 값을 {settings['vector_dtype']} 로 저장한다.",
            f"- 실행 장치: {environment['device'].upper()}, torch 스레드 {environment['torch_num_threads']}개, "
            f"Python {environment['python_version']}.",
            "- 라이브러리 버전: "
            + ", ".join(f"{name} {version}" for name, version in environment["package_versions"].items())
            + ".",
            "",
        ]
    )
    for encoder_name, encoder_config in config["embedding"]["encoders"].items():
        if "keep_builtin_normalization" in encoder_config and encoder_config["keep_builtin_normalization"] is None:
            lines.extend(
                [
                    f"**{encoder_config['display_name']} 은 결정을 기다린다.** 이 모델의 내장 설정은 "
                    "Transformer → 첫 토큰 추출 → L2 정규화 의 세 단계이고, 내장 최대 길이는 512 다. "
                    "\"encode 그대로\" 쓰면 길이 1 로 정규화된 벡터가 나오므로 \"정규화하지 않은 값으로 저장\"과 맞지 않는다 (10절).",
                    "",
                ]
            )
    for encoder_summary in embedding_summary["encoders"].values():
        if not encoder_summary["is_run"]:
            continue
        lines.extend([f"{encoder_summary['display_name']} 의 모델 파일 (`{encoder_summary['model_dir']}`):", ""])
        lines.extend(
            format_markdown_table(
                ["파일", "바이트", "대조한 해시", "SHA-256"],
                [
                    [record["path"], format_count(record["size_bytes"]), record["verified_by"], f"`{record['sha256']}`"]
                    for record in encoder_summary["model_files"]
                ],
            )
        )
        lines.extend(["", "가중치는 safetensors 파일만 받았고, 실행 중에는 인터넷을 조회하지 않고 이 폴더의 파일만 읽는다.", ""])
    return lines


def build_embedding_output_lines(embedding_summary: dict[str, Any]) -> list[str]:
    """11.4 결과 파일과 인코더별 검증 표."""
    settings = embedding_summary["settings"]
    run_summaries = [summary for summary in embedding_summary["encoders"].values() if summary["is_run"]]
    lines = ["### 11.4 결과 파일", ""]
    lines.extend(
        format_markdown_table(
            ["파일", "행 수", "서로 다른 제목", "바이트", "SHA-256"],
            [
                [
                    f"`{summary['output_file']}`",
                    format_count(summary["n_articles"]),
                    format_count(summary["n_unique_titles"]),
                    format_count(summary["output_size_bytes"]),
                    f"`{summary['output_sha256']}`",
                ]
                for summary in run_summaries
            ],
        )
    )
    lines.extend(
        [
            "",
            f"- 열: `{settings['article_id_column']}` (int64, 값은 기사 파일의 `{settings['source_id_column']}` 와 같다), "
            f"`{settings['vector_column']}` (길이 {settings['embedding_dimension']} 의 고정 길이 {settings['vector_dtype']} 배열).",
            f"- 행 순서는 `{embedding_summary['source_file']}` 와 같다. "
            f"(a) `{embedding_summary['subset_file']}` 는 다시 인코딩하지 않고 `{settings['article_id_column']}` 로 연결한다.",
            "",
        ]
    )
    for summary in run_summaries:
        validation = summary["validation"]
        vector_summary = validation["vector_summary"]
        lines.extend([f"### 11.5 검증 — {summary['display_name']} — {validation['status']}", ""])
        lines.extend(
            format_markdown_table(
                ["항목", "확인한 것", "판정", "근거"],
                [[check["key"], check["name"], check["status"], check["detail"]] for check in validation["checks"]],
            )
        )
        lines.extend(
            [
                "",
                f"벡터 값의 크기 (참고): 벡터 길이(L2)의 평균 {vector_summary['mean_l2_norm']:.3f}, "
                f"원소의 절댓값 평균 {vector_summary['mean_abs_value']:.3f}, "
                f"최솟값 {vector_summary['min_value']:.3f}, 최댓값 {vector_summary['max_value']:.3f}.",
                "",
            ]
        )
    return lines


def build_embedding_section(embedding_summary: dict[str, Any] | None, config: dict[str, Any]) -> list[str]:
    """D. 뉴스 임베딩: 사전 점검, 제목 점검, 설정·환경, 결과 파일, 검증."""
    lines = ["## 11. D. 뉴스 임베딩", ""]
    if embedding_summary is None:
        lines.extend(["아직 하지 않음.", ""])
        return lines
    lines.append(
        f"기사 제목을 인코더에 넣어 기사 1건당 {embedding_summary['settings']['embedding_dimension']}차원 벡터를 만든다. "
        f"대상은 `{embedding_summary['source_file']}` 의 {format_count(embedding_summary['n_articles'])}건이고, "
        "기존 결과 파일은 읽기만 한다."
    )
    lines.append("")
    lines.extend(build_embedding_precheck_lines(embedding_summary["market_precheck"], config))
    lines.extend(build_embedding_title_check_lines(embedding_summary["title_check"], config))
    lines.extend(build_embedding_setting_lines(embedding_summary, config))
    lines.extend(build_embedding_output_lines(embedding_summary))
    return lines


def build_embedding_assumption_lines(
    config: dict[str, Any], summaries: dict[str, dict[str, Any] | None]
) -> list[str]:
    """9.5 임베딩 단계의 가정: 논문에 없어 정한 값과, 구현하면서 정한 것."""
    embedding_config = config["embedding"]
    encoders = embedding_config["encoders"]
    verification_config = embedding_config["verification"]
    process_summary = summaries["news_process"]
    description_note = (
        f" (description 결측률 {process_summary['version_all']['missing_rate_description_percent']:.2f}%)"
        if process_summary
        else ""
    )
    return [
        "### 9.5 임베딩 단계의 가정",
        "",
        "논문에 명시되지 않아 연구자가 정한 것:",
        "",
        f"- CryptoBERT 의 모델 ID: 논문에 명시되지 않음 → `{encoders['cryptobert']['model_id']}` 로 가정.",
        f"- FinBERT 의 모델 ID: 논문에 명시되지 않음 → `{encoders['finbert']['model_id']}` 로 가정.",
        "- 문장 벡터 추출 방식: 논문에 명시되지 않음 → CryptoBERT·FinBERT 는 마지막 은닉층의 토큰 평균, "
        "FinLang 은 내장된 첫 토큰 방식.",
        f"- 입력 텍스트: 논문에 명시되지 않음 → 제목만 사용{description_note}.",
        f"- max_length = {embedding_config['max_length']}.",
        "",
        "구현하면서 정한 것:",
        "",
        "- 모델 revision 은 2026-11-30 시점 main 의 commit 으로 고정했다 (config 에 적은 값).",
        "- 토큰 평균에는 문장 앞뒤의 특수 토큰도 들어간다 (attention_mask 가 1 인 모든 자리). max_length 는 특수 토큰을 포함한 수다.",
        f"- 벡터는 모델이 내는 자료형({embedding_config['vector_dtype']}) 그대로 저장한다.",
        f"- 서로 다른 제목만 한 번씩 인코딩한다. 제목을 토큰 길이순으로 줄 세워 {embedding_config['batch_size']}건씩 넣고, "
        "배치 안에서 가장 긴 제목에 맞춰 패딩한다.",
        f"- 임베딩 파일의 식별자 열 이름은 지시대로 `{embedding_config['article_id_column']}` 이고, 값은 기사 파일의 "
        f"`{embedding_config['source_id_column']}` 다 (기존 파일의 열 이름은 바꾸지 않았다).",
        f"- 검증 (iii) 의 표본 {verification_config['n_sample_articles']}건은 난수 대신 기사 id 의 해시 순서로 고른다 "
        "(\"난수 미사용\" 규칙을 지키면서 매번 같은 기사를 뽑기 위해서다).",
        "- 검증 (v) 는 두 번째 실행에서 처음부터 다시 인코딩해 첫 실행의 파일과 비교한다. 그 뒤의 실행은 "
        "설정·입력·모델·라이브러리 버전이 그대로면 인코딩을 건너뛴다.",
        "- 검증 (vii) 은 임베딩 단계를 넣기 전의 parquet 해시(config 에 적은 값)와 비교한다.",
        "- 모델 파일은 `data/interim` 에 두고 해시로 대조한다. 가중치는 safetensors 만 쓴다.",
        f"- 실행 장치는 {embedding_config['device'].upper()} 다 (이 환경에는 GPU 가 없다).",
        "",
    ]


def build_probe_appendix(probe_summary: dict[str, Any]) -> list[str]:
    """부록: 원문 대조의 건별 결과."""
    lines = ["## 부록 A. 원문 대조 건별 결과", ""]
    lines.extend(
        format_markdown_table(
            ["기사 id", "경로", "도메인", "데이터 표기", "원문 표기", "차이(초)", "판정", "주소"],
            [
                [
                    row["news_id"],
                    row["acquisition_flag"],
                    row["probe_domain"],
                    row["published_at_text"],
                    row["source_published_raw"] or f"— ({row['reason']})",
                    "—" if row["difference_seconds"] is None else f"{row['difference_seconds']:.0f}",
                    row["outcome"],
                    ("추정: " if row["url_kind"] != "source_url_in_data" else "") + row["probe_url"],
                ]
                for row in probe_summary["results"]
            ],
        )
    )
    lines.append("")
    return lines


def build_data_report(config: dict[str, Any], project_root: Path) -> Path:
    """지금까지 실행한 단계의 요약을 모아 reports/data_report.md 를 쓰고 그 경로를 돌려준다."""
    stage_names = [
        "market",
        "market_validation",
        "news_download",
        "news_extract",
        "news_inspect",
        "news_timezone_probe",
        "news_process",
        "news_validation",
        "embedding",
    ]
    summaries = {
        stage_name: read_optional_stage_summary(config, project_root, stage_name)
        for stage_name in stage_names
    }

    report_lines = [
        "# 데이터 보고서 — 30분 비트코인 변동성 예측 레플리케이션",
        "",
        "이 파일은 `run_pipeline.py` 가 단계별 요약에서 자동으로 만든다. 직접 고치지 말고 파이프라인을 다시 실행한다.",
        "",
    ]
    report_lines.extend(build_status_section(config, summaries))
    if summaries["market"]:
        report_lines.extend(build_market_section(summaries["market"], config))
    if summaries["market_validation"]:
        report_lines.extend(build_market_validation_section(summaries["market_validation"]))
    if summaries["news_inspect"] and summaries["news_download"] and summaries["news_extract"]:
        report_lines.extend(
            build_news_structure_section(
                summaries["news_inspect"], summaries["news_download"], summaries["news_extract"], config
            )
        )
    if summaries["news_inspect"] and summaries["news_timezone_probe"]:
        report_lines.extend(
            build_timezone_section(summaries["news_inspect"], summaries["news_timezone_probe"], config)
        )
    if summaries["news_inspect"]:
        report_lines.extend(build_provisional_count_section(summaries["news_inspect"], config))
    report_lines.extend(build_news_process_section(summaries["news_process"], config))
    report_lines.extend(build_news_validation_section(summaries["news_validation"]))
    report_lines.extend(build_assumption_section(config, summaries))
    report_lines.extend(build_decision_section(config, summaries))
    report_lines.extend(build_embedding_section(summaries["embedding"], config))
    if summaries["news_timezone_probe"]:
        report_lines.extend(build_probe_appendix(summaries["news_timezone_probe"]))

    reports_dir = resolve_project_path(project_root, config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / REPORT_FILE_NAME
    report_path.write_text("\n".join(report_lines).rstrip("\n") + "\n", encoding="utf-8")
    return report_path
