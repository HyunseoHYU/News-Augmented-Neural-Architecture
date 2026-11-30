"""데이터 파이프라인 전체 실행 진입점.

사용법 (프로젝트 루트에서):
    .venv/bin/python run_pipeline.py --stage all
    .venv/bin/python run_pipeline.py --stage market

단계:
    market        A. 시장 데이터 (다운로드 → 30분 블록 → 타깃)
    news_inspect  B-1. 뉴스 다운로드·압축 해제·구조 조사·시간대 근거 수집
    news_process  B-2. 뉴스 변환·기간 필터·중복 제거·블록 배정 (시간대 확정 뒤에만 실행된다)
    validate      C. 검증 (시장: 블록 수·Table 1·입력 변수와 타깃의 재계산 대조, 뉴스: Table 4 형식의 블록당 기사 수 분포)
    embed         D. 뉴스 임베딩 (제목 점검 → 인코더별 인코딩 → 임베딩 검증). 기존 결과 파일은 읽기만 한다
    report        지금까지의 단계 요약으로 reports/data_report.md 를 다시 만든다
    all           위 단계를 순서대로 실행하되, 연구자의 결정이 필요한 지점에서 멈춘다

종료 코드: 0 = 끝까지 실행, 2 = 연구자의 조치·결정이 필요해 멈춤 (보고서는 그때까지의 내용으로 만든다)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# 어느 폴더에서 실행해도 src 패키지를 찾도록 이 파일이 있는 폴더를 모듈 경로에 넣는다
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config, write_stage_summary  # noqa: E402
from src.market_blocks import build_market_blocks  # noqa: E402
from src.news_download import download_news_files  # noqa: E402
from src.news_extract import extract_news_archives  # noqa: E402
from src.news_inspect import run_news_inspection  # noqa: E402
from src.news_process import run_news_process  # noqa: E402
from src.news_timezone_probe import run_timezone_probe  # noqa: E402
from src.pipeline_gates import UserActionRequired, require_confirmed_timezone  # noqa: E402
from src.report import build_data_report  # noqa: E402
from src.validation import run_market_validation, run_news_validation  # noqa: E402

logger = logging.getLogger("run_pipeline")

STAGE_NAMES = ["market", "news_inspect", "news_process", "validate", "embed", "report", "all"]
# 연구자의 조치가 필요해 멈췄을 때의 종료 코드 (오류 종료 1 과 구분한다)
EXIT_CODE_USER_ACTION_REQUIRED = 2


def run_market_stage(config: dict[str, Any]) -> dict[str, Any]:
    """A. 시장 데이터 단계를 실행하고 요약을 저장한다."""
    market_summary = build_market_blocks(config, PROJECT_ROOT)
    write_stage_summary(config, PROJECT_ROOT, "market", market_summary)
    logger.info(
        "시장 단계 완료: 블록 %d개, 불완전 블록 %d개, 기간 내 빠진 분 %d개",
        market_summary["n_blocks"],
        market_summary["n_incomplete_blocks"],
        len(market_summary["missing_minutes_in_period_utc"]),
    )
    return market_summary


def run_news_inspect_stage(config: dict[str, Any]) -> dict[str, Any]:
    """B-1. 뉴스 원본을 내려받아 풀고 구조를 조사한다 (변환·필터는 하지 않는다)."""
    # 1) 고정 커밋의 원본 파일을 받고 검증한다
    download_summary = download_news_files(config, PROJECT_ROOT)
    write_stage_summary(config, PROJECT_ROOT, "news_download", download_summary)
    # 2) RAR 을 data/interim 아래에 푼다
    extraction_summary = extract_news_archives(config, PROJECT_ROOT)
    write_stage_summary(config, PROJECT_ROOT, "news_extract", extraction_summary)
    logger.info("뉴스 원본 준비 완료: 압축 %d개 해제", len(extraction_summary["archives"]))
    # 3) 파일 형식, 표·필드 구조, 기사-코인 연결, 발행 시각 표기를 조사한다
    inspection_summary = run_news_inspection(config, PROJECT_ROOT)
    write_stage_summary(config, PROJECT_ROOT, "news_inspect", inspection_summary)
    # 4) 시간대 근거: 표본 기사의 원문 페이지가 밝힌 발행 시각과 대조한다
    timezone_probe_summary = run_timezone_probe(config, PROJECT_ROOT)
    write_stage_summary(config, PROJECT_ROOT, "news_timezone_probe", timezone_probe_summary)
    probe_counts = timezone_probe_summary["summary"]
    logger.info(
        "시간대 대조: 표본 %d건 중 확인 가능 %d건 (일치 %d, 불일치 %d), 확인 불가 %d건",
        probe_counts["n_selected"],
        probe_counts["n_verifiable"],
        probe_counts["n_match"],
        probe_counts["n_mismatch"],
        probe_counts["n_unverifiable"],
    )
    return inspection_summary


def run_news_process_stage(config: dict[str, Any]) -> dict[str, Any]:
    """B-2. 뉴스를 변환·필터·중복 제거하고 블록에 배정해 결과 파일을 저장한다."""
    # 시간대가 확정되지 않았으면 여기서 멈춘다 (아무것도 변환하지 않는다)
    require_confirmed_timezone(config)
    process_summary = run_news_process(config, PROJECT_ROOT)
    write_stage_summary(config, PROJECT_ROOT, "news_process", process_summary)
    logger.info(
        "뉴스 처리 완료: (b) 전체 %d건, (a) BTC %d건, 중복 제거 %d건",
        process_summary["version_all"]["n_articles"],
        process_summary["version_btc"]["n_articles"],
        process_summary["n_removed_same_id"]
        + process_summary["n_removed_same_title_and_published_at"],
    )
    return process_summary


def run_news_validate_stage(config: dict[str, Any]) -> dict[str, Any]:
    """C. 뉴스 검증(Table 4 형식 분포와 계산 일관성)을 실행하고 요약을 저장한다."""
    news_validation_summary = run_news_validation(config, PROJECT_ROOT)
    write_stage_summary(config, PROJECT_ROOT, "news_validation", news_validation_summary)
    logger.info("뉴스 검증: %s", news_validation_summary["status"])
    return news_validation_summary


def has_news_outputs(config: dict[str, Any]) -> bool:
    """뉴스 결과 파일 3개가 모두 있는지 확인한다 (뉴스 검증을 실행할 수 있는지)."""
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    news_config = config["news"]
    return all(
        (processed_dir / news_config[file_key]).exists()
        for file_key in ("output_file_all", "output_file_btc", "output_file_block_counts")
    )


def run_validate_stage(config: dict[str, Any]) -> dict[str, Any]:
    """C. 시장 검증(블록 수, Table 1, 입력 변수·타깃의 재계산 대조)을 실행하고 요약을 저장한다."""
    market_validation_summary = run_market_validation(config, PROJECT_ROOT)
    write_stage_summary(
        config, PROJECT_ROOT, "market_validation", market_validation_summary
    )
    logger.info(
        "시장 검증: 전체 블록 %s, 테스트 블록 %s, Table 1 %s, 입력 변수·타깃 재계산 대조 %s",
        market_validation_summary["block_counts"]["total_status"],
        market_validation_summary["block_counts"]["test_status"],
        market_validation_summary["table_1"]["status"],
        market_validation_summary["definition_recheck"]["status"],
    )
    return market_validation_summary


def run_embed_stage(config: dict[str, Any]) -> dict[str, Any]:
    """D. 뉴스 임베딩 단계를 실행하고 요약을 저장한다."""
    # torch·transformers 는 이 단계에서만 쓰므로 여기서 불러온다 (다른 단계는 이 패키지 없이도 돈다)
    from src.embed_stage import run_embedding_stage

    embedding_summary = run_embedding_stage(config, PROJECT_ROOT)
    write_stage_summary(config, PROJECT_ROOT, "embedding", embedding_summary)
    for encoder_name, encoder_summary in embedding_summary["encoders"].items():
        if encoder_summary["is_run"]:
            logger.info(
                "임베딩 %s: %d건, 검증 %s",
                encoder_name,
                encoder_summary["n_articles"],
                encoder_summary["validation"]["status"],
            )
        else:
            logger.info("임베딩 %s: 아직 실행하지 않음 (embedding.encoders_to_run 에 없음)", encoder_name)
    return embedding_summary


def run_report_stage(config: dict[str, Any]) -> Path:
    """지금까지 저장된 단계 요약으로 보고서를 만든다."""
    report_path = build_data_report(config, PROJECT_ROOT)
    logger.info("보고서 작성: %s", report_path.relative_to(PROJECT_ROOT))
    return report_path


def parse_arguments() -> argparse.Namespace:
    """명령행 인자를 읽는다."""
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.yaml",
        help="설정 파일 경로 (기본: 프로젝트 루트의 config.yaml)",
    )
    argument_parser.add_argument(
        "--stage", choices=STAGE_NAMES, default="all", help="실행할 단계"
    )
    return argument_parser.parse_args()


def main() -> None:
    """설정을 읽고 요청한 단계를 실행한다."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    arguments = parse_arguments()
    config = load_config(arguments.config)

    required_action = None
    try:
        if arguments.stage in ("market", "all"):
            run_market_stage(config)
        if arguments.stage in ("validate", "all"):
            run_validate_stage(config)
        if arguments.stage in ("news_inspect", "all"):
            run_news_inspect_stage(config)
        if arguments.stage in ("news_process", "all"):
            # 정지 지점: 시간대를 연구자가 확정하기 전에는 이 단계가 실행을 거부한다
            run_news_process_stage(config)
        if arguments.stage in ("validate", "all"):
            if has_news_outputs(config):
                run_news_validate_stage(config)
            else:
                logger.info("뉴스 결과 파일이 아직 없어 뉴스 검증은 건너뜀")
        if arguments.stage in ("embed", "all"):
            if has_news_outputs(config):
                run_embed_stage(config)
            else:
                logger.info("뉴스 결과 파일이 아직 없어 임베딩은 건너뜀")
    except UserActionRequired as user_action:
        # 오류가 아니라 의도된 정지: 아래에서 보고서를 만든 뒤 안내하고 끝낸다
        required_action = user_action

    if arguments.stage in ("report", "all"):
        run_report_stage(config)
    if required_action is not None:
        logger.warning("정지 — 연구자 조치 필요: %s", required_action)
        sys.exit(EXIT_CODE_USER_ACTION_REQUIRED)


if __name__ == "__main__":
    main()
