"""사용자의 조치나 결정이 있어야 다음 단계로 갈 수 있는 지점(정지 지점)을 표현하는 모듈."""

from __future__ import annotations

from typing import Any


class UserActionRequired(RuntimeError):
    """사용자가 무언가를 설치·확인·결정해야 파이프라인을 이어갈 수 있을 때 내는 예외.

    코드의 오류가 아니라 의도된 정지이므로, 진입점에서 잡아 안내문만 보여주고 끝낸다.
    """


def require_confirmed_timezone(config: dict[str, Any]) -> str:
    """사용자가 확정한 발행 시각의 시간대를 돌려준다. 아직 비어 있으면 정지한다.

    뉴스의 변환·필터·블록 배정 단계는 반드시 이 함수를 먼저 불러야 한다.
    """
    published_at_timezone = config["news"]["published_at_timezone"]
    if published_at_timezone is None:
        raise UserActionRequired(
            "뉴스 발행 시각의 시간대가 아직 확정되지 않았습니다. "
            "reports/data_report.md 5절의 근거를 확인한 뒤 config.yaml 의 "
            "news.published_at_timezone 을 정해 주세요 (예: \"UTC\"). "
            "확정 전에는 변환·필터 단계를 실행하지 않습니다."
        )
    return published_at_timezone


def require_blank_title_policy(config: dict[str, Any], n_blank_titles: int) -> None:
    """제목이 비어 있는 기사가 있는데 처리 규칙이 정해지지 않았으면 정지한다.

    빈 제목을 어떻게 인코딩할지(빼기, 빈 문자열로 넣기 등)는 임의로 정하지 않는다.
    """
    if n_blank_titles == 0:
        return
    blank_title_policy = config["embedding"]["blank_title_policy"]
    if blank_title_policy is None:
        raise UserActionRequired(
            f"제목이 비어 있는 기사가 {n_blank_titles}건 있습니다. "
            "config.yaml 의 embedding.blank_title_policy 로 처리 규칙을 정해 주세요. "
            "정하기 전에는 인코딩하지 않습니다."
        )
    raise NotImplementedError(
        "embedding.blank_title_policy 는 아직 null(빈 제목이 없을 때)만 지원합니다. "
        "처리 규칙을 정한 뒤 구현을 추가하세요."
    )


def require_encoder_decisions(config: dict[str, Any]) -> None:
    """실행하려는 인코더 가운데 사용자의 결정이 비어 있는 것이 있으면 정지한다.

    지금은 내장 정규화 단계가 있는 인코더(FinLang)의 keep_builtin_normalization 이 해당한다.
    """
    embedding_config = config["embedding"]
    for encoder_name in embedding_config["encoders_to_run"]:
        encoder_config = embedding_config["encoders"][encoder_name]
        if (
            "keep_builtin_normalization" in encoder_config
            and encoder_config["keep_builtin_normalization"] is None
        ):
            raise UserActionRequired(
                f"인코더 {encoder_name} 의 내장 정규화 단계를 유지할지 정해지지 않았습니다. "
                f"config.yaml 의 embedding.encoders.{encoder_name}.keep_builtin_normalization 을 "
                "true 또는 false 로 정해 주세요. 정하기 전에는 이 인코더를 실행하지 않습니다."
            )
