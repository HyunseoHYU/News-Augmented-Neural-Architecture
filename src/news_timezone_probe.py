"""B-1. 발행 시각의 시간대 근거를 모으는 모듈: 원문 페이지가 밝힌 발행 시각과 대조한다.

방법: 기간 내 기사 가운데 정해진 규칙으로 표본을 고르고, 원문 페이지의 메타데이터에서
시간대(Z 또는 +hh:mm)가 붙은 발행 시각을 읽어 UTC 로 바꾼 뒤, 데이터의 발행 시각 표기와 비교한다.
표기가 UTC 라면 두 값의 차이는 0 이어야 하고, 다른 시간대라면 그 시간대만큼 차이가 난다.

받아 온 결과는 data/interim 에 기사별 JSON 으로 저장한다. 다시 실행하면 저장된 결과를 쓰므로
같은 결과가 나온다 (새로 받으려면 그 폴더를 지운다). 데이터를 변환하거나 거르지 않는다.
"""

from __future__ import annotations

import datetime
import json
import logging
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests

from src.config_loader import get_period_bounds
from src.news_extract import get_interim_news_dir
from src.news_ingest_order import compute_ingest_order_residual_minutes
from src.news_inspect import select_in_period
from src.news_loader import parse_published_at_naive, read_news_table, read_sql_dump_news_flags

logger = logging.getLogger(__name__)

URL_KIND_FROM_DATA = "source_url_in_data"
URL_KIND_GUESSED = "guessed_from_title"
OUTCOME_MATCH = "일치"
OUTCOME_MISMATCH = "불일치"
OUTCOME_UNVERIFIABLE = "확인 불가"
HTTP_STATUS_OK = 200
SECONDS_PER_HOUR = 3600.0
WEB_SCHEMES = ("http://", "https://")
WWW_PREFIX = "www."

# 원문 페이지에서 발행 시각을 찾는 자리 (위에서부터 먼저 찾은 것을 대표값으로 쓴다)
META_TAG_PATTERN = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
META_ATTRIBUTE_PATTERN = re.compile(r"""([a-zA-Z:_-]+)\s*=\s*["']([^"']*)["']""")
META_PUBLISHED_TIME_KEYS = ("article:published_time", "og:article:published_time", "datepublished")
JSON_LD_DATE_PUBLISHED_PATTERN = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')
OG_TITLE_KEY = "og:title"
TITLE_TAG_PATTERN = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
# 시간대가 명시된 시각만 인정한다: 끝이 Z 이거나 +hh:mm / -hh:mm / +hhmm
EXPLICIT_OFFSET_PATTERN = re.compile(r"(Z|[+-]\d\d:?\d\d)$")
NON_ALPHANUMERIC_PATTERN = re.compile(r"[^a-z0-9]+")


def get_probe_cache_dir(config: dict[str, Any], project_root: Path) -> Path:
    """원문 대조 결과(기사별 JSON)를 저장하는 폴더를 돌려준다."""
    cache_dir_name = config["news"]["timezone_probe"]["cache_dir_name"]
    return get_interim_news_dir(config, project_root) / cache_dir_name


def extract_url_domain(url: str) -> str:
    """주소에서 도메인을 꺼낸다 (소문자, 맨 앞의 www. 제거)."""
    return urlparse(url).netloc.lower().removeprefix(WWW_PREFIX)


def sort_by_numeric_news_id(article_df: pd.DataFrame, news_id_column: str) -> pd.DataFrame:
    """기사 id 를 숫자로 보고 오름차순으로 정렬한다 (표본을 항상 같은 순서로 고르기 위해)."""
    numeric_news_id = article_df[news_id_column].astype("int64")
    return article_df.iloc[numeric_news_id.argsort(kind="stable")]


def select_articles_with_source_url(
    in_period_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """원문 주소가 데이터에 있는 기사 가운데 표본을 고른다.

    규칙: 원문 주소가 있는 기사가 많은 도메인 상위 N 개 × 설정에 적힌 달마다,
    기사 id 가 가장 작은 기사부터 정해진 수만큼 고른다. 난수는 쓰지 않는다.
    """
    news_config = config["news"]
    column_names = news_config["columns"]
    probe_config = news_config["timezone_probe"]

    # 1) 원문 주소가 웹 주소(http/https)인 기사만 후보로 삼는다
    source_url = in_period_df[column_names["source_url"]]
    candidate_df = in_period_df[source_url.notna() & source_url.str.startswith(WEB_SCHEMES, na=False)]
    candidate_df = candidate_df.assign(
        probe_url=candidate_df[column_names["source_url"]],
        probe_domain=candidate_df[column_names["source_url"]].map(extract_url_domain),
        url_kind=URL_KIND_FROM_DATA,
    )

    # 2) 기사 수가 많은 순(같으면 이름순)으로 상위 도메인을 정한다
    domain_counts = candidate_df["probe_domain"].value_counts()
    domain_ranking = sorted(domain_counts.index, key=lambda domain: (-domain_counts[domain], domain))
    top_domains = domain_ranking[: probe_config["n_top_domains"]]

    # 3) (달, 도메인)마다 기사 id 가 작은 순으로 고른다
    candidate_df = sort_by_numeric_news_id(candidate_df, column_names["news_id"])
    is_selected_scope = candidate_df["probe_domain"].isin(top_domains) & candidate_df[
        "published_year_month"
    ].isin(probe_config["probe_months"])
    return (
        candidate_df[is_selected_scope]
        .groupby(["published_year_month", "probe_domain"], sort=True)
        .head(probe_config["articles_per_month_and_domain"])
    )


def build_guessed_url(url_template: str, cryptopanic_url: str, published_at: pd.Timestamp) -> str:
    """cryptopanic 주소의 제목 부분(슬러그)과 발행 날짜로 원문 주소를 추정한다."""
    # cryptopanic 주소는 ".../<글 번호>/<제목을 줄표로 이은 것>" 으로 끝난다
    title_slug = urlparse(cryptopanic_url).path.rstrip("/").rsplit("/", 1)[-1].lower()
    return url_template.format(
        slug=title_slug,
        yyyy=f"{published_at.year:04d}",
        mm=f"{published_at.month:02d}",
        dd=f"{published_at.day:02d}",
    )


def select_articles_with_guessed_url(
    in_period_df: pd.DataFrame, source_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """원문 주소가 없는 기사 가운데, 주소를 추정할 수 있는 출처의 기사로 표본을 고른다.

    원문 주소가 없는 구간(수집 경로가 다른 구간 포함)의 시간대를 확인하기 위한 것이다.
    규칙: 설정에 적힌 달 × 주소 틀이 있는 출처마다 기사 id 가 작은 순으로 정해진 수만큼.
    """
    news_config = config["news"]
    column_names = news_config["columns"]
    probe_config = news_config["timezone_probe"]
    url_template_by_domain = probe_config["guessed_url_templates"]

    # 1) 출처 표에서 기사의 출처 도메인을 붙인다
    domain_by_source_id = source_df.set_index(column_names["source_table_id"])[
        column_names["source_domain"]
    ]
    source_domain = (
        in_period_df[column_names["source_id"]].map(domain_by_source_id).str.lower()
    ).str.removeprefix(WWW_PREFIX)

    # 2) 원문 주소가 없고, 설정한 달에 속하고, 주소 틀이 있는 출처의 기사만 남긴다
    is_candidate = (
        in_period_df[column_names["source_url"]].isna()
        & in_period_df["published_year_month"].isin(probe_config["guessed_url_months"])
        & source_domain.isin(list(url_template_by_domain))
    )
    candidate_df = in_period_df[is_candidate].assign(probe_domain=source_domain[is_candidate])
    candidate_df = sort_by_numeric_news_id(candidate_df, column_names["news_id"])
    selected_df = candidate_df.groupby(["published_year_month", "probe_domain"], sort=True).head(
        probe_config["guessed_url_articles_per_domain"]
    )

    # 3) 고른 기사마다 주소를 추정한다
    guessed_urls = [
        build_guessed_url(
            url_template_by_domain[article.probe_domain],
            getattr(article, column_names["cryptopanic_url"]),
            article.published_at_naive,
        )
        for article in selected_df.itertuples()
    ]
    return selected_df.assign(probe_url=guessed_urls, url_kind=URL_KIND_GUESSED)


def fetch_page_text(url: str, probe_config: dict[str, Any]) -> dict[str, Any]:
    """주소의 페이지를 받아 글자로 돌려준다. 실패해도 오류를 내지 않고 실패 내용을 기록한다."""
    fetch_result: dict[str, Any] = {"http_status": None, "final_url": None, "error": None, "text": None}
    try:
        with requests.get(
            url,
            headers={"User-Agent": probe_config["user_agent"]},
            timeout=probe_config["request_timeout_seconds"],
            stream=True,
        ) as response:
            fetch_result["http_status"] = response.status_code
            fetch_result["final_url"] = response.url
            if response.status_code == HTTP_STATUS_OK:
                # 지나치게 큰 응답을 끝까지 받지 않도록 정해진 크기까지만 읽는다
                page_bytes = response.raw.read(probe_config["max_response_bytes"], decode_content=True)
                fetch_result["text"] = page_bytes.decode(response.encoding or "utf-8", errors="replace")
    except requests.RequestException as request_error:
        fetch_result["error"] = type(request_error).__name__
    return fetch_result


def parse_meta_attributes(meta_tag_text: str) -> dict[str, str]:
    """<meta ...> 태그 하나의 속성을 {이름: 값} 으로 읽는다 (이름은 소문자)."""
    return {
        attribute_name.lower(): attribute_value
        for attribute_name, attribute_value in META_ATTRIBUTE_PATTERN.findall(meta_tag_text)
    }


def extract_published_time_candidates(page_text: str) -> list[dict[str, str]]:
    """페이지에서 발행 시각 후보를 찾는다: 메타 태그(article:published_time 등)와 JSON-LD datePublished."""
    candidates = []
    # 1) 메타 태그: property / name / itemprop 중 하나가 발행 시각을 가리키는 것
    for meta_tag_text in META_TAG_PATTERN.findall(page_text):
        attributes = parse_meta_attributes(meta_tag_text)
        key_name = (
            attributes.get("property") or attributes.get("name") or attributes.get("itemprop") or ""
        ).lower()
        if key_name in META_PUBLISHED_TIME_KEYS and "content" in attributes:
            candidates.append({"kind": f"meta:{key_name}", "raw_text": attributes["content"].strip()})
    # 2) JSON-LD 의 datePublished (여러 개면 문서에 나온 순서대로)
    for raw_text in JSON_LD_DATE_PUBLISHED_PATTERN.findall(page_text):
        candidates.append({"kind": "json_ld:datePublished", "raw_text": raw_text.strip()})
    return candidates


def extract_page_title(page_text: str) -> str | None:
    """페이지 제목을 og:title 메타 태그에서, 없으면 <title> 에서 읽는다."""
    for meta_tag_text in META_TAG_PATTERN.findall(page_text):
        attributes = parse_meta_attributes(meta_tag_text)
        if (attributes.get("property") or "").lower() == OG_TITLE_KEY and "content" in attributes:
            return attributes["content"].strip()
    title_match = TITLE_TAG_PATTERN.search(page_text)
    return title_match.group(1).strip() if title_match else None


def parse_offset_aware_time_as_utc(raw_text: str) -> pd.Timestamp | None:
    """시간대가 명시된 시각 문자열만 UTC 로 바꾼다. 시간대 표시가 없으면 None (근거로 쓰지 않는다)."""
    if EXPLICIT_OFFSET_PATTERN.search(raw_text) is None:
        return None
    try:
        return pd.Timestamp(raw_text).tz_convert("UTC")
    except (ValueError, TypeError):
        return None


def normalize_title(title_text: str) -> str:
    """제목 비교용으로 소문자 영문자·숫자만 남긴다."""
    return NON_ALPHANUMERIC_PATTERN.sub("", title_text.lower())


def compute_title_match_ratio(dataset_title: str, page_title: str | None) -> float:
    """데이터의 제목과 페이지 제목이 같은 기사인지 보는 유사도(0~1)를 계산한다.

    페이지 제목 뒤에 사이트 이름이 붙는 경우가 많으므로, 한쪽이 다른 쪽을 포함하면 1 로 본다.
    """
    if not page_title:
        return 0.0
    normalized_dataset_title = normalize_title(dataset_title)
    normalized_page_title = normalize_title(page_title)
    if not normalized_dataset_title or not normalized_page_title:
        return 0.0
    if normalized_dataset_title in normalized_page_title:
        return 1.0
    return SequenceMatcher(None, normalized_dataset_title, normalized_page_title).ratio()


def probe_one_article(
    news_id: str, probe_url: str, url_kind: str, probe_config: dict[str, Any], cache_dir: Path
) -> dict[str, Any]:
    """기사 한 건의 원문 페이지에서 발행 시각 후보를 읽는다 (저장된 결과가 있으면 그것을 쓴다)."""
    cache_path = cache_dir / f"{news_id}.json"
    if cache_path.exists():
        cached_record = json.loads(cache_path.read_text(encoding="utf-8"))
        # 같은 주소로 받은 결과일 때만 다시 쓴다 (설정의 주소 틀이 바뀌면 새로 받는다)
        if cached_record.get("probe_url") == probe_url:
            return cached_record

    logger.info("원문 페이지 조회: %s", probe_url)
    fetch_result = fetch_page_text(probe_url, probe_config)
    page_text = fetch_result.pop("text")
    probe_record = {
        "news_id": news_id,
        "probe_url": probe_url,
        "url_kind": url_kind,
        "fetched_on_utc_date": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
        **fetch_result,
        "page_title": extract_page_title(page_text) if page_text else None,
        "published_time_candidates": extract_published_time_candidates(page_text) if page_text else [],
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(probe_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 같은 사이트에 연달아 요청하지 않도록 잠깐 쉰다
    time.sleep(probe_config["request_pause_seconds"])
    return probe_record


def evaluate_probe_record(
    probe_record: dict[str, Any],
    dataset_title: str,
    published_at_naive: pd.Timestamp,
    probe_config: dict[str, Any],
) -> dict[str, Any]:
    """원문 페이지의 발행 시각과 데이터의 발행 시각 표기를 비교해 판정한다.

    difference_hours = (데이터 표기를 UTC 로 읽은 시각) − (원문이 밝힌 시각의 UTC 값).
    표기가 UTC 면 0, 표기가 UTC+N 이면 +N 이 나온다.
    """
    evaluation: dict[str, Any] = {
        "outcome": OUTCOME_UNVERIFIABLE,
        "reason": None,
        "source_published_raw": None,
        "source_published_kind": None,
        "source_published_utc": None,
        "difference_seconds": None,
        "difference_hours": None,
        "title_match_ratio": None,
    }
    # 1) 페이지를 받지 못했으면 확인 불가
    if probe_record["http_status"] != HTTP_STATUS_OK:
        evaluation["reason"] = f"페이지를 받지 못함 (HTTP {probe_record['http_status']}, {probe_record['error']})"
        return evaluation

    # 2) 주소를 추정한 경우에는 받은 페이지가 같은 기사인지 제목으로 확인한다
    if probe_record["url_kind"] == URL_KIND_GUESSED:
        title_match_ratio = compute_title_match_ratio(dataset_title, probe_record["page_title"])
        evaluation["title_match_ratio"] = round(title_match_ratio, 3)
        if title_match_ratio < probe_config["title_match_min_ratio"]:
            evaluation["reason"] = "추정한 주소의 페이지 제목이 데이터의 제목과 다름"
            return evaluation

    # 3) 시간대가 명시된 후보 가운데 문서에서 가장 먼저 나온 것을 대표값으로 쓴다
    for candidate in probe_record["published_time_candidates"]:
        source_published_utc = parse_offset_aware_time_as_utc(candidate["raw_text"])
        if source_published_utc is None:
            continue
        difference_seconds = (
            published_at_naive.tz_localize("UTC") - source_published_utc
        ).total_seconds()
        is_match = abs(difference_seconds) <= probe_config["match_tolerance_seconds"]
        evaluation.update(
            {
                "outcome": OUTCOME_MATCH if is_match else OUTCOME_MISMATCH,
                "source_published_raw": candidate["raw_text"],
                "source_published_kind": candidate["kind"],
                "source_published_utc": source_published_utc.strftime("%Y-%m-%d %H:%M:%S"),
                "difference_seconds": difference_seconds,
                "difference_hours": round(difference_seconds / SECONDS_PER_HOUR, 3),
            }
        )
        return evaluation

    evaluation["reason"] = "페이지에 시간대가 명시된 발행 시각이 없음"
    return evaluation


def summarize_probe_results(result_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """대조 결과를 판정별·달별·수집 경로별·도메인별로 센다."""
    result_df = pd.DataFrame(result_rows)
    verifiable_df = result_df[result_df["outcome"] != OUTCOME_UNVERIFIABLE]

    def count_outcomes_by(group_column: str) -> dict[str, dict[str, int]]:
        """한 열의 값마다 판정별 건수를 센다."""
        outcome_table = pd.crosstab(result_df[group_column], result_df["outcome"])
        return {
            str(group_value): {outcome: int(count) for outcome, count in row.items() if count > 0}
            for group_value, row in outcome_table.iterrows()
        }

    mismatch_df = verifiable_df[verifiable_df["outcome"] == OUTCOME_MISMATCH]
    return {
        "n_selected": int(len(result_df)),
        "n_verifiable": int(len(verifiable_df)),
        "n_match": int((verifiable_df["outcome"] == OUTCOME_MATCH).sum()),
        "n_mismatch": int(len(mismatch_df)),
        "n_unverifiable": int((result_df["outcome"] == OUTCOME_UNVERIFIABLE).sum()),
        "n_exact_zero_difference": int((verifiable_df["difference_seconds"] == 0).sum()),
        "n_distinct_domains_matched": int(
            verifiable_df.loc[verifiable_df["outcome"] == OUTCOME_MATCH, "probe_domain"].nunique()
        ),
        # 원문이 UTC 가 아닌 시간대(+00:00 이 아닌 표시)로 적었는데도 UTC 로 바꾸면 일치한 건수.
        # 이런 건은 "데이터가 원문의 현지 시각을 그대로 옮긴 것"일 가능성을 직접 배제한다.
        "n_match_with_non_utc_source_offset": int(
            (
                (verifiable_df["outcome"] == OUTCOME_MATCH)
                & ~verifiable_df["source_published_raw"].str.contains(
                    r"(?:Z|[+-]00:?00)$", regex=True, na=False
                )
            ).sum()
        ),
        "mismatch_difference_hours": sorted(mismatch_df["difference_hours"].tolist()),
        "outcome_by_month": count_outcomes_by("published_year_month"),
        "outcome_by_acquisition_flag": count_outcomes_by("acquisition_flag"),
        "outcome_by_url_kind": count_outcomes_by("url_kind"),
        "outcome_by_domain": count_outcomes_by("probe_domain"),
    }


def run_timezone_probe(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """표본 기사의 원문 페이지와 발행 시각을 대조하고, 건별 결과와 집계를 돌려준다."""
    news_config = config["news"]
    column_names = news_config["columns"]
    probe_config = news_config["timezone_probe"]
    cache_dir = get_probe_cache_dir(config, project_root)

    # 1) 기사 표를 읽고 수집 경로 표시를 붙인 뒤, 표기 그대로의 발행 시각으로 기간 안의 기사를 고른다
    news_df = read_news_table(config, project_root, "news").merge(
        read_sql_dump_news_flags(config, project_root)[
            [column_names["news_id"], column_names["acquisition_flag"]]
        ],
        on=column_names["news_id"],
        how="left",
        validate="one_to_one",
    )
    published_at_naive = parse_published_at_naive(news_df, config)
    news_df = news_df.assign(
        published_at_naive=published_at_naive,
        published_year_month=published_at_naive.dt.strftime("%Y-%m"),
    )
    in_period_df = news_df[select_in_period(published_at_naive, get_period_bounds(config), 0.0)]
    # 불일치 건을 해석할 때 쓰는 보조 값: 글 번호 순 이웃 대비 발행 시각의 차이(분)
    in_period_df = in_period_df.assign(
        ingest_order_residual_minutes=compute_ingest_order_residual_minutes(
            in_period_df, in_period_df["published_at_naive"], config
        )
    )

    # 2) 표본을 고른다: 원문 주소가 있는 기사 + 주소를 추정하는 기사
    selected_df = pd.concat(
        [
            select_articles_with_source_url(in_period_df, config),
            select_articles_with_guessed_url(
                in_period_df, read_news_table(config, project_root, "source"), config
            ),
        ]
    )

    # 3) 기사마다 원문 페이지를 받아(또는 저장된 결과를 읽어) 비교한다
    result_rows = []
    for article in selected_df.itertuples():
        news_id = getattr(article, column_names["news_id"])
        dataset_title = getattr(article, column_names["title"])
        probe_record = probe_one_article(
            news_id, article.probe_url, article.url_kind, probe_config, cache_dir
        )
        evaluation = evaluate_probe_record(
            probe_record, dataset_title, article.published_at_naive, probe_config
        )
        result_rows.append(
            {
                "news_id": news_id,
                "published_at_text": getattr(article, column_names["published_at"]),
                "published_year_month": article.published_year_month,
                "acquisition_flag": getattr(article, column_names["acquisition_flag"]),
                "probe_domain": article.probe_domain,
                "url_kind": article.url_kind,
                "probe_url": article.probe_url,
                "http_status": probe_record["http_status"],
                "fetched_on_utc_date": probe_record["fetched_on_utc_date"],
                "ingest_order_residual_minutes": None
                if pd.isna(article.ingest_order_residual_minutes)
                else round(float(article.ingest_order_residual_minutes), 1),
                **evaluation,
            }
        )

    return {
        "method": {
            "probe_months": probe_config["probe_months"],
            "n_top_domains": probe_config["n_top_domains"],
            "articles_per_month_and_domain": probe_config["articles_per_month_and_domain"],
            "guessed_url_months": probe_config["guessed_url_months"],
            "guessed_url_articles_per_domain": probe_config["guessed_url_articles_per_domain"],
            "match_tolerance_seconds": probe_config["match_tolerance_seconds"],
        },
        "summary": summarize_probe_results(result_rows),
        "results": result_rows,
    }
