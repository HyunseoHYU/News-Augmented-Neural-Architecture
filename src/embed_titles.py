"""D. 임베딩 1단계: 인코딩 전에 제목을 점검하는 모듈 (빈 제목, 토큰 길이 분포, 같은 제목).

여기서는 아무것도 고치거나 지우지 않고 세기만 한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.embed_models import ensure_model_files, get_model_dir, load_tokenizer

# 토큰 길이를 셀 때 결측 제목 대신 넣는 빈 문자열 (결측 건수는 따로 센다)
EMPTY_TEXT = ""


def count_blank_titles(titles: pd.Series) -> dict[str, int]:
    """제목이 결측이거나, 비어 있거나, 공백뿐인 기사 수를 센다."""
    is_missing = titles.isna()
    is_blank = ~is_missing & (titles.str.strip() == EMPTY_TEXT)
    return {
        "n_missing": int(is_missing.sum()),
        "n_empty_or_whitespace_only": int(is_blank.sum()),
        "n_blank_total": int((is_missing | is_blank).sum()),
    }


def summarize_duplicate_titles(titles: pd.Series) -> dict[str, int]:
    """글자가 완전히 같은 제목을 가진 기사가 얼마나 있는지 센다 (제거하지 않는다)."""
    n_articles_by_title = titles.value_counts(dropna=True)
    repeated_titles = n_articles_by_title[n_articles_by_title > 1]
    return {
        "n_unique_titles": int(len(n_articles_by_title)),
        # 두 번 이상 나오는 제목의 수와, 그런 제목을 가진 기사의 수
        "n_titles_shared_by_multiple_articles": int(len(repeated_titles)),
        "n_articles_with_shared_title": int(repeated_titles.sum()),
        "max_articles_per_title": int(n_articles_by_title.max()),
    }


def compute_token_lengths(titles: pd.Series, tokenizer: Any) -> np.ndarray:
    """제목마다 토큰 수를 센다 (특수 토큰 포함, 자르지 않은 길이)."""
    title_texts = titles.fillna(EMPTY_TEXT).tolist()
    token_id_lists = tokenizer(title_texts, add_special_tokens=True, truncation=False)["input_ids"]
    return np.array([len(token_ids) for token_ids in token_id_lists], dtype="int64")


def summarize_token_lengths(
    token_lengths: np.ndarray, max_length: int, quantiles: list[float], n_special_tokens: int
) -> dict[str, Any]:
    """토큰 길이의 분위수·최댓값과, max_length 를 넘어 잘리는 기사 수를 정리한다."""
    return {
        "n_special_tokens": int(n_special_tokens),
        "quantiles": {
            str(quantile): float(np.quantile(token_lengths, quantile)) for quantile in quantiles
        },
        "max": int(token_lengths.max()),
        # 길이가 max_length 보다 길면 인코딩할 때 뒤가 잘린다
        "n_truncated": int((token_lengths > max_length).sum()),
        "n_at_or_below_max_length": int((token_lengths <= max_length).sum()),
    }


def run_title_check(
    article_df: pd.DataFrame, config: dict[str, Any], project_root: Path
) -> dict[str, Any]:
    """제목 점검 전체: 빈 제목, 같은 제목, 인코더별 토큰 길이 분포를 요약으로 돌려준다."""
    embedding_config = config["embedding"]
    titles = article_df[embedding_config["text_column"]]
    max_length = embedding_config["max_length"]
    quantiles = embedding_config["title_check"]["token_length_quantiles"]

    token_lengths_by_encoder = {}
    for encoder_name in embedding_config["encoders"]:
        # 토큰 길이는 인코더마다 다르므로 모든 인코더의 토크나이저로 센다 (작은 파일만 받는다)
        ensure_model_files(config, project_root, encoder_name, "tokenizer_files")
        tokenizer = load_tokenizer(get_model_dir(config, project_root, encoder_name))
        token_lengths_by_encoder[encoder_name] = summarize_token_lengths(
            compute_token_lengths(titles, tokenizer),
            max_length,
            quantiles,
            tokenizer.num_special_tokens_to_add(pair=False),
        )
    return {
        "n_articles": int(len(article_df)),
        "max_length": max_length,
        "blank_titles": count_blank_titles(titles),
        "duplicate_titles": summarize_duplicate_titles(titles),
        "token_lengths_by_encoder": token_lengths_by_encoder,
    }
