"""임베딩 대조용 독립 스크립트: 일부 기사를 다시 인코딩해 저장된 벡터와 비교한다.

파이프라인(src/)의 코드를 하나도 쓰지 않고 config.yaml 도 읽지 않는다. 필요한 값은 모두 인자로 받는다.
파이프라인과 일부러 다른 길로 계산한다:
  - 파이프라인: 분류 헤드를 뺀 base 모델, 길이순 배치, 패딩 + attention_mask 평균
  - 이 스크립트: 분류 모델 전체를 읽어 마지막 은닉층을 꺼내고, 제목을 한 건씩(패딩 없이) 넣어 토큰 평균

사용 예 (프로젝트 루트에서):
    .venv/bin/python -I scripts/check_embedding_sample.py --articles ... --embeddings ... --model-dir ... \\
        --source-id-column news_id --article-id-column article_id --text-column title \\
        --vector-column embedding --max-length 64 --n-sample 50 --salt ... --output ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

POOLING_MEAN_OVER_NON_PADDING_TOKENS = "mean_over_non_padding_tokens"


def parse_arguments() -> argparse.Namespace:
    """명령행 인자를 읽는다."""
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--articles", type=Path, required=True, help="기사 parquet 경로")
    argument_parser.add_argument("--embeddings", type=Path, required=True, help="임베딩 parquet 경로")
    argument_parser.add_argument("--model-dir", type=Path, required=True, help="모델 파일 폴더")
    argument_parser.add_argument("--source-id-column", required=True, help="기사 파일의 식별자 열")
    argument_parser.add_argument("--article-id-column", required=True, help="임베딩 파일의 식별자 열")
    argument_parser.add_argument("--text-column", required=True, help="인코딩한 텍스트 열")
    argument_parser.add_argument("--vector-column", required=True, help="임베딩 파일의 벡터 열")
    argument_parser.add_argument("--max-length", type=int, required=True, help="토큰 수 상한")
    argument_parser.add_argument("--n-sample", type=int, required=True, help="대조할 기사 수")
    argument_parser.add_argument("--salt", required=True, help="표본을 고르는 해시에 섞는 문자열")
    argument_parser.add_argument(
        "--pooling",
        required=True,
        choices=[POOLING_MEAN_OVER_NON_PADDING_TOKENS],
        help="문장 벡터 추출 방식",
    )
    argument_parser.add_argument("--output", type=Path, required=True, help="결과 JSON 경로")
    return argument_parser.parse_args()


def select_sample_article_ids(article_ids: list[int], salt: str, n_sample: int) -> list[int]:
    """난수 없이 표본을 고른다: sha256("<salt>:<기사 id>") 가 작은 순서로 n_sample 건.

    해시 값은 기사의 내용·시각과 무관하게 흩어지므로 무작위로 뽑은 것과 같은 효과가 있고,
    다시 실행해도 같은 기사가 뽑힌다.
    """
    hash_by_article_id = {
        article_id: hashlib.sha256(f"{salt}:{article_id}".encode("utf-8")).hexdigest()
        for article_id in article_ids
    }
    return sorted(article_ids, key=lambda article_id: hash_by_article_id[article_id])[:n_sample]


def read_stored_vectors(
    embeddings_path: Path, article_id_column: str, vector_column: str
) -> dict[int, np.ndarray]:
    """임베딩 parquet 을 읽어 기사 id → 저장된 벡터 로 돌려준다."""
    embedding_table = pq.read_table(embeddings_path)
    stored_ids = embedding_table.column(article_id_column).to_pylist()
    stored_vectors = embedding_table.column(vector_column).to_numpy(zero_copy_only=False)
    return {article_id: np.asarray(vector) for article_id, vector in zip(stored_ids, stored_vectors)}


def encode_one_title(title: str, tokenizer, classification_model, max_length: int) -> tuple[np.ndarray, int]:
    """제목 하나를 패딩 없이 넣어 마지막 은닉층의 토큰 평균과 토큰 수를 돌려준다."""
    encoded_title = tokenizer(title, truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        model_output = classification_model(**encoded_title, output_hidden_states=True)
    # hidden_states 의 마지막 원소가 분류 헤드에 들어가기 직전의 마지막 은닉층이다
    last_hidden_state = model_output.hidden_states[-1][0]
    # 한 건만 넣어 패딩이 없으므로 모든 토큰(특수 토큰 포함)의 평균이 곧 패딩을 뺀 평균이다
    return last_hidden_state.mean(dim=0).numpy(), int(last_hidden_state.shape[0])


def main() -> None:
    """표본을 고르고, 다시 인코딩하고, 저장된 벡터와의 차이를 JSON 으로 쓴다."""
    arguments = parse_arguments()
    article_df = pd.read_parquet(
        arguments.articles, columns=[arguments.source_id_column, arguments.text_column]
    )
    title_by_article_id = dict(
        zip(article_df[arguments.source_id_column].tolist(), article_df[arguments.text_column].tolist())
    )
    sample_article_ids = select_sample_article_ids(
        list(title_by_article_id), arguments.salt, arguments.n_sample
    )
    stored_vector_by_article_id = read_stored_vectors(
        arguments.embeddings, arguments.article_id_column, arguments.vector_column
    )

    tokenizer = AutoTokenizer.from_pretrained(str(arguments.model_dir), local_files_only=True)
    classification_model = AutoModelForSequenceClassification.from_pretrained(
        str(arguments.model_dir), local_files_only=True, use_safetensors=True
    ).eval()

    article_results = []
    for article_id in sample_article_ids:
        recomputed_vector, n_tokens = encode_one_title(
            title_by_article_id[article_id], tokenizer, classification_model, arguments.max_length
        )
        stored_vector = stored_vector_by_article_id[article_id]
        article_results.append(
            {
                "article_id": int(article_id),
                "n_tokens": n_tokens,
                "vector_length": int(len(stored_vector)),
                "max_abs_difference": float(np.max(np.abs(recomputed_vector - stored_vector))),
                "max_abs_value": float(np.max(np.abs(stored_vector))),
            }
        )

    result = {
        "n_sample": len(article_results),
        "max_length": arguments.max_length,
        "pooling": arguments.pooling,
        "max_abs_difference": max(row["max_abs_difference"] for row in article_results),
        # 표본 안에 max_length 까지 꽉 찬(잘렸을 수 있는) 제목이 몇 건인지
        "n_sample_at_max_length": sum(row["n_tokens"] == arguments.max_length for row in article_results),
        "articles": article_results,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
