"""D. 임베딩 2단계: 제목을 인코더에 넣어 문장 벡터를 만들고 parquet 으로 저장하는 모듈.

난수를 쓰지 않는다. 모델은 eval 모드에서 그래디언트 없이 실행하고, 벡터는 정규화하지 않는다.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

logger = logging.getLogger(__name__)

POOLING_MEAN_OVER_NON_PADDING_TOKENS = "mean_over_non_padding_tokens"
# 진행 상황을 로그에 남기는 횟수 (결과에는 영향이 없다)
N_PROGRESS_LOGS = 10


def configure_torch(embedding_config: dict[str, Any]) -> dict[str, Any]:
    """torch 의 스레드 수를 설정에 맞추고, 실제로 쓰는 장치와 스레드 수를 돌려준다."""
    if embedding_config["torch_num_threads"] is not None:
        torch.set_num_threads(embedding_config["torch_num_threads"])
    return {
        "device": embedding_config["device"],
        "torch_num_threads": int(torch.get_num_threads()),
    }


def mean_pool_over_non_padding_tokens(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """마지막 은닉층에서 패딩을 뺀 토큰들의 평균을 문장 벡터로 낸다.

    attention_mask 가 1 인 자리(문장 앞뒤의 특수 토큰 포함)만 더하고 그 개수로 나눈다.
    """
    # 마스크를 [배치, 토큰, 1] 로 넓혀 패딩 자리의 은닉 벡터를 0 으로 만든다
    token_weights = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed_hidden_state = (last_hidden_state * token_weights).sum(dim=1)
    n_real_tokens = token_weights.sum(dim=1)
    return summed_hidden_state / n_real_tokens


def order_titles_for_batching(titles: list[str], tokenizer: Any, max_length: int) -> list[int]:
    """제목을 (잘린 뒤의 토큰 수, 제목) 순으로 줄 세운 위치 목록을 돌려준다.

    길이가 비슷한 제목끼리 한 배치에 넣어 패딩을 줄이려는 것이다. 순서가 데이터로만 정해지므로
    다시 실행해도 배치 구성이 같다.
    """
    token_id_lists = tokenizer(titles, truncation=True, max_length=max_length)["input_ids"]
    return sorted(
        range(len(titles)),
        key=lambda position: (len(token_id_lists[position]), titles[position]),
    )


def encode_titles_with_transformers(
    titles: list[str], tokenizer: Any, base_model: Any, embedding_config: dict[str, Any]
) -> np.ndarray:
    """제목 목록을 base 모델에 넣어 [제목 수, 차원] 배열을 만든다 (입력 순서 그대로)."""
    max_length = embedding_config["max_length"]
    batch_size = embedding_config["batch_size"]
    device = embedding_config["device"]
    vectors = np.empty(
        (len(titles), embedding_config["embedding_dimension"]),
        dtype=embedding_config["vector_dtype"],
    )

    batch_order = order_titles_for_batching(titles, tokenizer, max_length)
    n_batches = -(-len(batch_order) // batch_size)
    log_every_n_batches = max(1, n_batches // N_PROGRESS_LOGS)
    for batch_number, batch_start in enumerate(range(0, len(batch_order), batch_size), start=1):
        batch_positions = batch_order[batch_start : batch_start + batch_size]
        # 1) 토큰화: max_length 를 넘으면 뒤를 자르고, 배치 안에서 가장 긴 제목에 맞춰 패딩한다
        encoded_batch = tokenizer(
            [titles[position] for position in batch_positions],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        # 2) 그래디언트 없이 모델을 실행해 마지막 은닉층을 얻는다
        with torch.inference_mode():
            last_hidden_state = base_model(**encoded_batch).last_hidden_state
            # 3) 패딩을 뺀 토큰 평균 (정규화하지 않는다)
            sentence_vectors = mean_pool_over_non_padding_tokens(
                last_hidden_state, encoded_batch["attention_mask"]
            )
        vectors[batch_positions] = sentence_vectors.cpu().numpy()
        if batch_number % log_every_n_batches == 0 or batch_number == n_batches:
            logger.info("인코딩 진행: 배치 %d/%d", batch_number, n_batches)
    return vectors


def encode_article_titles(
    article_titles: pd.Series, tokenizer: Any, base_model: Any, embedding_config: dict[str, Any]
) -> tuple[np.ndarray, int]:
    """기사 제목 열을 인코딩해 [기사 수, 차원] 배열과 서로 다른 제목의 수를 돌려준다.

    서로 다른 제목만 한 번씩 인코딩하고 같은 제목의 기사에는 같은 벡터를 붙인다.
    """
    # 제목마다 번호(code)를 매긴다: 같은 제목은 같은 번호
    title_codes, unique_titles = pd.factorize(article_titles)
    unique_vectors = encode_titles_with_transformers(
        unique_titles.tolist(), tokenizer, base_model, embedding_config
    )
    return unique_vectors[title_codes], int(len(unique_titles))


def write_embedding_file(
    article_ids: np.ndarray, vectors: np.ndarray, output_path: Path, embedding_config: dict[str, Any]
) -> None:
    """기사 식별자와 벡터를 parquet 으로 저장한다. 벡터는 고정 길이 배열 열 하나에 담는다."""
    dimension = embedding_config["embedding_dimension"]
    # [기사 수 × 차원] 값을 한 줄로 편 뒤, 차원 개수씩 묶은 고정 길이 배열로 만든다
    flat_values = pa.array(vectors.reshape(-1), type=pa.from_numpy_dtype(vectors.dtype))
    vector_column = pa.FixedSizeListArray.from_arrays(flat_values, dimension)
    embedding_table = pa.table(
        {
            embedding_config["article_id_column"]: pa.array(article_ids, type=pa.int64()),
            embedding_config["vector_column"]: vector_column,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(embedding_table, output_path)


def read_embedding_file(
    embedding_path: Path, embedding_config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, pa.Schema]:
    """임베딩 parquet 을 읽어 (기사 식별자 배열, [기사 수, 차원] 벡터 배열, 스키마) 를 돌려준다."""
    embedding_table = pq.read_table(embedding_path)
    article_ids = embedding_table.column(embedding_config["article_id_column"]).to_numpy()
    vector_column = embedding_table.column(embedding_config["vector_column"]).combine_chunks()
    # 고정 길이 배열 열을 한 줄로 편 값에서 행 수 × 차원 배열을 되살린다
    flat_values = vector_column.flatten().to_numpy(zero_copy_only=False)
    vectors = flat_values.reshape(len(article_ids), -1)
    return article_ids, vectors, embedding_table.schema
