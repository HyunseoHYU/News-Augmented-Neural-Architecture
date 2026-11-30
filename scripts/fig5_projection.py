"""Teng & Chiou(2026) Fig. 5 확인: 뉴스 임베딩과 수치 입력을 2차원으로 투영해 RV 수준과의 관계를 본다.

논문의 주장은 "PCA·UMAP·t-SNE 투영에서 수치 입력은 RV 수준을 따라 가지런한 기울기를 이루지만,
뉴스 임베딩은 RV 수준과 무관하게 뒤섞인다"이다. 이 스크립트는 그림과 수치 지표를 함께 만든다.

  1. 그림: 행 [인코더들, 수치(A), 수치(B)] × 열 [PCA, UMAP, t-SNE]
  2. 패널별 지표: 이웃 점수(2차원 좌표의 k 최근접 이웃 평균으로 예측한 R², 교차검증), 축과의 스피어만 상관
  3. 선형 탐침: 원래 차원 그대로 릿지 회귀, 테스트 구간의 표본 외 R²
  4. 대안해석 점검: 임베딩의 2차원 좌표가 RV 말고 다른 변수(기사 수, 시간대, 출처)와 얼마나 관련되는가

파이프라인(src/)의 코드는 하나도 쓰지 않는다. 설정은 config.yaml 의 fig5_projection 절에서 읽고,
data/ 아래의 파일은 읽기만 한다. 결과는 reports/ 아래에만 쓴다.

난수는 UMAP 과 t-SNE 의 고정 시드(random_state)에만 쓴다. 표본과 교차검증의 겹은 해시 순서로 정한다.
보고서에는 실행 시각이나 소요 시간을 적지 않으므로, 같은 환경에서 다시 실행하면 같은 파일이 나온다.

사용법 (프로젝트 루트에서):
    .venv/bin/python scripts/fig5_projection.py
    .venv/bin/python scripts/fig5_projection.py --config config.yaml --project-root .
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 그린다

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import umap
import yaml
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

SECTION_NAME = "fig5_projection"
SAMPLE_METHODS = ["pca", "umap", "tsne"]  # 그림의 열 순서
METHOD_TITLES = {"pca": "PCA", "umap": "UMAP", "tsne": "t-SNE", "pca_full": "PCA (전체)"}
REPORTED_PACKAGES = [
    "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "umap-learn",
    "numba", "pynndescent", "matplotlib", "PyYAML",
]
BLOCK_ID_FORMAT = "%Y-%m-%dT%H:%M:%SZ"  # 블록을 해시할 때 쓰는 시각 표기 (UTC)

# 그림 안에 쓰는 글자. 한글 글꼴이 없으면 영어를 쓴다.
FIGURE_TEXT = {
    "ko": {
        "not_generated": "미생성\n(임베딩 파일 없음)",
        "neighbor_r2": "이웃 R²",
        "no_relation": "관계 없음 기준",
        "decile_bar": "{target} 의 10분위 구간 (전체 블록 기준, 밝음 = 낮음)",
        "main_title": "Fig. 5 확인: 2차원 투영 (점 색 = {target})",
        "block_vector_title": "보조: 블록 벡터(블록 안 기사 벡터의 평균)의 2차원 투영 (점 색 = {target})",
        "article_suffix": "기사 1건 = 점 1개",
        "block_suffix": "블록 1개 = 점 1개",
    },
    "en": {
        "not_generated": "not generated\n(no embedding file)",
        "neighbor_r2": "neighbor R²",
        "no_relation": "no-relation level",
        "decile_bar": "deciles of {target} (all blocks, light = low)",
        "main_title": "Fig. 5 check: 2-D projections (color = {target})",
        "block_vector_title": "Auxiliary: block vectors (mean of article vectors) (color = {target})",
        "article_suffix": "1 point = 1 article",
        "block_suffix": "1 point = 1 block",
    },
}


# ------------------------------------------------------------------------------------------
# 자료 구조
# ------------------------------------------------------------------------------------------
@dataclass
class PointSet:
    """투영할 점들의 묶음. 기사, 블록 벡터, 수치 블록이 모두 이 모양이다."""

    name: str  # 예: cryptobert, cryptobert_block, numeric_a
    label: str  # 표에 쓰는 이름
    kind: str  # "embedding" 또는 "numeric" (UMAP 의 거리 종류를 정한다)
    unit: str  # "article" 또는 "block"
    features: np.ndarray  # (점 수, 차원) 원래 차원의 값
    frame: pd.DataFrame  # 점마다의 부가 정보: 블록 시각, 테스트 표시, 타깃, 겹 번호 등


@dataclass
class PanelResult:
    """투영 하나(패널 하나)의 좌표와 지표."""

    method: str  # pca, umap, tsne, pca_full
    point_index: np.ndarray  # PointSet 안의 행 번호 (해시 순서)
    coordinates: np.ndarray  # (점 수, 2)
    coordinates_sha256: str
    explained_variance_ratio: tuple[float, float] | None  # PCA 만
    scores: dict[str, dict[str, float | None]] = field(default_factory=dict)  # 타깃 이름 → 지표


@dataclass
class PointSetResult:
    """점 묶음 하나의 패널들."""

    point_set: PointSet
    panels: dict[str, PanelResult]  # method → PanelResult


# ------------------------------------------------------------------------------------------
# 읽기
# ------------------------------------------------------------------------------------------
def parse_arguments() -> argparse.Namespace:
    """명령행 인자를 읽는다. 기본값은 이 파일의 위치에서 찾은 프로젝트 루트다."""
    default_project_root = Path(__file__).resolve().parent.parent
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--project-root", type=Path, default=default_project_root)
    argument_parser.add_argument("--config", type=Path, default=None, help="기본: <프로젝트 루트>/config.yaml")
    return argument_parser.parse_args()


def load_config(config_path: Path) -> dict[str, Any]:
    """config.yaml 을 읽는다."""
    with open(config_path, "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def compute_file_sha256(file_path: Path) -> str:
    """파일의 SHA-256 을 구한다 (입력 파일이 무엇이었는지 보고서에 남기기 위해서다)."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as input_file:
        for chunk in iter(lambda: input_file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_market_blocks(config: dict[str, Any], processed_dir: Path) -> pd.DataFrame:
    """시장 블록 파일에 블록당 기사 수를 붙여 돌려준다 (블록 시각순)."""
    section = config[SECTION_NAME]
    block_column = section["market_block_column"]
    market_df = pd.read_parquet(processed_dir / config["market"]["output_file"])
    count_df = pd.read_parquet(
        processed_dir / config["news"]["output_file_block_counts"],
        columns=[block_column, section["article_count_column"]],
    )
    block_df = market_df.merge(count_df, on=block_column, how="left", validate="one_to_one")
    block_df = block_df.sort_values(block_column).reset_index(drop=True)
    if block_df[block_column].duplicated().any():
        raise ValueError("시장 파일에 같은 블록이 두 번 있습니다.")
    needed_columns = {section["color_target"], section["auxiliary_color_target"], section["linear_probe"]["target"]}
    for numeric_row in section["numeric_rows"]:
        needed_columns.update(numeric_row["columns"])
    needed_columns.add(section["article_count_column"])
    for column_name in sorted(needed_columns):
        if block_df[column_name].isna().any():
            # 결측을 어떻게 다룰지는 사용자가 정할 일이므로 임의로 채우거나 빼지 않고 멈춘다
            raise ValueError(f"블록 표의 {column_name} 열에 결측이 있습니다. 처리 규칙을 정해야 합니다.")
    return block_df


def load_articles(config: dict[str, Any], processed_dir: Path, block_df: pd.DataFrame) -> pd.DataFrame:
    """기사 파일을 읽어, 기사가 속한 블록의 타깃·수치 변수·기사 수를 붙여 돌려준다."""
    section = config[SECTION_NAME]
    embedding_config = config["embedding"]
    source_id_column = embedding_config["source_id_column"]
    article_block_column = section["article_block_column"]
    article_file_name = config["news"][embedding_config["source_file_key"]]
    article_df = pd.read_parquet(
        processed_dir / article_file_name,
        columns=[source_id_column, article_block_column, section["source_column"]],
    )
    if article_df[source_id_column].duplicated().any():
        raise ValueError("기사 파일에 같은 기사 id 가 두 번 있습니다.")
    # 블록에서 가져올 열: 테스트 표시, 타깃, 수치 입력, 블록당 기사 수
    block_value_columns = [
        section["test_flag_column"],
        section["color_target"],
        section["auxiliary_color_target"],
        section["linear_probe"]["target"],
        section["article_count_column"],
    ]
    for numeric_row in section["numeric_rows"]:
        block_value_columns.extend(numeric_row["columns"])
    block_values = block_df[[section["market_block_column"], *dict.fromkeys(block_value_columns)]]
    article_df = article_df.merge(
        block_values.rename(columns={section["market_block_column"]: article_block_column}),
        on=article_block_column,
        how="left",
        validate="many_to_one",
    )
    if article_df[section["color_target"]].isna().any():
        raise ValueError("시장 블록에 연결되지 않는 기사가 있습니다.")
    return article_df


def load_embedding_matrix(
    embedding_path: Path, article_id_column: str, vector_column: str, embedding_dimension: int
) -> tuple[np.ndarray, np.ndarray]:
    """임베딩 parquet 을 읽어 (기사 id 배열, (기사 수, 차원) float32 행렬)로 돌려준다."""
    embedding_table = pq.read_table(embedding_path, columns=[article_id_column, vector_column])
    article_ids = embedding_table.column(article_id_column).to_numpy()
    vector_array = embedding_table.column(vector_column).combine_chunks()
    if vector_array.null_count > 0:
        raise ValueError(f"임베딩 파일에 빈 벡터가 있습니다: {embedding_path}")
    flat_values = vector_array.flatten().to_numpy(zero_copy_only=False)
    embedding_matrix = np.asarray(flat_values, dtype=np.float32).reshape(len(article_ids), embedding_dimension)
    if not np.isfinite(embedding_matrix).all():
        raise ValueError(f"임베딩 파일에 NaN 또는 Inf 가 있습니다: {embedding_path}")
    return article_ids, embedding_matrix


# ------------------------------------------------------------------------------------------
# 표본과 겹: 난수 대신 해시 순서
# ------------------------------------------------------------------------------------------
def compute_hash_rank(identifiers: list[str], salt: str) -> np.ndarray:
    """식별자마다 sha256("<salt>:<식별자>") 의 순위(0 부터)를 돌려준다.

    해시 값은 내용·시각과 무관하게 흩어지므로 무작위로 섞은 것과 같은 효과가 있고, 다시 실행해도 같다.
    """
    digests = [hashlib.sha256(f"{salt}:{identifier}".encode("utf-8")).hexdigest() for identifier in identifiers]
    order = sorted(range(len(digests)), key=digests.__getitem__)
    hash_rank = np.empty(len(digests), dtype=np.int64)
    hash_rank[order] = np.arange(len(digests))
    return hash_rank


def format_block_identifiers(block_times: pd.Series) -> list[str]:
    """블록 시작 시각을 해시에 넣을 문자열(UTC)로 바꾼다."""
    return block_times.dt.tz_convert("UTC").dt.strftime(BLOCK_ID_FORMAT).tolist()


def build_point_frame(
    source_df: pd.DataFrame, config: dict[str, Any], block_column: str, point_identifiers: list[str],
    block_fold_by_block_id: dict[str, int],
) -> pd.DataFrame:
    """점마다의 부가 정보 표를 만든다: 블록 시각, 테스트 표시, 타깃, 해시 순위, 겹 번호."""
    section = config[SECTION_NAME]
    n_folds = section["neighbor_score"]["n_folds"]
    frame = pd.DataFrame({"block_time": source_df[block_column].reset_index(drop=True)})
    frame["is_test"] = source_df[section["test_flag_column"]].to_numpy(dtype=bool)
    target_columns = dict.fromkeys(
        [section["color_target"], section["auxiliary_color_target"], section["linear_probe"]["target"]]
    )
    for column_name in target_columns:
        frame[column_name] = source_df[column_name].to_numpy(dtype=np.float64)
    frame["article_count"] = source_df[section["article_count_column"]].to_numpy(dtype=np.float64)
    frame["hour_utc"] = frame["block_time"].dt.tz_convert("UTC").dt.hour.to_numpy()
    frame["hash_rank"] = compute_hash_rank(point_identifiers, section["sample_salt"])
    frame["fold"] = frame["hash_rank"] % n_folds
    # 같은 블록의 점을 한 겹에 모으는 보조 겹 (같은 블록의 기사는 타깃이 똑같기 때문이다)
    block_identifiers = format_block_identifiers(frame["block_time"])
    frame["block_fold"] = [block_fold_by_block_id[block_identifier] for block_identifier in block_identifiers]
    return frame


def average_vectors_by_block(embedding_matrix: np.ndarray, block_times: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """블록 안 기사 벡터를 평균해 (블록 벡터 행렬, 블록마다의 첫 기사 행 번호)를 돌려준다."""
    block_codes, _ = pd.factorize(block_times, sort=True)
    row_order = np.argsort(block_codes, kind="stable")
    sorted_codes = block_codes[row_order]
    group_starts = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    group_sizes = np.diff(np.r_[group_starts, len(sorted_codes)])
    block_sums = np.add.reduceat(embedding_matrix[row_order].astype(np.float64), group_starts, axis=0)
    return block_sums / group_sizes[:, None], row_order[group_starts]


# ------------------------------------------------------------------------------------------
# 전처리와 투영
# ------------------------------------------------------------------------------------------
def standardize_columns(values: np.ndarray) -> np.ndarray:
    """각 차원을 평균 0, 표준편차 1 로 맞춘다 (넘겨받은 행들의 평균·표준편차 기준)."""
    values = np.asarray(values, dtype=np.float64)
    column_means = values.mean(axis=0)
    column_stds = values.std(axis=0)
    if (column_stds == 0).any():
        raise ValueError("값이 모두 같은 차원이 있어 표준화할 수 없습니다.")
    return (values - column_means) / column_stds


def hash_coordinates(coordinates: np.ndarray) -> str:
    """좌표 배열의 SHA-256 (다시 실행했을 때 좌표가 같은지 보고서에서 대조하기 위해서다)."""
    return hashlib.sha256(np.ascontiguousarray(coordinates, dtype=np.float64).tobytes()).hexdigest()


def project_with_pca(standardized: np.ndarray, config: dict[str, Any]) -> tuple[np.ndarray, tuple[float, float]]:
    """PCA 로 2개 성분을 구한다. 난수를 쓰지 않는 해법(full)이다."""
    pca_config = config[SECTION_NAME]["pca"]
    pca_model = PCA(n_components=pca_config["n_components"], svd_solver=pca_config["svd_solver"])
    coordinates = pca_model.fit_transform(standardized)
    return coordinates, tuple(float(ratio) for ratio in pca_model.explained_variance_ratio_)


def project_with_umap(standardized: np.ndarray, kind: str, config: dict[str, Any]) -> np.ndarray:
    """UMAP 으로 2차원 좌표를 구한다. 거리는 임베딩이면 cosine, 수치면 euclidean 이다."""
    umap_config = config[SECTION_NAME]["umap"]
    umap_model = umap.UMAP(
        n_components=2,
        n_neighbors=umap_config["n_neighbors"],
        min_dist=umap_config["min_dist"],
        metric=umap_config["metric_embedding"] if kind == "embedding" else umap_config["metric_numeric"],
        random_state=umap_config["random_state"],
        n_jobs=1,  # 시드를 고정하면 UMAP 은 어차피 한 줄기로만 돈다 (경고를 없애려고 명시한다)
    )
    return np.asarray(umap_model.fit_transform(standardized), dtype=np.float64)


def project_with_tsne(standardized: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """t-SNE 로 2차원 좌표를 구한다. 적지 않은 값은 scikit-learn 기본값이다."""
    tsne_config = config[SECTION_NAME]["tsne"]
    tsne_model = TSNE(
        n_components=2,
        perplexity=tsne_config["perplexity"],
        init=tsne_config["init"],
        random_state=tsne_config["random_state"],
    )
    return np.asarray(tsne_model.fit_transform(standardized), dtype=np.float64)


# ------------------------------------------------------------------------------------------
# 지표
# ------------------------------------------------------------------------------------------
def predict_out_of_fold_with_neighbors(
    coordinates: np.ndarray, target: np.ndarray, folds: np.ndarray, n_neighbors: int, n_folds: int, classify: bool
) -> np.ndarray:
    """겹마다, 다른 겹의 점들 가운데 k 최근접 이웃의 평균(범주형이면 다수결)으로 그 겹의 점을 예측한다."""
    predictions = np.empty(len(target), dtype=target.dtype if classify else np.float64)
    for fold_number in range(n_folds):
        is_held_out = folds == fold_number
        if not is_held_out.any():
            continue
        neighbor_model = (KNeighborsClassifier if classify else KNeighborsRegressor)(n_neighbors=n_neighbors)
        neighbor_model.fit(coordinates[~is_held_out], target[~is_held_out])
        predictions[is_held_out] = neighbor_model.predict(coordinates[is_held_out])
    return predictions


def neighbor_r2(
    coordinates: np.ndarray, target: np.ndarray, folds: np.ndarray, config: dict[str, Any]
) -> float:
    """이웃 점수(연속 변수): 겹 밖 예측을 모두 모아 R² = 1 − Σ(y−ŷ)² / Σ(y−ȳ)² 를 구한다."""
    score_config = config[SECTION_NAME]["neighbor_score"]
    predictions = predict_out_of_fold_with_neighbors(
        coordinates, target, folds, score_config["k"], score_config["n_folds"], classify=False
    )
    residual_sum = float(np.sum((target - predictions) ** 2))
    total_sum = float(np.sum((target - target.mean()) ** 2))
    return 1.0 - residual_sum / total_sum


def no_relation_level(config: dict[str, Any]) -> float:
    """좌표가 타깃과 아무 관계가 없을 때 이웃 R² 의 기대값: −1/k.

    이웃 k 개의 평균은 타깃과 무관해도 분산 σ²/k 의 잡음을 갖는다. 그래서 오차 제곱의 기대값이 σ²(1 + 1/k) 가 되고
    R² = 1 − (1 + 1/k) = −1/k 가 된다. 전체 평균으로 답할 때(R² = 0)보다 그만큼 못하다.
    """
    return -1.0 / config[SECTION_NAME]["neighbor_score"]["k"]


def neighbor_accuracy(
    coordinates: np.ndarray, labels: np.ndarray, folds: np.ndarray, config: dict[str, Any]
) -> dict[str, float]:
    """이웃 점수(범주형): 정확도, 기준 정확도(가장 흔한 범주만 답할 때), 기준 대비 개선 비율."""
    score_config = config[SECTION_NAME]["neighbor_score"]
    predictions = predict_out_of_fold_with_neighbors(
        coordinates, labels, folds, score_config["k"], score_config["n_folds"], classify=True
    )
    baseline_predictions = np.empty_like(labels)
    for fold_number in range(score_config["n_folds"]):
        is_held_out = folds == fold_number
        unique_labels, label_counts = np.unique(labels[~is_held_out], return_counts=True)
        baseline_predictions[is_held_out] = unique_labels[np.argmax(label_counts)]
    accuracy = float(np.mean(predictions == labels))
    baseline_accuracy = float(np.mean(baseline_predictions == labels))
    return {
        "accuracy": accuracy,
        "baseline_accuracy": baseline_accuracy,
        # R² 와 같은 뜻으로 읽을 수 있게 맞춘 값: 0 = 기준과 같음, 1 = 모두 맞힘
        "improvement_ratio": (accuracy - baseline_accuracy) / (1.0 - baseline_accuracy),
    }


def score_panel(
    coordinates: np.ndarray, frame: pd.DataFrame, target_names: list[str], grouped: bool, config: dict[str, Any]
) -> dict[str, dict[str, float | None]]:
    """패널 하나의 지표: 타깃마다 이웃 R², (기사 단위면) 블록 묶음 겹의 이웃 R², 두 축과의 스피어만 상관."""
    folds = frame["fold"].to_numpy()
    block_folds = frame["block_fold"].to_numpy()
    scores: dict[str, dict[str, float | None]] = {}
    for target_name in target_names:
        target = frame[target_name].to_numpy(dtype=np.float64)
        scores[target_name] = {
            "neighbor_r2": neighbor_r2(coordinates, target, folds, config),
            "neighbor_r2_block_grouped": neighbor_r2(coordinates, target, block_folds, config) if grouped else None,
            "spearman_axis_1": float(spearmanr(coordinates[:, 0], target).statistic),
            "spearman_axis_2": float(spearmanr(coordinates[:, 1], target).statistic),
        }
    return scores


def analyze_point_set(point_set: PointSet, config: dict[str, Any]) -> PointSetResult:
    """점 묶음 하나를 표본 추출 → 표준화 → 세 가지 투영 → 지표 계산까지 처리한다. PCA 는 전체 점으로도 한다."""
    section = config[SECTION_NAME]
    target_names = list(dict.fromkeys([section["color_target"], section["auxiliary_color_target"]]))
    grouped = point_set.unit == "article"
    all_index_in_hash_order = np.argsort(point_set.frame["hash_rank"].to_numpy(), kind="stable")
    sample_index = all_index_in_hash_order[: section["n_sample"]]
    sample_frame = point_set.frame.iloc[sample_index].reset_index(drop=True)
    standardized_sample = standardize_columns(point_set.features[sample_index])

    panels: dict[str, PanelResult] = {}
    for method in SAMPLE_METHODS:
        started_at = time.perf_counter()
        explained_variance_ratio = None
        if method == "pca":
            coordinates, explained_variance_ratio = project_with_pca(standardized_sample, config)
        elif method == "umap":
            coordinates = project_with_umap(standardized_sample, point_set.kind, config)
        else:
            coordinates = project_with_tsne(standardized_sample, config)
        panels[method] = PanelResult(
            method=method,
            point_index=sample_index,
            coordinates=coordinates,
            coordinates_sha256=hash_coordinates(coordinates),
            explained_variance_ratio=explained_variance_ratio,
            scores=score_panel(coordinates, sample_frame, target_names, grouped, config),
        )
        print(f"  [{point_set.name}] {METHOD_TITLES[method]}: {time.perf_counter() - started_at:.1f}초", flush=True)
    del standardized_sample

    # PCA 는 표본이 아닌 전체 점으로도 계산한다 (표준화도 전체 점 기준)
    started_at = time.perf_counter()
    full_frame = point_set.frame.iloc[all_index_in_hash_order].reset_index(drop=True)
    standardized_full = standardize_columns(point_set.features[all_index_in_hash_order])
    full_coordinates, full_explained_variance_ratio = project_with_pca(standardized_full, config)
    del standardized_full
    panels["pca_full"] = PanelResult(
        method="pca_full",
        point_index=all_index_in_hash_order,
        coordinates=full_coordinates,
        coordinates_sha256=hash_coordinates(full_coordinates),
        explained_variance_ratio=full_explained_variance_ratio,
        scores=score_panel(full_coordinates, full_frame, target_names, grouped, config),
    )
    print(f"  [{point_set.name}] PCA 전체 {len(full_frame):,}점: {time.perf_counter() - started_at:.1f}초", flush=True)
    return PointSetResult(point_set=point_set, panels=panels)


# ------------------------------------------------------------------------------------------
# 선형 탐침
# ------------------------------------------------------------------------------------------
def find_validation_start(block_df: pd.DataFrame, config: dict[str, Any]) -> pd.Timestamp:
    """학습 구간(테스트 구간 이전) 블록을 시간순으로 놓고, 마지막 일정 비율이 시작되는 블록 시각을 돌려준다."""
    section = config[SECTION_NAME]
    train_block_times = block_df.loc[~block_df[section["test_flag_column"]], section["market_block_column"]]
    train_block_times = train_block_times.sort_values().reset_index(drop=True)
    validation_fraction = section["linear_probe"]["validation_fraction_of_train_blocks"]
    first_validation_position = int(np.floor(len(train_block_times) * (1.0 - validation_fraction)))
    return train_block_times.iloc[first_validation_position]


def build_alpha_grid(config: dict[str, Any]) -> list[float]:
    """설정의 로그 격자를 정칙화 강도 목록으로 바꾼다."""
    grid_config = config[SECTION_NAME]["linear_probe"]["alpha_grid_log10"]
    n_steps = int(round((grid_config["stop"] - grid_config["start"]) / grid_config["step"]))
    return [float(10.0 ** (grid_config["start"] + step_number * grid_config["step"])) for step_number in range(n_steps + 1)]


def fit_standardized_ridge(
    fit_features: np.ndarray, fit_target: np.ndarray, predict_features: np.ndarray, alpha: float
) -> np.ndarray:
    """맞추는 행의 평균·표준편차로 표준화한 뒤 릿지를 맞추고, 예측 대상 행의 예측값을 돌려준다."""
    column_means = fit_features.mean(axis=0)
    column_stds = fit_features.std(axis=0)
    if (column_stds == 0).any():
        raise ValueError("학습 행에서 값이 모두 같은 차원이 있어 표준화할 수 없습니다.")
    ridge_model = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
    ridge_model.fit((fit_features - column_means) / column_stds, fit_target)
    return ridge_model.predict((predict_features - column_means) / column_stds)


def run_linear_probe(
    probe_name: str, probe_label: str, row_unit: str, features: np.ndarray, frame: pd.DataFrame,
    validation_start: pd.Timestamp, config: dict[str, Any],
) -> dict[str, Any]:
    """릿지 탐침 하나를 돌린다.

    정칙화 강도는 학습 구간 안에서만 고른다: 검증 구간 이전 행으로 맞추고 검증 구간 행의 오차가 가장 작은 값을 고른다.
    그다음 학습 구간 전체로 다시 맞춰 테스트 구간에서 평가한다. 테스트 구간의 값은 고르는 데 쓰지 않는다.
    """
    target = frame[config[SECTION_NAME]["linear_probe"]["target"]].to_numpy(dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    is_test = frame["is_test"].to_numpy()
    is_validation = (~is_test) & (frame["block_time"] >= validation_start).to_numpy()
    is_fit = (~is_test) & ~is_validation
    is_train = ~is_test
    alpha_grid = build_alpha_grid(config)

    validation_mse_by_alpha = []
    for alpha in alpha_grid:
        validation_predictions = fit_standardized_ridge(features[is_fit], target[is_fit], features[is_validation], alpha)
        validation_mse_by_alpha.append(float(np.mean((target[is_validation] - validation_predictions) ** 2)))
    best_position = int(np.argmin(validation_mse_by_alpha))  # 같은 값이면 더 작은 강도
    best_alpha = alpha_grid[best_position]

    test_predictions = fit_standardized_ridge(features[is_train], target[is_train], features[is_test], best_alpha)
    test_target = target[is_test]
    residual_sum = float(np.sum((test_target - test_predictions) ** 2))
    train_mean_sum = float(np.sum((test_target - target[is_train].mean()) ** 2))
    test_mean_sum = float(np.sum((test_target - test_target.mean()) ** 2))
    return {
        "name": probe_name,
        "label": probe_label,
        "row_unit": row_unit,
        "n_features": int(features.shape[1]),
        "n_fit": int(is_fit.sum()),
        "n_validation": int(is_validation.sum()),
        "n_train": int(is_train.sum()),
        "n_test": int(is_test.sum()),
        "best_alpha": best_alpha,
        "alpha_at_grid_edge": best_position in (0, len(alpha_grid) - 1),
        # 표본 외 R² (주): 기준 예측이 학습 구간의 평균이다. 미리 알 수 있는 값만 기준으로 쓴다.
        "oos_r2_train_mean": 1.0 - residual_sum / train_mean_sum,
        # 참고: 기준 예측이 테스트 구간의 평균이다 (흔히 쓰는 R² 정의)
        "r2_test_mean": 1.0 - residual_sum / test_mean_sum,
        "test_mse": residual_sum / int(is_test.sum()),
    }


# ------------------------------------------------------------------------------------------
# 대안해석 점검
# ------------------------------------------------------------------------------------------
def run_alternative_checks(
    result: PointSetResult, source_labels: np.ndarray, top_sources: list[str], config: dict[str, Any]
) -> list[dict[str, Any]]:
    """임베딩의 2차원 좌표가 RV 말고 다른 변수와 얼마나 관련되는지, 같은 이웃 점수로 잰다."""
    section = config[SECTION_NAME]
    rows = []
    for method in SAMPLE_METHODS:
        panel = result.panels[method]
        sample_frame = result.point_set.frame.iloc[panel.point_index].reset_index(drop=True)
        folds = sample_frame["fold"].to_numpy()
        sample_sources = source_labels[panel.point_index]
        is_top_source = np.isin(sample_sources, top_sources)
        hour_scores = neighbor_accuracy(panel.coordinates, sample_frame["hour_utc"].to_numpy(), folds, config)
        source_scores = neighbor_accuracy(
            panel.coordinates[is_top_source], sample_sources[is_top_source], folds[is_top_source], config
        )
        rows.append(
            {
                "method": method,
                "rv_next_r2": panel.scores[section["color_target"]]["neighbor_r2"],
                "rv_same_r2": panel.scores[section["auxiliary_color_target"]]["neighbor_r2"],
                "article_count_r2": neighbor_r2(
                    panel.coordinates, sample_frame["article_count"].to_numpy(), folds, config
                ),
                "hour": hour_scores,
                "source": source_scores,
                "n_points": int(len(sample_frame)),
                "n_top_source_points": int(is_top_source.sum()),
            }
        )
    return rows


# ------------------------------------------------------------------------------------------
# 그림
# ------------------------------------------------------------------------------------------
def prepare_figure_language(config: dict[str, Any]) -> tuple[str, str]:
    """그림 안 글자의 (언어, 글꼴 이름)을 정한다.

    글꼴 경로가 null 이면 영어로 그린다 (기본). 경로를 적었으면 그 파일이 있을 때만 그 글꼴로 한글을 쓰고,
    파일이 없으면 영어로 그린다.
    """
    font_file = config[SECTION_NAME]["figure"]["korean_font_file"]
    if font_file is None or not Path(font_file).is_file():
        if font_file is not None:
            print(f"한글 글꼴 파일이 없어 그림 안의 글자를 영어로 씁니다: {font_file}", flush=True)
        return "en", font_manager.FontProperties().get_name()
    font_manager.fontManager.addfont(font_file)
    font_name = font_manager.FontProperties(fname=font_file).get_name()
    matplotlib.rcParams["font.family"] = font_name
    matplotlib.rcParams["axes.unicode_minus"] = False
    return "ko", font_name


def compute_bin_edges(all_block_values: np.ndarray, n_bins: int) -> np.ndarray:
    """전체 블록의 값으로 분위 구간의 경계(구간 수 + 1 개)를 구한다."""
    return np.quantile(all_block_values, np.linspace(0.0, 1.0, n_bins + 1))


def assign_bins(values: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """값마다 구간 번호(0 = 가장 낮은 구간)를 돌려준다."""
    return np.clip(np.searchsorted(bin_edges[1:-1], values, side="right"), 0, len(bin_edges) - 2)


def draw_projection_grid(
    figure_rows: list[dict[str, Any]], color_target: str, bin_edges: np.ndarray, title_key: str,
    output_path: Path, language: str, config: dict[str, Any],
) -> None:
    """행 = 점 묶음, 열 = 투영 방법인 격자 그림을 그려 저장한다. result 가 None 인 행은 "미생성"으로 비운다."""
    figure_config = config[SECTION_NAME]["figure"]
    text = FIGURE_TEXT[language]
    colors = figure_config["sequential_colors"]
    if len(colors) != len(bin_edges) - 1:
        raise ValueError("sequential_colors 의 길이가 n_color_bins 와 다릅니다.")
    text_color, muted_color = "#222222", "#8a8a8a"

    n_rows = len(figure_rows)
    figure, axes = plt.subplots(
        n_rows, len(SAMPLE_METHODS), figsize=(11.6, 3.15 * n_rows + 0.6), squeeze=False, layout="constrained"
    )
    for row_number, figure_row in enumerate(figure_rows):
        result: PointSetResult | None = figure_row["result"]
        for column_number, method in enumerate(SAMPLE_METHODS):
            axis = axes[row_number, column_number]
            for spine in axis.spines.values():
                spine.set_color("#c8c8c8")
                spine.set_linewidth(0.8)
            if row_number == 0:
                axis.set_title(METHOD_TITLES[method], fontsize=12, color=text_color, pad=8)
            if column_number == 0:
                axis.set_ylabel(figure_row["label"], fontsize=10.5, color=text_color, labelpad=8)
            if result is None:
                axis.set_xticks([])
                axis.set_yticks([])
                axis.set_facecolor("#f6f6f6")
                axis.text(
                    0.5, 0.5, text["not_generated"], transform=axis.transAxes,
                    ha="center", va="center", fontsize=11, color=muted_color,
                )
                continue
            panel = result.panels[method]
            point_values = result.point_set.frame[color_target].to_numpy()[panel.point_index]
            point_colors = np.asarray(colors)[assign_bins(point_values, bin_edges)]
            # 점은 해시 순서(무작위와 같은 순서)로 찍으므로 특정 구간이 다른 구간을 덮지 않는다
            axis.scatter(
                panel.coordinates[:, 0], panel.coordinates[:, 1], c=point_colors,
                s=figure_config["point_size"], linewidths=0, alpha=0.9,
            )
            axis.tick_params(labelsize=7.5, colors=muted_color, length=2.5, width=0.6)
            axis.text(
                0.03, 0.97,
                f"{text['neighbor_r2']} {panel.scores[color_target]['neighbor_r2']:.3f}\n"
                f"({text['no_relation']} {no_relation_level(config):.3f})",
                transform=axis.transAxes, ha="left", va="top", fontsize=8, color=text_color, linespacing=1.35,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            )
    color_bar = figure.colorbar(
        ScalarMappable(norm=BoundaryNorm(bin_edges, len(colors)), cmap=ListedColormap(colors)),
        ax=axes, location="right", shrink=min(1.0, 2.2 / n_rows), aspect=22, pad=0.02,
        spacing="uniform", ticks=bin_edges, format="%.2f",
    )
    color_bar.set_label(text["decile_bar"].format(target=color_target), fontsize=9.5, color=text_color)
    color_bar.ax.tick_params(labelsize=7.5, colors=text_color, length=2.5, width=0.6)
    color_bar.outline.set_visible(False)
    figure.suptitle(text[title_key].format(target=color_target), fontsize=13, color=text_color)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Software 항목을 빼서, 같은 내용이면 같은 파일이 나오게 한다
    figure.savefig(output_path, dpi=figure_config["dpi"], metadata={"Software": None})
    plt.close(figure)


# ------------------------------------------------------------------------------------------
# 판정
# ------------------------------------------------------------------------------------------
def judge_against_criteria(
    encoder_results: dict[str, PointSetResult | None], numeric_results: dict[str, PointSetResult],
    probes: dict[str, dict[str, Any]], config: dict[str, Any],
) -> dict[str, Any]:
    """실행 전에 고정한 세 조건을 따져 판정을 만든다. 조건마다 근거가 된 값을 함께 돌려준다."""
    section = config[SECTION_NAME]
    criteria = section["verdict"]
    color_target = section["color_target"]
    available_encoders = [name for name, result in encoder_results.items() if result is not None]
    missing_encoders = [name for name, result in encoder_results.items() if result is None]

    embedding_values = {
        (encoder_name, method): encoder_results[encoder_name].panels[method].scores[color_target]["neighbor_r2"]
        for encoder_name in available_encoders
        for method in SAMPLE_METHODS
    }
    numeric_a_name = section["numeric_rows"][0]["name"]
    numeric_values = {
        method: numeric_results[numeric_a_name].panels[method].scores[color_target]["neighbor_r2"]
        for method in SAMPLE_METHODS
    }
    numeric_probe_r2 = probes[numeric_a_name]["oos_r2_train_mean"]
    probe_values = {encoder_name: probes[encoder_name]["oos_r2_train_mean"] for encoder_name in available_encoders}

    condition_1 = all(value < criteria["embedding_neighbor_r2_max"] for value in embedding_values.values())
    condition_2 = all(value >= criteria["numeric_a_neighbor_r2_min"] for value in numeric_values.values())
    # 수치(A) 의 표본 외 R² 가 0 이하면 "그 10% 미만"이라는 비교가 뜻을 잃으므로 충족으로 보지 않는다
    condition_3_computable = numeric_probe_r2 > 0
    condition_3 = condition_3_computable and all(
        value < criteria["probe_ratio_max"] * numeric_probe_r2 for value in probe_values.values()
    )
    failed_conditions = [
        number for number, satisfied in ((1, condition_1), (2, condition_2), (3, condition_3)) if not satisfied
    ]
    return {
        "available_encoders": available_encoders,
        "missing_encoders": missing_encoders,
        "embedding_values": embedding_values,
        "numeric_values": numeric_values,
        "numeric_probe_r2": numeric_probe_r2,
        "probe_values": probe_values,
        "conditions": {1: condition_1, 2: condition_2, 3: condition_3},
        "condition_3_computable": condition_3_computable,
        "failed_conditions": failed_conditions,
        "consistent": not failed_conditions,
    }


# ------------------------------------------------------------------------------------------
# 보고서
# ------------------------------------------------------------------------------------------
def format_number(value: float | None, digits: int = 4) -> str:
    """표에 넣을 숫자 표기. 값이 없으면 줄표."""
    return "—" if value is None else f"{value:.{digits}f}"


def format_alpha(alpha: float) -> str:
    """정칙화 강도 표기 (10의 거듭제곱 격자라 지수로 적는다)."""
    return f"10^{np.log10(alpha):g}"


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """마크다운 표를 줄 목록으로 만든다."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def build_panel_metric_rows(
    results: list[PointSetResult], target_name: str, methods: list[str], config: dict[str, Any]
) -> list[list[str]]:
    """패널별 지표 표의 행을 만든다. 이웃 R² 는 일반 겹과 블록 묶음 겹을 나란히 두고 관계 없음 기준을 함께 적는다."""
    rows = []
    for result in results:
        for method in methods:
            panel = result.panels[method]
            scores = panel.scores[target_name]
            rows.append(
                [
                    result.point_set.label,
                    METHOD_TITLES[method],
                    f"{len(panel.point_index):,}",
                    format_number(scores["neighbor_r2"]),
                    format_number(scores["neighbor_r2_block_grouped"]),
                    format_number(no_relation_level(config)),
                    format_number(scores["spearman_axis_1"]),
                    format_number(scores["spearman_axis_2"]),
                ]
            )
    return rows


def describe_verdict(verdict: dict[str, Any], encoder_labels: dict[str, str], config: dict[str, Any]) -> list[str]:
    """판정 절의 줄들을 만든다."""
    criteria = config[SECTION_NAME]["verdict"]
    provisional = bool(verdict["missing_encoders"])
    available_text = ", ".join(encoder_labels[name] for name in verdict["available_encoders"])
    missing_text = ", ".join(encoder_labels[name] for name in verdict["missing_encoders"])
    if verdict["consistent"]:
        headline = "논문과 일치"
    else:
        headline = "불일치 (어긋난 조건: " + ", ".join(f"조건 {number}" for number in verdict["failed_conditions"]) + ")"
    lines = [f"**판정: {headline}**" + (f" — 잠정 ({available_text} 만 본 결과)" if provisional else ""), ""]
    if provisional:
        lines += [
            f"{missing_text} 의 임베딩이 아직 없어 조건 1과 조건 3은 {available_text} 만으로 따졌다. "
            "나머지 인코더를 만든 뒤 다시 실행해야 판정이 확정된다.",
            "",
        ]
    embedding_text = ", ".join(
        f"{encoder_labels[encoder_name]} {METHOD_TITLES[method]} {value:.4f}"
        for (encoder_name, method), value in verdict["embedding_values"].items()
    )
    numeric_text = ", ".join(f"{METHOD_TITLES[method]} {value:.4f}" for method, value in verdict["numeric_values"].items())
    probe_text = ", ".join(f"{encoder_labels[name]} {value:.4f}" for name, value in verdict["probe_values"].items())
    threshold_3 = criteria["probe_ratio_max"] * verdict["numeric_probe_r2"]
    mark = {True: "충족", False: "**어긋남**"}
    condition_3_note = "" if verdict["condition_3_computable"] else " 수치(A) 의 값이 0 이하라 비교할 수 없어 어긋남으로 적는다."
    lines += build_markdown_table(
        ["조건", "기준", "값", "결과"],
        [
            ["1", f"임베딩 패널의 이웃 R² 가 모두 {criteria['embedding_neighbor_r2_max']} 미만",
             embedding_text, mark[verdict["conditions"][1]]],
            ["2", f"수치(A) 패널의 이웃 R² 가 {criteria['numeric_a_neighbor_r2_min']} 이상 (세 패널 모두)",
             numeric_text, mark[verdict["conditions"][2]]],
            ["3", f"임베딩 탐침의 표본 외 R² 가 수치(A) 의 {criteria['probe_ratio_max']:.0%} 미만",
             f"임베딩: {probe_text} / 수치(A): {verdict['numeric_probe_r2']:.4f} → 기준선 {threshold_3:.4f}.{condition_3_note}",
             mark[verdict["conditions"][3]]],
        ],
    )
    return lines


def describe_sensitivity(
    verdict: dict[str, Any], encoder_results: dict[str, PointSetResult | None],
    numeric_results: dict[str, PointSetResult], probes: dict[str, dict[str, Any]],
    encoder_labels: dict[str, str], config: dict[str, Any],
) -> list[str]:
    """판정에 쓰지 않은 보조 지표로 조건을 따지면 결과가 달라지는지 정리한다."""
    section = config[SECTION_NAME]
    criteria = section["verdict"]
    color_target = section["color_target"]
    numeric_a_name = section["numeric_rows"][0]["name"]
    mark = {True: "충족", False: "어긋남"}
    rows = []
    for encoder_name in verdict["available_encoders"]:
        result = encoder_results[encoder_name]
        grouped_values = [result.panels[method].scores[color_target]["neighbor_r2_block_grouped"] for method in SAMPLE_METHODS]
        rows.append(
            ["1", f"{encoder_labels[encoder_name]}: 같은 블록의 기사를 한 겹에 묶은 교차검증",
             ", ".join(f"{METHOD_TITLES[method]} {value:.4f}" for method, value in zip(SAMPLE_METHODS, grouped_values)),
             mark[all(value < criteria["embedding_neighbor_r2_max"] for value in grouped_values)]]
        )
        full_value = result.panels["pca_full"].scores[color_target]["neighbor_r2"]
        rows.append(
            ["1", f"{encoder_labels[encoder_name]}: 전체 기사로 계산한 PCA", f"{full_value:.4f}",
             mark[full_value < criteria["embedding_neighbor_r2_max"]]]
        )
    numeric_full_value = numeric_results[numeric_a_name].panels["pca_full"].scores[color_target]["neighbor_r2"]
    rows.append(
        ["2", "수치(A): 전체 블록으로 계산한 PCA", f"{numeric_full_value:.4f}",
         mark[numeric_full_value >= criteria["numeric_a_neighbor_r2_min"]]]
    )
    for encoder_name in verdict["available_encoders"]:
        same_row_numeric = probes[f"{numeric_a_name}_on_articles"]["oos_r2_train_mean"]
        embedding_value = probes[encoder_name]["oos_r2_train_mean"]
        rows.append(
            ["3", f"{encoder_labels[encoder_name]}: 수치(A) 도 같은 기사 행에서 평가",
             f"임베딩 {embedding_value:.4f} / 수치(A) {same_row_numeric:.4f}",
             mark[same_row_numeric > 0 and embedding_value < criteria["probe_ratio_max"] * same_row_numeric]]
        )
        embedding_alt = probes[encoder_name]["r2_test_mean"]
        numeric_alt = probes[numeric_a_name]["r2_test_mean"]
        rows.append(
            ["3", f"{encoder_labels[encoder_name]}: 기준 예측을 테스트 구간 평균으로 바꾼 R²",
             f"임베딩 {embedding_alt:.4f} / 수치(A) {numeric_alt:.4f}",
             mark[numeric_alt > 0 and embedding_alt < criteria["probe_ratio_max"] * numeric_alt]]
        )
        block_probe = probes[f"{encoder_name}_block"]
        rows.append(
            ["3", f"{encoder_labels[encoder_name]}: 블록 벡터(기사가 있는 블록)로 한 탐침",
             f"임베딩 {block_probe['oos_r2_train_mean']:.4f} / 수치(A) {verdict['numeric_probe_r2']:.4f}",
             mark[verdict["numeric_probe_r2"] > 0
                  and block_probe["oos_r2_train_mean"] < criteria["probe_ratio_max"] * verdict["numeric_probe_r2"]]]
        )
    return build_markdown_table(["조건", "바꿔 본 것", "값", "이 값으로 따지면"], rows)


def write_report(
    report_path: Path, config: dict[str, Any], verdict: dict[str, Any],
    encoder_results: dict[str, PointSetResult | None], block_vector_results: dict[str, PointSetResult | None],
    numeric_results: dict[str, PointSetResult], probes: dict[str, dict[str, Any]],
    alternative_checks: dict[str, list[dict[str, Any]]], context: dict[str, Any],
) -> None:
    """보고서(마크다운)를 쓴다. 실행 시각·소요 시간은 적지 않는다 (다시 실행해도 같은 파일이 나오게)."""
    section = config[SECTION_NAME]
    figure_config = section["figure"]
    color_target, auxiliary_target = section["color_target"], section["auxiliary_color_target"]
    encoder_labels = context["encoder_labels"]
    available_results = [result for result in encoder_results.values() if result is not None]
    available_block_results = [result for result in block_vector_results.values() if result is not None]
    numeric_result_list = list(numeric_results.values())
    n_folds = section["neighbor_score"]["n_folds"]
    metric_headers = [
        "점 묶음", "투영", "점 수", f"이웃 R² (일반 {n_folds}겹)", f"이웃 R² (블록 묶음 {n_folds}겹)",
        "관계 없음 기준 (−1/k)", "축 1 상관", "축 2 상관",
    ]
    grouped_note = (
        "\"—\" 는 점 하나가 블록 하나인 점 묶음이다. 블록을 묶을 것이 없어 블록 묶음 교차검증이 일반 교차검증과 같다."
    )
    figure_dir = figure_config["dir_name"]

    lines = [
        "# Fig. 5 확인: 저차원 투영에서 뉴스 임베딩과 수치 입력은 RV 수준과 어떤 관계인가",
        "",
        "이 문서는 `scripts/fig5_projection.py` 가 만든다. 설정은 `config.yaml` 의 `fig5_projection` 절에 있다.",
        "",
        "- 대상 주장 (Teng & Chiou 2026, 2.3절과 Fig. 5): 수치 입력은 PCA·UMAP·t-SNE 투영에서 RV 수준을 따라 "
        "가지런한 기울기를 이루지만, 뉴스 임베딩은 세 인코더 모두에서 RV 수준과 무관하게 뒤섞인다.",
        f"- 지금 있는 임베딩: {', '.join(encoder_labels[name] for name in verdict['available_encoders']) or '없음'}"
        + (f" / 아직 없는 임베딩: {', '.join(encoder_labels[name] for name in verdict['missing_encoders'])}"
           if verdict["missing_encoders"] else ""),
        "",
        "## 1. 판정",
        "",
        *describe_verdict(verdict, encoder_labels, config),
        "",
        "판정 기준은 실행 전에 고정했다 (`fig5_projection.verdict`). 조건 1은 그림에 실린 표본 패널(기사 단위, "
        f"색 변수 `{color_target}`)의 값으로, 조건 3은 학습 구간 평균을 기준 예측으로 한 표본 외 R² 로 따진다.",
        "",
        "### 1.1 보조 지표로 따지면 달라지는가",
        "",
        "아래는 판정에 쓰지 않은 값이다. 판정이 계산 방식 하나에 기대고 있지 않은지 보려고 함께 적는다.",
        "",
        *describe_sensitivity(verdict, encoder_results, numeric_results, probes, encoder_labels, config),
        "",
        "## 2. 그림",
        "",
        f"![Fig. 5 확인]({figure_dir}/{figure_config['main_file']})",
        "",
        f"행은 점 묶음, 열은 투영 방법이다. 점의 색은 `{color_target}`(다음 블록의 로그 RV, 논문 색 막대의 "
        "log RV_{t+1})를 전체 블록 기준 10분위 구간으로 나눈 것으로, 밝을수록 낮고 어두울수록 높다. "
        "패널 왼쪽 위의 숫자는 그 패널의 이웃 R² 와 관계 없음 기준이다 (3절).",
        "",
        "수치(B) 는 RV 계열(`log_rv`, `log_bv`)을 뺀 수치 입력과의 비교다. RV 계열을 빼도 남은 입력(`ret`, `vol`)이 RV 수준과 "
        "얼마나 관련되는지 보려는 것이고, 판정에는 쓰지 않는다.",
        "",
        f"보조 그림 — 색을 같은 블록의 `{auxiliary_target}` 로 바꾼 것:",
        "",
        f"![색 = {auxiliary_target}]({figure_dir}/{figure_config['auxiliary_color_file']})",
        "",
        "보조 그림 — 블록 벡터(블록 안 기사 벡터의 평균, 기사가 있는 블록만):",
        "",
        f"![블록 벡터]({figure_dir}/{figure_config['block_vector_file']})",
        "",
        "## 3. 패널별 지표",
        "",
        f"- **이웃 R²**: 2차원 좌표에서 k = {section['neighbor_score']['k']} 최근접 이웃의 평균으로 각 점의 값을 "
        f"예측했을 때의 R². {section['neighbor_score']['n_folds']}겹 교차검증이며, 예측할 점이 속한 겹은 이웃 후보에서 뺀다.",
        f"- **관계 없음 기준 (−1/k)**: 좌표가 타깃과 아무 관계가 없을 때 이웃 R² 의 기대값은 0 이 아니라 −1/k = "
        f"{no_relation_level(config):.4f} 이다. 이웃 {section['neighbor_score']['k']}개의 평균에도 잡음이 남아서, "
        "전체 평균으로 답하는 것보다 그만큼 못하기 때문이다. 이웃 R² 가 이 값 근처면 \"관계가 보이지 않는다\"로 읽는다.",
        "- **이웃 R² (블록 묶음 겹)**: 같은 블록의 기사를 모두 한 겹에 넣은 교차검증. 같은 블록의 기사는 타깃 값이 "
        "똑같아서, 서로 이웃이 되면 답을 그대로 베끼게 된다. 그 효과를 뺀 값이다 (기사 단위 점 묶음에만 해당). "
        "일반 겹의 값과 나란히 적는다.",
        "- **축 상관**: 각 좌표와 타깃 사이의 스피어만 상관계수.",
        "",
        f"### 3.1 주 지표 — 타깃 `{color_target}` (다음 블록의 로그 RV)",
        "",
        *build_markdown_table(
            metric_headers,
            build_panel_metric_rows([*available_results, *numeric_result_list], color_target, SAMPLE_METHODS, config),
        ),
        "",
        grouped_note,
        "",
        "### 3.2 PCA 를 전체 점으로 계산한 경우",
        "",
        *build_markdown_table(
            metric_headers,
            build_panel_metric_rows(
                [*available_results, *available_block_results, *numeric_result_list], color_target, ["pca_full"], config
            ),
        ),
        "",
        "PCA 두 성분이 설명하는 분산의 비율:",
        "",
        *build_markdown_table(
            ["점 묶음", "표본: 성분 1", "표본: 성분 2", "전체: 성분 1", "전체: 성분 2"],
            [
                [
                    result.point_set.label,
                    *(format_number(ratio) for ratio in result.panels["pca"].explained_variance_ratio),
                    *(format_number(ratio) for ratio in result.panels["pca_full"].explained_variance_ratio),
                ]
                for result in [*available_results, *available_block_results, *numeric_result_list]
            ],
        ),
        "",
        "### 3.3 보조 — 블록 벡터",
        "",
        *build_markdown_table(
            metric_headers, build_panel_metric_rows(available_block_results, color_target, SAMPLE_METHODS, config)
        ),
        "",
        f"### 3.4 보조 — 타깃을 같은 블록의 `{auxiliary_target}` 로 바꾼 경우",
        "",
        f"수치(A) 는 `{auxiliary_target}` 를 입력으로 직접 갖고 있으므로 이 표에서 값이 높은 것은 당연하다.",
        "",
        *build_markdown_table(
            metric_headers,
            build_panel_metric_rows(
                [*available_results, *available_block_results, *numeric_result_list], auxiliary_target, SAMPLE_METHODS,
                config,
            ),
        ),
        "",
        "## 4. 선형 탐침 (원래 차원 그대로)",
        "",
        f"릿지 회귀로 `{section['linear_probe']['target']}` 를 맞춘다. 학습은 테스트 구간 이전, 평가는 테스트 구간"
        f"({context['test_start_text']} 이후)이다. 정칙화 강도는 학습 구간 안에서만 고른다: "
        f"{context['validation_start_text']} 이전 행으로 맞추고 그 뒤(학습 구간의 마지막 "
        f"{section['linear_probe']['validation_fraction_of_train_blocks']:.0%} 블록) 행의 오차가 가장 작은 값을 고른 뒤, "
        "학습 구간 전체로 다시 맞춘다. 입력은 맞추는 행의 평균·표준편차로 표준화한다.",
        "",
        *build_markdown_table(
            ["입력", "행의 단위", "차원", "학습 행", "테스트 행", "고른 강도", "표본 외 R² (기준: 학습 평균)",
             "R² (기준: 테스트 평균)", "테스트 MSE"],
            [
                [
                    probe["label"], probe["row_unit"], str(probe["n_features"]), f"{probe['n_train']:,}",
                    f"{probe['n_test']:,}",
                    format_alpha(probe["best_alpha"]) + (" (격자 끝)" if probe["alpha_at_grid_edge"] else ""),
                    format_number(probe["oos_r2_train_mean"]), format_number(probe["r2_test_mean"]),
                    format_number(probe["test_mse"]),
                ]
                for probe in probes.values()
            ],
        ),
        "",
        "- 표본 외 R² (기준: 학습 평균) = 1 − Σ(y − ŷ)² / Σ(y − 학습 구간 평균)². 판정(조건 3)에 쓰는 값이다.",
        "- 임베딩 탐침은 기사 행, 수치 탐침은 블록 행에서 평가하므로 행의 구성이 다르다. 같은 행에서 비교한 값은 "
        "\"기사 행\"이라고 적은 수치 탐침이다.",
        "- \"(격자 끝)\"은 고른 강도가 격자의 가장자리라는 뜻이다. 더 넓은 격자에서는 다른 값이 뽑힐 수 있다. "
        "입력이 2~4개뿐인 수치 탐침에서 가장 작은 강도가 뽑히는 것은 정칙화가 사실상 필요 없다는 뜻이다.",
        "",
        "## 5. 대안해석 점검",
        "",
        "임베딩의 2차원 좌표가 RV 보다 다른 변수와 더 관련되어 있는지 같은 이웃 점수로 잰다. 연속 변수는 R², "
        "범주형 변수는 정확도다. 정확도는 R² 와 눈금이 다르므로, 가장 흔한 범주만 답할 때의 정확도(기준)와 "
        "\"기준 대비 개선 비율\" = (정확도 − 기준) ÷ (1 − 기준) 을 함께 적는다. 이 비율은 R² 처럼 1 이면 모두 맞힌다는 "
        "뜻이고, 0 이하면 좌표가 가장 흔한 범주만 답하는 것보다 나을 게 없다는 뜻이다.",
        "",
    ]
    for encoder_name, check_rows in alternative_checks.items():
        lines += [
            f"### {encoder_labels[encoder_name]} (기사 단위 표본)",
            "",
            *build_markdown_table(
                ["투영", f"`{color_target}` R²", f"`{auxiliary_target}` R²", "블록당 기사 수 R²",
                 "시간대(UTC 시) 정확도 / 기준 / 개선 비율", "출처 상위 "
                 f"{section['alternative_checks']['top_n_sources']}개 정확도 / 기준 / 개선 비율"],
                [
                    [
                        METHOD_TITLES[row["method"]], format_number(row["rv_next_r2"]), format_number(row["rv_same_r2"]),
                        format_number(row["article_count_r2"]),
                        " / ".join(format_number(row["hour"][key]) for key in ("accuracy", "baseline_accuracy", "improvement_ratio")),
                        " / ".join(format_number(row["source"][key]) for key in ("accuracy", "baseline_accuracy", "improvement_ratio")),
                    ]
                    for row in check_rows
                ],
            ),
            "",
            f"R² 열의 관계 없음 기준은 −1/k = {no_relation_level(config):.4f} 이다.",
            "",
            f"출처 비교는 표본 가운데 상위 {section['alternative_checks']['top_n_sources']}개 출처"
            f"({', '.join(context['top_sources'])})의 기사 {check_rows[0]['n_top_source_points']:,}건만으로 한다 "
            f"(표본 {check_rows[0]['n_points']:,}건 중).",
            "",
        ]
    lines += [
        "## 6. 설정",
        "",
        "```yaml",
        yaml.safe_dump({SECTION_NAME: section}, allow_unicode=True, sort_keys=False, width=110).rstrip(),
        "```",
        "",
        "점의 수:",
        "",
        *build_markdown_table(
            ["점 묶음", "단위", "전체 점 수", "표본 점 수", "차원"],
            [
                [
                    result.point_set.label, {"article": "기사", "block": "블록"}[result.point_set.unit],
                    f"{len(result.point_set.frame):,}", f"{len(result.panels['pca'].point_index):,}",
                    str(result.point_set.features.shape[1]),
                ]
                for result in [*available_results, *available_block_results, *numeric_result_list]
            ],
        ),
        "",
        "색 구간의 경계 (전체 블록 기준 10분위):",
        "",
        *build_markdown_table(
            ["변수", *(f"{position * 10}%" for position in range(section["n_color_bins"] + 1))],
            [
                [f"`{target_name}`", *(f"{edge:.3f}" for edge in edges)]
                for target_name, edges in context["bin_edges"].items()
            ],
        ),
        "",
        "입력 파일 (읽기만 했다):",
        "",
        *build_markdown_table(
            ["파일", "SHA-256"], [[f"`{name}`", f"`{digest}`"] for name, digest in context["input_file_sha256"].items()]
        ),
        "",
        "실행 환경:",
        "",
        *build_markdown_table(["항목", "버전"], [[name, version] for name, version in context["environment"].items()]),
        "",
        f"그림 안의 글자: {'한국어' if context['figure_language'] == 'ko' else '영어'} (글꼴 {context['figure_font']})",
        "",
        "## 7. 가정 목록",
        "",
        "논문은 Fig. 5 를 어떻게 그렸는지(점의 단위, 표본, 전처리, 투영 설정) 밝히지 않았다. 아래는 모두 가정이다.",
        "",
        "### 7.1 사용자가 정한 것",
        "",
        "- 점의 단위: 뉴스는 기사 1건, 수치는 30분 블록 1개. 보조로 블록 안 기사 벡터를 평균한 블록 벡터(기사가 있는 블록만).",
        f"- 색: 기사가 속한 블록의 `{color_target}`(다음 블록의 로그 RV)를 10분위 구간으로 나눈다. 보조로 같은 블록의 "
        f"`{auxiliary_target}`.",
        f"- 표본: 전체 기간에서 식별자의 해시 순으로 {section['n_sample']:,}개. PCA 는 전체로도 계산한다.",
        "- 전처리: 각 차원을 표본 기준으로 표준화한 뒤 투영한다.",
        f"- PCA 2개 성분 / UMAP n_neighbors={section['umap']['n_neighbors']}, min_dist={section['umap']['min_dist']}, "
        f"거리 {section['umap']['metric_embedding']}(임베딩)·{section['umap']['metric_numeric']}(수치), "
        f"random_state={section['umap']['random_state']} / t-SNE perplexity={section['tsne']['perplexity']}, "
        f"init={section['tsne']['init']}, random_state={section['tsne']['random_state']}.",
        "- 고정 시드는 \"난수 미사용\" 규칙의 예외다. UMAP 과 t-SNE 는 초기화와 최적화에 난수가 필요하다.",
        "- 수치 입력은 (A) `log_rv, log_bv, ret, vol` 과 (B) `ret, vol` 두 가지. (B) 는 RV 계열을 뺀 수치 입력과의 비교다.",
        "- 그림 안의 글자는 기본이 영어다. 한글 글꼴 경로를 설정에 적고 그 파일이 있을 때만 한글 라벨을 쓴다.",
        f"- 이웃 점수는 k = {section['neighbor_score']['k']}, {section['neighbor_score']['n_folds']}겹 교차검증. "
        "축 상관은 스피어만.",
        "- 선형 탐침은 릿지 회귀, 학습은 테스트 구간 이전, 평가는 테스트 구간, 정칙화 강도는 학습 구간 안의 시간순 검증으로만 고른다.",
        "- 대안해석의 비교 대상은 블록당 기사 수, 시간대(UTC 시), 출처 상위 5개.",
        "- 판정 기준 세 가지와 그 문턱값.",
        "",
        "### 7.2 구현하면서 내가 정한 것",
        "",
        "- **기사 집합**: 임베딩이 있는 (b) 전체 기사 66,723건을 쓴다 (BTC 태그 기사만 고르지 않는다). 논문도 출처를 "
        "가리지 않고 합쳐 썼다.",
        "- **수치 입력의 범위**: 논문의 수치 입력은 Table 2 의 14개 변수(호가 스프레드, 체결 건수, 기술 지표 등)다. "
        "우리 데이터에는 그 가운데 일부만 있어 지정한 4개로 그렸다. 수치 패널은 논문 패널 (d) 와 입력 구성이 다르다.",
        f"- **해시**: sha256(\"{section['sample_salt']}:<식별자>\"). 기사의 식별자는 `article_id`, 블록의 식별자는 "
        f"블록 시작 시각(UTC, `{BLOCK_ID_FORMAT.replace('%', '')}` 꼴)이다.",
        "- **겹 나누기**: 난수 대신 해시 순위를 겹 수로 나눈 나머지를 겹 번호로 쓴다. 블록 묶음 겹은 블록의 해시 순위로 정한다.",
        "- **이웃 R² 의 정의**: 겹 밖 예측을 모두 모은 뒤 한 번에 R² = 1 − Σ(y − ŷ)² / Σ(y − 전체 평균)² 를 구한다 "
        "(겹마다 구해 평균하지 않는다).",
        "- **블록 묶음 겹의 이웃 R²**: 지시에 없던 보조 지표다. 같은 블록의 기사는 타깃이 같아 이웃 점수를 부풀릴 수 있어 넣었다. 판정에는 쓰지 않는다.",
        "- **표준화**: 표본 패널은 표본의 평균·표준편차로, 전체 PCA 는 전체 점의 평균·표준편차로 표준화한다 (모집단 표준편차, ddof = 0).",
        "- **색 구간의 경계**: 전체 블록 29,136개의 값으로 한 번 정해 모든 패널에 같이 쓴다. 기사는 변동성이 높은 블록에 "
        "더 많으므로 기사 패널에서는 구간마다 점의 수가 같지 않다.",
        "- **색**: 논문은 무지개색을 썼지만 여기서는 한 가지 색상의 밝음 → 어두움을 쓴다. 크기의 순서가 색에서 바로 읽히고 "
        "색각 이상이 있어도 구분된다.",
        "- **t-SNE 의 나머지 설정**: scikit-learn 기본값 (거리 euclidean, Barnes-Hut 근사, 학습률 auto, 반복 1,000회). "
        "UMAP 의 나머지 설정도 umap-learn 기본값이다.",
        "- **PCA 해법**: `svd_solver=full` (난수를 쓰지 않는다).",
        "- **블록 벡터**: 블록 안 기사 벡터의 단순 평균. 기사가 없는 블록은 점으로 만들지 않는다.",
        "- **조건 2의 범위**: \"수치(A) 의 이웃 R² 가 0.3 이상\"을 세 패널 모두 0.3 이상으로 읽었다.",
        "- **조건 1의 범위**: 그림에 실린 표본 패널(기사 단위)의 값으로 따진다. 전체 PCA, 블록 벡터, 블록 묶음 겹의 값은 1.1절에 따로 적는다.",
        "- **표본 외 R² 의 기준 예측**: 학습 구간의 평균. 테스트 구간 평균을 기준으로 한 값은 참고로 함께 적는다. "
        f"두 구간의 `{section['linear_probe']['target']}` 평균이 다르기 때문에({context['train_target_mean']:.3f} 대 "
        f"{context['test_target_mean']:.3f}, 블록 기준) 두 값은 차이가 난다.",
        f"- **정칙화 강도의 격자**: 10^{section['linear_probe']['alpha_grid_log10']['start']:g} 부터 "
        f"10^{section['linear_probe']['alpha_grid_log10']['stop']:g} 까지 지수 "
        f"{section['linear_probe']['alpha_grid_log10']['step']:g} 간격. 검증 구간은 학습 구간 블록의 마지막 "
        f"{section['linear_probe']['validation_fraction_of_train_blocks']:.0%}.",
        "- **탐침의 행**: 임베딩은 기사 행(기사마다 그 블록의 타깃), 수치는 블록 행. 같은 행에서의 비교를 위해 수치 탐침을 기사 행에서도 돌렸다 (보조).",
        "- **시간대 변수**: 기사가 속한 블록의 UTC 시(0~23)를 24개 범주로 본다.",
        "- **출처 변수**: 전체 기사에서 건수가 많은 상위 5개 출처를 정하고, 표본 가운데 그 출처의 기사만 남겨 5개 범주로 분류한다 "
        "(나머지를 \"기타\"로 묶지 않는다).",
        "- **범주형 변수의 기준 정확도**: 겹마다 학습 쪽에서 가장 흔한 범주로 답했을 때의 정확도.",
        "- **기간 끝 타깃**: 마지막 블록의 `y_1` 은 기존 규칙대로 기간 밖 데이터로 채운 값을 그대로 쓴다 (수치 블록 1개에 해당, 그 블록에 기사는 없다).",
        "",
        "## 8. 재현성",
        "",
        "같은 환경에서 다시 실행하면 이 문서와 그림이 같은 파일로 나와야 한다. 아래 해시는 투영 좌표(float64)의 SHA-256 앞 16자리다.",
        "",
        *build_markdown_table(
            ["점 묶음", *(METHOD_TITLES[method] for method in [*SAMPLE_METHODS, "pca_full"])],
            [
                [result.point_set.label, *(f"`{result.panels[method].coordinates_sha256[:16]}`" for method in [*SAMPLE_METHODS, "pca_full"])]
                for result in [*available_results, *available_block_results, *numeric_result_list]
            ],
        ),
        "",
    ]
    if verdict["missing_encoders"]:
        lines += [
            "## 9. 남은 일",
            "",
            f"- {', '.join(encoder_labels[name] for name in verdict['missing_encoders'])} 임베딩을 만든 뒤 이 스크립트를 다시 "
            "실행하면 빈 행이 채워지고 판정이 확정된다 (스크립트는 고칠 필요가 없다).",
            "",
        ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------------------------------
# 실행
# ------------------------------------------------------------------------------------------
def collect_environment() -> dict[str, str]:
    """보고서에 남길 파이썬과 패키지의 버전."""
    environment = {"Python": platform.python_version()}
    for package_name in REPORTED_PACKAGES:
        try:
            environment[package_name] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            environment[package_name] = "설치 정보 없음"
    return environment


def main() -> None:
    """읽기 → 점 묶음 만들기 → 투영과 지표 → 탐침 → 대안해석 점검 → 그림 → 보고서."""
    arguments = parse_arguments()
    project_root = arguments.project_root.resolve()
    config = load_config(arguments.config or project_root / "config.yaml")
    section = config[SECTION_NAME]
    embedding_config = config["embedding"]
    processed_dir = project_root / config["paths"]["processed_dir"]
    reports_dir = project_root / config["paths"]["reports_dir"]
    figure_dir = reports_dir / section["figure"]["dir_name"]
    block_column = section["market_block_column"]
    started_at = time.perf_counter()

    block_df = load_market_blocks(config, processed_dir)
    article_df = load_articles(config, processed_dir, block_df)
    input_files = [
        config["market"]["output_file"],
        config["news"]["output_file_block_counts"],
        config["news"][embedding_config["source_file_key"]],
    ]

    # 블록 묶음 겹: 블록의 해시 순위를 겹 수로 나눈 나머지
    block_identifiers = format_block_identifiers(block_df[block_column])
    block_hash_rank = compute_hash_rank(block_identifiers, section["sample_salt"])
    block_fold_by_block_id = dict(
        zip(block_identifiers, (block_hash_rank % section["neighbor_score"]["n_folds"]).tolist())
    )
    validation_start = find_validation_start(block_df, config)
    color_targets = [section["color_target"], section["auxiliary_color_target"]]
    bin_edges = {
        target_name: compute_bin_edges(block_df[target_name].to_numpy(), section["n_color_bins"])
        for target_name in color_targets
    }
    top_sources = (
        article_df[section["source_column"]].value_counts(sort=False).sort_index()
        .sort_values(ascending=False, kind="stable").head(section["alternative_checks"]["top_n_sources"]).index.tolist()
    )
    encoder_labels = {
        encoder_name: embedding_config["encoders"][encoder_name]["display_name"]
        for encoder_name in section["encoder_rows"]
    }
    probes: dict[str, dict[str, Any]] = {}

    # --- 수치 블록 ---
    block_frame = build_point_frame(block_df, config, block_column, block_identifiers, block_fold_by_block_id)
    numeric_results: dict[str, PointSetResult] = {}
    for numeric_row in section["numeric_rows"]:
        print(f"[{numeric_row['name']}] 수치 블록 {len(block_df):,}개", flush=True)
        numeric_point_set = PointSet(
            name=numeric_row["name"], label=numeric_row["label"], kind="numeric", unit="block",
            features=block_df[numeric_row["columns"]].to_numpy(dtype=np.float64), frame=block_frame,
        )
        numeric_results[numeric_row["name"]] = analyze_point_set(numeric_point_set, config)

    # --- 임베딩 (기사 단위와 블록 벡터) ---
    encoder_results: dict[str, PointSetResult | None] = {}
    block_vector_results: dict[str, PointSetResult | None] = {}
    alternative_checks: dict[str, list[dict[str, Any]]] = {}
    article_ids = article_df[embedding_config["source_id_column"]].to_numpy()
    article_frame = build_point_frame(
        article_df, config, section["article_block_column"], [str(article_id) for article_id in article_ids],
        block_fold_by_block_id,
    )
    source_labels = article_df[section["source_column"]].to_numpy(dtype=object).astype(str)
    for encoder_name in section["encoder_rows"]:
        embedding_file_name = embedding_config["output_file_template"].format(encoder_name=encoder_name)
        embedding_path = processed_dir / embedding_file_name
        if not embedding_path.is_file():
            print(f"[{encoder_name}] 임베딩 파일이 없어 건너뜁니다 (미생성)", flush=True)
            encoder_results[encoder_name] = None
            block_vector_results[encoder_name] = None
            continue
        input_files.append(embedding_file_name)
        stored_ids, stored_matrix = load_embedding_matrix(
            embedding_path, embedding_config["article_id_column"], embedding_config["vector_column"],
            embedding_config["embedding_dimension"],
        )
        if len(stored_ids) != len(article_ids) or set(stored_ids.tolist()) != set(article_ids.tolist()):
            raise ValueError(f"임베딩 파일의 기사 id 가 기사 파일과 다릅니다: {embedding_file_name}")
        # 임베딩 행을 기사 파일의 행 순서에 맞춘다
        stored_position_by_id = {article_id: position for position, article_id in enumerate(stored_ids.tolist())}
        embedding_matrix = stored_matrix[[stored_position_by_id[article_id] for article_id in article_ids.tolist()]]
        del stored_matrix
        encoder_label = encoder_labels[encoder_name]
        print(f"[{encoder_name}] 기사 {len(article_ids):,}건 × {embedding_matrix.shape[1]}차원", flush=True)

        article_point_set = PointSet(
            name=encoder_name, label=f"{encoder_label} (기사)", kind="embedding", unit="article",
            features=embedding_matrix, frame=article_frame,
        )
        encoder_results[encoder_name] = analyze_point_set(article_point_set, config)
        alternative_checks[encoder_name] = run_alternative_checks(
            encoder_results[encoder_name], source_labels, top_sources, config
        )
        probes[encoder_name] = run_linear_probe(
            encoder_name, f"{encoder_label} 임베딩", "기사", embedding_matrix, article_frame, validation_start, config
        )

        block_vectors, first_article_rows = average_vectors_by_block(
            embedding_matrix, article_df[section["article_block_column"]]
        )
        news_block_frame = article_frame.iloc[first_article_rows].reset_index(drop=True).copy()
        news_block_identifiers = format_block_identifiers(news_block_frame["block_time"])
        news_block_frame["hash_rank"] = compute_hash_rank(news_block_identifiers, section["sample_salt"])
        news_block_frame["fold"] = news_block_frame["hash_rank"] % section["neighbor_score"]["n_folds"]
        block_point_set = PointSet(
            name=f"{encoder_name}_block", label=f"{encoder_label} (블록 벡터)", kind="embedding", unit="block",
            features=block_vectors, frame=news_block_frame,
        )
        print(f"[{encoder_name}_block] 기사가 있는 블록 {len(news_block_frame):,}개", flush=True)
        block_vector_results[encoder_name] = analyze_point_set(block_point_set, config)
        probes[f"{encoder_name}_block"] = run_linear_probe(
            f"{encoder_name}_block", f"{encoder_label} 블록 벡터 (보조)", "기사가 있는 블록", block_vectors,
            news_block_frame, validation_start, config,
        )
        del embedding_matrix, block_vectors

    # --- 수치 탐침: 블록 행(주)과 기사 행(보조, 임베딩 탐침과 같은 행) ---
    for numeric_row in section["numeric_rows"]:
        probes[numeric_row["name"]] = run_linear_probe(
            numeric_row["name"], numeric_row["label"], "블록",
            block_df[numeric_row["columns"]].to_numpy(dtype=np.float64), block_frame, validation_start, config,
        )
    for numeric_row in section["numeric_rows"]:
        probes[f"{numeric_row['name']}_on_articles"] = run_linear_probe(
            f"{numeric_row['name']}_on_articles", f"{numeric_row['label']} — 기사 행 (보조)", "기사",
            article_df[numeric_row["columns"]].to_numpy(dtype=np.float64), article_frame, validation_start, config,
        )
    print(f"탐침까지 {time.perf_counter() - started_at:.0f}초", flush=True)

    # --- 그림 ---
    language, font_name = prepare_figure_language(config)
    text = FIGURE_TEXT[language]
    label_key = "label" if language == "ko" else "label_en"
    main_rows = [
        {"label": f"{encoder_labels[name]}\n{text['article_suffix']}", "result": encoder_results[name]}
        for name in section["encoder_rows"]
    ] + [
        {"label": f"{numeric_row[label_key]}\n{text['block_suffix']}", "result": numeric_results[numeric_row["name"]]}
        for numeric_row in section["numeric_rows"]
    ]
    block_vector_rows = [
        {"label": f"{encoder_labels[name]}\n{text['block_suffix']}", "result": block_vector_results[name]}
        for name in section["encoder_rows"]
    ]
    figure_config = section["figure"]
    draw_projection_grid(
        main_rows, section["color_target"], bin_edges[section["color_target"]], "main_title",
        figure_dir / figure_config["main_file"], language, config,
    )
    draw_projection_grid(
        main_rows, section["auxiliary_color_target"], bin_edges[section["auxiliary_color_target"]], "main_title",
        figure_dir / figure_config["auxiliary_color_file"], language, config,
    )
    draw_projection_grid(
        block_vector_rows, section["color_target"], bin_edges[section["color_target"]], "block_vector_title",
        figure_dir / figure_config["block_vector_file"], language, config,
    )

    # --- 판정과 보고서 ---
    verdict = judge_against_criteria(encoder_results, numeric_results, probes, config)
    target_column = section["linear_probe"]["target"]
    test_flags = block_df[section["test_flag_column"]].to_numpy(dtype=bool)
    context = {
        "encoder_labels": encoder_labels,
        "top_sources": top_sources,
        "bin_edges": bin_edges,
        "input_file_sha256": {name: compute_file_sha256(processed_dir / name) for name in input_files},
        "environment": collect_environment(),
        "figure_language": language,
        "figure_font": font_name,
        "test_start_text": block_df.loc[test_flags, block_column].min().strftime("%Y-%m-%d %H:%M UTC"),
        "validation_start_text": validation_start.strftime("%Y-%m-%d %H:%M UTC"),
        "train_target_mean": float(block_df.loc[~test_flags, target_column].mean()),
        "test_target_mean": float(block_df.loc[test_flags, target_column].mean()),
    }
    report_path = reports_dir / section["report_file"]
    write_report(
        report_path, config, verdict, encoder_results, block_vector_results, numeric_results, probes,
        alternative_checks, context,
    )
    headline = "논문과 일치" if verdict["consistent"] else f"불일치 (조건 {verdict['failed_conditions']})"
    print(f"판정: {headline}" + (" — 잠정" if verdict["missing_encoders"] else ""), flush=True)
    print(f"보고서: {report_path}", flush=True)
    print(f"전체 {time.perf_counter() - started_at:.0f}초", flush=True)


if __name__ == "__main__":
    main()
