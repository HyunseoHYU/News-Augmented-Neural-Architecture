# News-Augmented Neural Architecture — 데이터 파이프라인과 Fig. 5 확인

Teng & Chiou (2026), "Forecasting intraday Bitcoin volatility", *Finance Research Letters* 114, 110976 을 재현하기 위한 저장소다. 두 가지가 들어 있다.

1. **데이터 파이프라인**: 30분 단위 비트코인 변동성을 뉴스와 함께 예측하는 실험에 필요한 입력(시장 변수, 예측 타깃, 뉴스 기사, 기사 임베딩)을 만들고 검증한다.
2. **Fig. 5 확인 분석**: 논문의 주장("저차원 투영에서 수치 입력은 RV 수준을 따라 기울기를 이루지만 뉴스 임베딩은 뒤섞인다")을 이 데이터로 확인한다.

- **표본 기간**: 2023-11-01 00:00 UTC ~ 2025-06-29 23:59 UTC (30분 블록 29,136개)
- **테스트 구간**: 2025-03-10 00:00 UTC 부터 (블록 5,376개)
- **현재 범위**: 데이터 단계와 Fig. 5 확인 분석까지다. 예측 모델을 학습하는 코드는 아직 없다.

보고서는 두 개이고, 둘 다 코드가 자동으로 만든다.

- [`reports/data_report.md`](reports/data_report.md): 데이터의 처리 과정, 검증 결과, 가정 (파이프라인이 만든다)
- [`reports/fig5_projection.md`](reports/fig5_projection.md): Fig. 5 확인의 그림, 지표 표, 설정, 가정, 판정 (`scripts/fig5_projection.py` 가 만든다)

## 현재 상태

| 단계 | 상태 |
|---|---|
| A. 시장 데이터 (다운로드 → 30분 블록 → 타깃) | 완료 |
| B-1. 뉴스 원본 조사와 시간대 근거 수집 | 완료 |
| B-2. 뉴스 변환·필터·중복 제거·블록 배정 | 완료 |
| C. 검증 (시장, 뉴스) | 완료 |
| D. 뉴스 임베딩 — CryptoBERT | 완료 |
| D. 뉴스 임베딩 — FinBERT, FinLang | 아직 하지 않음 |
| 분석. Fig. 5 확인 — CryptoBERT, 수치 입력 | 완료 (잠정 판정: 논문과 일치) |
| 분석. Fig. 5 확인 — FinBERT, FinLang | 임베딩이 없어 아직 하지 않음 |

FinLang 은 모델에 내장된 정규화 단계를 그대로 둘지 뺄지 정해야 실행할 수 있다 (데이터 보고서 10절).

## 파이프라인 단계

| 단계 | `--stage` | 하는 일 |
|---|---|---|
| A. 시장 | `market` | Binance 현물 BTCUSDT 1분 캔들(월별 zip)을 받아 체크섬으로 대조하고, 30분 블록별 입력 변수와 예측 타깃을 만든다 |
| B-1. 뉴스 조사 | `news_inspect` | CryptoPanic 수집본을 고정 커밋으로 받아 해시로 대조하고, 구조를 조사하고, 발행 시각의 시간대 근거를 모은다 |
| B-2. 뉴스 처리 | `news_process` | 발행 시각을 UTC 로 바꾸고, 기간으로 거르고, 중복을 없애고, 30분 블록에 배정한다 |
| C. 검증 | `validate` | 블록 수, 논문 Table 1 기술통계, 입력 변수·타깃의 재계산 대조, Table 4 형식의 블록당 기사 수 분포 |
| D. 임베딩 | `embed` | 기사 제목을 인코더에 넣어 기사 1건당 768차원 벡터를 만들고 검증한다 |
| 보고서 | `report` | 단계별 요약으로 `reports/data_report.md` 를 다시 만든다 |

`--stage all` 은 위 단계를 순서대로 실행한다.

## 결과 파일

`data/processed/` 에 만들어진다. `data/` 는 저장소에 올리지 않았다. 파이프라인을 실행하면 다시 만들어지고, 파일별 SHA-256 은 보고서에 적혀 있어 대조할 수 있다.

| 파일 | 행 수 | 내용 |
|---|---|---|
| `market_30min.parquet` | 29,136 | 블록별 `rv`, `bv`, `ret`, `vol`, `log_rv`, `log_bv`, 타깃 `y_1`~`y_4`, 테스트 구간 표시 |
| `news_articles_all.parquet` | 66,723 | (b) 기간 내 전체 기사: 제목, 발행 시각, 블록, 코인 목록, 출처 등 |
| `news_articles_btc.parquet` | 19,394 | (a) BTC 태그가 붙은 기사 ((b) 의 부분집합) |
| `news_block_counts.parquet` | 29,136 | 블록별 기사 수 (`n_news_btc`, `n_news_all`) |
| `emb_cryptobert.parquet` | 66,723 | `article_id`, `embedding` (길이 768 고정 float32 배열) |

변수의 정의 (r_j 는 블록 안의 1분 로그수익률):

- `rv` = Σ r_j² (실현분산)
- `bv` = (π/2)·Σ |r_j|·|r_{j−1}| (bipower variation)
- `ret` = Σ r_j, `vol` = 1분 거래량의 합
- `y_h` = ln(rv_{t+1} + … + rv_{t+h}), h = 1~4 (다음 h개 블록의 rv 합의 로그)

임베딩 파일의 `article_id` 는 기사 파일의 `news_id` 와 같은 값이다.

## Fig. 5 확인 분석

논문 Fig. 5 는 뉴스 임베딩과 수치 입력을 PCA·UMAP·t-SNE 로 2차원에 투영하고 점을 RV 수준으로 칠한 그림이다. [`scripts/fig5_projection.py`](scripts/fig5_projection.py) 가 같은 그림을 이 데이터로 그리고, 눈으로 보는 것에 더해 수치 지표를 계산한다. 논문은 그림을 어떻게 그렸는지 밝히지 않았으므로 점의 단위, 표본, 전처리, 투영 설정은 모두 가정이고 분석 보고서 7절에 적혀 있다.

<img src="reports/figures/fig5_projection.png" alt="Fig. 5 확인: 2차원 투영" width="640">

행은 CryptoBERT 임베딩(기사 1건 = 점 1개), 수치(A) `log_rv, log_bv, ret, vol`, 수치(B) `ret, vol`(RV 계열을 뺀 수치 입력과의 비교)이다. 색은 `y_1`(다음 블록의 로그 RV)의 10분위 구간이고 밝을수록 낮다. FinBERT 와 FinLang 행은 임베딩이 없어 비어 있다.

| 지표 (타깃 `y_1`) | CryptoBERT | 수치(A) | 수치(B) |
|---|---|---|---|
| 이웃 R² — PCA / UMAP / t-SNE (표본 10,000점) | −0.062 / −0.059 / −0.058 | 0.627 / 0.623 / 0.625 | 0.503 / 0.502 / 0.501 |
| 선형 탐침의 표본 외 R² (테스트 구간) | 0.0058 | 0.6505 | 0.3435 |

- **이웃 R²**: 2차원 좌표에서 15개 최근접 이웃의 평균으로 각 점의 `y_1` 을 예측했을 때의 R² (5겹 교차검증). 좌표가 `y_1` 과 아무 관계가 없을 때의 기대값은 0 이 아니라 −1/15 = −0.067 이다. CryptoBERT 의 값은 그 근처다.
- **선형 탐침**: 원래 차원(임베딩 768차원, 수치 2~4개) 그대로 릿지 회귀를 맞춰 테스트 구간(2025-03-10 이후)에서 잰 표본 외 R².
- **판정**: 실행 전에 고정한 세 조건(임베딩 이웃 R² < 0.05, 수치(A) 이웃 R² ≥ 0.3, 임베딩 탐침 R² 가 수치(A) 의 10% 미만)을 모두 충족해 "논문과 일치"다. 다만 CryptoBERT 만 본 **잠정** 판정이고, FinBERT·FinLang 임베딩을 만든 뒤 다시 실행해야 확정된다.
- **대안해석 점검**: 임베딩의 2차원 좌표는 블록당 기사 수나 시간대와도 관계가 보이지 않고, 기사의 출처와는 관련된다 (상위 5개 출처를 맞히는 정확도 0.42~0.50, 기준 0.25).
- **수치 입력의 차이**: 논문의 수치 입력은 14개 변수(호가 스프레드, 체결 건수, 기술 지표 등)다. 이 데이터에는 일부만 있어 4개로 그렸으므로 수치 패널은 논문 패널 (d) 와 입력 구성이 다르다.

보조 그림(색을 같은 블록의 `log_rv` 로 바꾼 것, 블록 벡터), 패널별 지표 전체, 보조 지표로 따진 판정은 [`reports/fig5_projection.md`](reports/fig5_projection.md) 에 있다.

## 실행 방법

Python 3.12 기준이다.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
sudo apt install -y unrar        # 뉴스 원본(RAR)을 푸는 데 필요

.venv/bin/python run_pipeline.py --stage all      # 파이프라인 전체
.venv/bin/python run_pipeline.py --stage market   # 단계 하나만

.venv/bin/python scripts/fig5_projection.py       # Fig. 5 확인 분석 (파이프라인 결과 파일이 있어야 한다)
```

- **인터넷 연결**이 필요하다. 시장 데이터, 뉴스 수집본, 모델 파일을 내려받는다. 이미 받은 파일은 다시 받지 않는다.
- **다시 실행해도 같은 결과**가 나온다. 난수를 쓰지 않고, 받은 파일은 매번 해시로 대조한다.
- **종료 코드 2** 는 오류가 아니라 연구자의 결정이 필요해 멈췄다는 뜻이다. 보고서는 그때까지의 내용으로 만들어진다.
- **임베딩**은 CPU(8코어)에서 인코더 하나에 약 15분이 걸린다. 첫 실행은 인코딩하고, 두 번째 실행은 처음부터 다시 인코딩해 첫 결과와 비교하며, 그 뒤로는 건너뛴다. `requirements.txt` 의 torch 는 CPU 용 빌드로 고정되어 있다.
- **데이터 보고서 5절**(시간대 근거)은 기사 원문 페이지를 조회한 결과다. 새로 내려받은 환경에서는 다시 조회하므로 이 절의 숫자가 달라질 수 있다. 결과 파일에는 영향이 없다.
- **Fig. 5 확인 분석**은 CPU(8코어)에서 약 4분이 걸리고 메모리를 약 4GB 까지 쓴다. `data/` 는 읽기만 하고 `reports/` 에만 쓴다. UMAP 과 t-SNE 는 난수가 필요해 고정 시드를 쓴다 ("난수를 쓰지 않는다"는 규칙의 예외). 표본과 교차검증의 겹은 해시 순서로 정한다. 같은 환경에서 두 번 실행해 보고서와 그림이 같은 파일로 나오는 것을 확인했다.
- **그림 안의 글자**는 기본이 영어다. `config.yaml` 의 `fig5_projection.figure.korean_font_file` 에 한글 글꼴 경로를 적고 그 파일이 있으면 한글로 그린다.

설정값은 모두 [`config.yaml`](config.yaml) 에 있고 코드에는 값을 적지 않았다. 다른 자산이나 기간에 쓰려면 `period`, `market`, `news`, `paper_reference` 를 고친다. Fig. 5 확인 분석의 설정은 `fig5_projection` 절에 있다.

## 검증 요약

| 항목 | 결과 |
|---|---|
| 블록 수 | 전체 29,136개, 테스트 5,376개로 기대값과 같다 |
| 1분 캔들 | 기간 내 874,080개가 모두 있고, 캔들이 모자란 블록은 없다 |
| 논문 Table 1 | `log_rv`, `y_1`~`y_4` 의 평균·표준편차·중앙값·왜도·초과첨도가 허용 오차 이내다 |
| 입력 변수·타깃 | 원본 1분 캔들에서 다른 방식으로 다시 계산한 값과 일치한다 |
| 뉴스 블록 배정 | 자기 블록이 끝난 뒤에 발행된 기사가 0건이다 |
| 논문 Table 4 | (b) 전체 기사의 블록당 기사 수 분포가 논문과 구간별로 최대 0.56%p 차이다 (참고용) |
| CryptoBERT 임베딩 | 일곱 항목 모두 통과: 행 수, NaN·Inf, 별도 스크립트 재인코딩 대조, 재실행 해시 등 |

- Table 4 는 참고용 비교다. 논문은 CryptoPanic 과 Bitget 을 합친 64,099건을 썼고, 이 파이프라인은 CryptoPanic 만 쓴다.
- 임베딩 검증 가운데 "같은 제목이면 같은 벡터" 항목은 제목이 같은 기사가 한 건도 없어 형식상 통과다.

## 알고 써야 하는 점

- **투표·라벨 열(`vote_*`)은 발행 뒤에 쌓인 누적값이다.** 발행 시점에는 알 수 없던 정보이므로 예측 변수로 쓰면 미래 정보가 샌다. `description` 이 있는지 여부도 투표 수에 달려 있어 같은 문제가 있다.
- **발행 시각은 출처가 밝힌 시각이다.** 기사가 CryptoPanic 에 실린 시각은 데이터에 없다.
- **논문이 밝히지 않아 가정한 값이 있다.** 현물 BTCUSDT, 인코더의 모델 ID, 제목만 입력으로 쓰는 것, 토큰 수 상한 64, 문장 벡터 추출 방식 등이다. 전체 목록은 데이터 보고서 9절에 있다. Fig. 5 확인의 가정은 분석 보고서 7절에 있다.

## 폴더 구조

```
config.yaml          설정 (기간, 데이터 출처, 인코더, 검증 기준, Fig. 5 분석)
run_pipeline.py      파이프라인 실행 진입점
requirements.txt     고정한 패키지 버전
src/                 단계별 모듈 (market_*, news_*, embed_*, validation, report 등)
scripts/             독립 스크립트 (src 를 쓰지 않는다)
                       check_embedding_sample.py  임베딩 대조
                       fig5_projection.py         Fig. 5 확인 분석
reports/             data_report.md, fig5_projection.md (자동 생성), figures/ (그림), file_tree.md (폴더 구조)
data/                raw, interim, processed (저장소에는 없음)
```

`data/` 안까지 포함한 자세한 구조는 [`reports/file_tree.md`](reports/file_tree.md) 에 있다.

## 데이터와 모델의 출처

- **시장 데이터**: Binance 공개 데이터 (`data.binance.vision`), 현물 BTCUSDT 1분 캔들
- **뉴스**: [`soheilrahsaz/cryptoNewsDataset`](https://github.com/soheilrahsaz/cryptoNewsDataset) (CryptoPanic 수집본, CC0), 커밋 `a3cac04` 로 고정
- **인코더**: [`ElKulako/cryptobert`](https://huggingface.co/ElKulako/cryptobert), [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert), [`FinLang/finance-embeddings-investopedia`](https://huggingface.co/FinLang/finance-embeddings-investopedia) — 모두 revision 을 고정했다
