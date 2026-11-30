# 디렉토리 계층 트리

- 조사일: 2026-11-30 (읽기 전용 조사, `data/` 아래는 수정하지 않음). 같은 날 Fig. 5 분석을 더한 뒤 다시 조사해 고쳤다.
- `data/` 는 총 1.1G, 파일 210개이며 git 에는 올라가 있지 않다. Fig. 5 분석은 `data/` 를 읽기만 해서 이 숫자는 그대로다.
- `.venv/`(가상환경)와 `__pycache__/` 도 git 에 올리지 않으며 아래 트리에서 뺐다.
- 용량은 `du` 기준이다 (1M = 1024² 바이트).

```
NewsCMA/
├── config.yaml                    설정 (기간, 출처, 인코더, 검증 기준, Fig. 5 분석) (28K)
├── run_pipeline.py                파이프라인 실행 진입점
├── requirements.txt               고정한 패키지 버전 (파이프라인 + 분석 스크립트)
├── README.md
├── .gitignore                     .venv/, __pycache__/, data/ 를 제외한다
├── src/                           단계별 모듈 25개 (market_*, news_*, embed_*, validation, report 등)
├── scripts/
│   ├── check_embedding_sample.py  임베딩 대조용 독립 스크립트 (7K)
│   └── fig5_projection.py         논문 Fig. 5 확인 분석 (78K). src 를 쓰지 않고 data/ 는 읽기만 한다
├── reports/
│   ├── data_report.md             파이프라인이 자동으로 만드는 데이터 보고서 (75K)
│   ├── fig5_projection.md         fig5_projection.py 가 만드는 분석 보고서 (21K)
│   ├── file_tree.md               이 문서
│   └── figures/                   fig5_projection.py 가 만드는 그림 3장 (3.9M)
│       ├── fig5_projection.png               주 그림: 색 = y_1 (1.6M)
│       ├── fig5_projection_log_rv.png        보조: 색 = 같은 블록의 log_rv (1.6M)
│       └── fig5_projection_block_vector.png  보조: 블록 벡터 (744K)
├── reference/                     git 미추적: 논문 PDF 와 중간 보고서 PDF, 2개 (11M)
│
└── data/                                                  1.1G · 210개
    ├── raw/                                               102M · 52개
    │   ├── binance/spot/BTCUSDT/1m/                        43M · 42개
    │   │   ├── BTCUSDT-1m-2023-10.zip ~ 2025-06.zip        월별 21개, 각 1.9~2.1M
    │   │   └── *.zip.CHECKSUM                              21개, 각 88B (sha256 + 파일명)
    │   └── cryptopanic/a3cac049…caff/                      60M · 10개 (커밋 해시 폴더)
    │       ├── LICENSE, README.md
    │       ├── csvOutput/
    │       │   ├── README.md
    │       │   ├── cryptopanic_news.rar                    19.1M
    │       │   ├── news_currencies_source_joinedResult.rar 19.4M
    │       │   ├── news__currency.rar                      710K
    │       │   ├── currency.rar                            37K
    │       │   └── source.rar                              15K
    │       └── mysqldump/
    │           ├── README.MD
    │           └── cryptopanic_sqlDump.rar                 19.9M
    │
    ├── interim/                                           751M · 153개
    │   ├── cryptopanic/a3cac049…caff/                     271M · 126개
    │   │   ├── csvOutput/        (rar마다 폴더 1개, 폴더마다 .extracted_from_sha256 65B)
    │   │   │   ├── cryptopanic_news/cryptopanic_news.csv          83.7M  16열
    │   │   │   ├── news_currencies_source_joinedResult/….csv      89.6M  18열
    │   │   │   ├── news__currency/news__currency.csv              6.3M   2열
    │   │   │   ├── currency/currency.csv                          94K    3열
    │   │   │   └── source/source.csv                              49K    3열
    │   │   ├── mysqldump/cryptopanic_sqlDump/
    │   │   │   ├── cryptopanic.sql                                89.9M  테이블 4개
    │   │   │   └── .extracted_from_sha256
    │   │   └── timezone_probe/                            114개 JSON (기사 1건당 1개, 각 0.3~1.1K)
    │   ├── hf_models/                                     480M · 16개 (revision 해시 폴더)
    │   │   ├── cryptobert/9e37c910…/   7개: config, model.safetensors(475.5M),
    │   │   │                               tokenizer, tokenizer_config, special_tokens_map, vocab.json, merges.txt
    │   │   ├── finbert/0bc2ac10…/      4개: config, tokenizer_config, special_tokens_map, vocab.txt
    │   │   └── finlang/37d7594d…/      5개: config, tokenizer, tokenizer_config, special_tokens_map, vocab.txt
    │   ├── embedding/cryptobert/
    │   │   ├── encode_record.json                         1.9K  인코딩 설정 지문, 출력 해시, 재실행 대조
    │   │   └── independent_check.json                     9.2K  표본 50건 독립 재인코딩 대조
    │   └── stage_summaries/                               9개 JSON
    │       ├── market.json                8.6K   파일 목록, 캔들 수, 결측, 블록 수
    │       ├── market_validation.json     16.5K  블록 수, Table 1, 정의 재계산
    │       ├── news_download.json         2.9K   저장소, 커밋, 파일 10개 목록
    │       ├── news_extract.json          1.9K   압축 6개 풀이 기록
    │       ├── news_inspect.json          16.7K  CSV·SQL 구조, 시각 표기, 코인 연결
    │       ├── news_timezone_probe.json   90.3K  방법, 요약, 결과 114건
    │       ├── news_process.json          3.4K   기사 수, 중복 제거, 누수 점검
    │       ├── news_validation.json       5.8K   일관성 점검, Table 4 비교
    │       └── embedding.json             8.4K   설정, 환경, 제목 점검, 인코더 3개
    │
    └── processed/                                         210M · 5개
        ├── market_30min.parquet           3.9M    29,136행 × 19열
        ├── news_articles_all.parquet      6.4M    66,723행 × 22열
        ├── news_articles_btc.parquet      2.0M    19,394행 × 22열
        ├── news_block_counts.parquet      505K    29,136행 × 5열
        └── emb_cryptobert.parquet         196.5M  66,723행 × 2열
```
