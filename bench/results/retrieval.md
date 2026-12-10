| set                     | retriever                         |   n |   recall@1 |   recall@5 |   recall@20 |   mrr@20 |   ms_per_query |
|:------------------------|:----------------------------------|----:|-----------:|-----------:|------------:|---------:|---------------:|
| golden                  | Dense (current)                   |  38 |     0.7895 |     0.8947 |      0.9737 |   0.849  |           28.6 |
| golden                  | Dense + rerank (current pipeline) |  38 |     0.9211 |     0.9474 |      0.9737 |   0.9303 |          297   |
| golden                  | BM25 keyword                      |  38 |     0.9474 |     0.9737 |      1      |   0.9649 |            0.3 |
| golden                  | Hybrid (dense + BM25, RRF)        |  38 |     0.9211 |     0.9737 |      1      |   0.9439 |           21.9 |
| golden                  | Hybrid + rerank                   |  38 |     0.9211 |     0.9737 |      1      |   0.9432 |          291.8 |
| templated               | Dense (current)                   | 300 |     0.54   |     0.6167 |      0.64   |   0.569  |           22   |
| templated               | Dense + rerank (current pipeline) | 300 |     0.6067 |     0.64   |      0.6467 |   0.6214 |          292   |
| templated               | BM25 keyword                      | 300 |     0.91   |     0.97   |      0.99   |   0.9327 |            0.2 |
| templated               | Hybrid (dense + BM25, RRF)        | 300 |     0.6167 |     0.93   |      0.9867 |   0.764  |           22.2 |
| templated               | Hybrid + rerank                   | 300 |     0.87   |     0.9533 |      0.9867 |   0.9031 |          289.6 |
| findability             | Dense (current)                   | 150 |     0.2467 |     0.3133 |      0.42   |   0.2816 |           40.7 |
| findability             | Dense + rerank (current pipeline) | 150 |     0.36   |     0.4333 |      0.4467 |   0.3958 |          357.1 |
| findability             | BM25 keyword                      | 150 |     0.7733 |     0.9933 |      1      |   0.8824 |            0.8 |
| findability             | Hybrid (dense + BM25, RRF)        | 150 |     0.3867 |     0.98   |      1      |   0.6212 |           36.1 |
| findability             | Hybrid + rerank                   | 150 |     0.7467 |     0.9933 |      0.9933 |   0.8627 |          356.6 |
| handwritten_named       | Dense (current)                   |  24 |     0.5417 |     0.6667 |      0.7083 |   0.5833 |          251.6 |
| handwritten_named       | Dense + rerank (current pipeline) |  24 |     0.625  |     0.7083 |      0.7083 |   0.6562 |          630.8 |
| handwritten_named       | BM25 keyword                      |  24 |     0.7917 |     0.9583 |      1      |   0.8532 |            0.2 |
| handwritten_named       | Hybrid (dense + BM25, RRF)        |  24 |     0.5833 |     0.875  |      1      |   0.7364 |           69.5 |
| handwritten_named       | Hybrid + rerank                   |  24 |     0.8333 |     0.875  |      1      |   0.8699 |          751.9 |
| handwritten_paraphrase  | Dense (current)                   |  24 |     0.0833 |     0.1667 |      0.375  |   0.1233 |           76.9 |
| handwritten_paraphrase  | Dense + rerank (current pipeline) |  24 |     0.1667 |     0.2917 |      0.375  |   0.2157 |          383.6 |
| handwritten_paraphrase  | BM25 keyword                      |  24 |     0.3333 |     0.4583 |      0.625  |   0.3948 |           12.1 |
| handwritten_paraphrase  | Hybrid (dense + BM25, RRF)        |  24 |     0.0417 |     0.4583 |      0.5833 |   0.2316 |           36.2 |
| handwritten_paraphrase  | Hybrid + rerank                   |  24 |     0.4167 |     0.5833 |      0.6667 |   0.4778 |          265.9 |
| handwritten_tier_many   | Dense (current)                   |  18 |     0.3333 |     0.5    |      0.6667 |   0.4017 |           25.7 |
| handwritten_tier_many   | Dense + rerank (current pipeline) |  18 |     0.5    |     0.5556 |      0.6667 |   0.5377 |          329.9 |
| handwritten_tier_many   | BM25 keyword                      |  18 |     0.6111 |     0.6667 |      0.7778 |   0.6486 |            6.1 |
| handwritten_tier_many   | Hybrid (dense + BM25, RRF)        |  18 |     0.3889 |     0.6667 |      0.7222 |   0.5185 |           44.1 |
| handwritten_tier_many   | Hybrid + rerank                   |  18 |     0.5    |     0.7222 |      0.7778 |   0.5912 |          343.5 |
| handwritten_tier_medium | Dense (current)                   |  12 |     0.4167 |     0.4167 |      0.5833 |   0.4315 |           37.2 |
| handwritten_tier_medium | Dense + rerank (current pipeline) |  12 |     0.4167 |     0.5833 |      0.5833 |   0.4722 |          282.7 |
| handwritten_tier_medium | BM25 keyword                      |  12 |     0.5    |     0.5833 |      0.75   |   0.5389 |            1.5 |
| handwritten_tier_medium | Hybrid (dense + BM25, RRF)        |  12 |     0.4167 |     0.5    |      0.6667 |   0.4771 |           15.5 |
| handwritten_tier_medium | Hybrid + rerank                   |  12 |     0.6667 |     0.6667 |      0.75   |   0.6771 |          255   |
| handwritten_tier_few    | Dense (current)                   |  18 |     0.2222 |     0.3333 |      0.3889 |   0.2528 |           30.3 |
| handwritten_tier_few    | Dense + rerank (current pipeline) |  18 |     0.2778 |     0.3889 |      0.3889 |   0.3102 |          319.3 |
| handwritten_tier_few    | BM25 keyword                      |  18 |     0.5556 |     0.8333 |      0.8889 |   0.6561 |            1.3 |
| handwritten_tier_few    | Hybrid (dense + BM25, RRF)        |  18 |     0.1667 |     0.7778 |      0.9444 |   0.454  |           26.4 |
| handwritten_tier_few    | Hybrid + rerank                   |  18 |     0.7222 |     0.7778 |      0.9444 |   0.7543 |          368.4 |