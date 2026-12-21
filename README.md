# ACWM

Adaptive Context-Window Manager for Long-Document AI Conversations



\## Benchmark Results



\### 5-Method Built-in Fixture Evaluation (Measured)



Reference baseline: `full\_context` (2,337.0 avg tokens).



| Method | Avg Context Tokens | Reduction vs `full\_context` | Evidence Coverage | Recall@5 | Avg Latency (ms) |

| --- | ---: | ---: | ---: | ---: | ---: |

| `acwm` | 493.0 | 78.9% | 1.000 | 1.000 | 12.03 |

| `fixed\_compression` | 510.9 | 78.1% | 0.929 | 1.000 | 11.28 |

| `fixed\_topk` | 1,680.1 | 28.1% | 1.000 | 1.000 | 9.68 |

| `reranked` | 1,739.4 | 25.6% | 1.000 | 1.000 | 10.05 |

| `full\_context` | 2,337.0 | 0.0% | 1.000 | 0.857 | 0.11 |



\*\*Pairwise `acwm` token reduction:\*\* `78.9%` vs `full\_context` · `71.7%` vs `reranked` · `70.7%` vs `fixed\_topk` · `3.5%` vs `fixed\_compression`.



\*\*Provenance \& setup:\*\*

\- \*\*Run ID:\*\* `acwm\_20261221T135151Z\_f05aeb` (`2026-12-21T13:51:51Z`)

\- \*\*Dataset:\*\* Built-in fixture (`corpus\_chunk\_count`: 7, `num\_queries`: 7, `seed`: 42)

\- \*\*Chunking:\*\* `chunk\_size=512`, `chunk\_overlap=64`

\- \*\*Embeddings:\*\* `all-MiniLM-L6-v2` (`embedding\_fallback`: `false`)

\- \*\*Generation mode:\*\* `llm\_provider=mock` (`is\_mock`: `true`) — local retrieval/compression latency only; LLM-judge metrics (`answer\_relevance`, `faithfulness`) are recorded in `unavailable\_metrics`.



\### Live End-to-End Spot Check (`google` / `gemini-3.5-flash-lite`)



Single comparative query on the Kestrel-4 sample specification (same indexed corpus, generation enabled):

> \*"Compare the Kestrel-4 electrical and thermal specifications against its maintenance interval and enclosure rating."\*



| Method | Context Tokens | Adaptive Budget B(q) | Compression | Total Latency (ms) |

| --- | ---: | ---: | --- | ---: |

| `fixed\_topk` | 2,038 | 1,097 (diagnostic only) | Not used | 1,586.1 |

| `acwm` | 1,096 | 1,097 (enforced) | Applied (1,201 → 1,096, ratio 0.913) | 3,243.1 |



Measured reduction on this query: \*\*46.2% (942 tokens saved)\*\*, with Stage 8 API generation accounting for nearly all of the total `acwm` latency. Note that this is a single-query live check rather than a multi-query statistical benchmark.

