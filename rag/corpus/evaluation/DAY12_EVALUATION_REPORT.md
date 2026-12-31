
# TraceLens — Day 12 RAG Evaluation Report

## 1. Evaluation objective

Evaluate the retrieval quality of the TraceLens HDFS troubleshooting
knowledge base using manually labelled questions and relevant chunks.

The evaluation covers:
- Retrieval Hit Rate.
- Recall@K.
- Precision@K.
- Chunk-size and overlap comparisons.
- Top-K comparisons.
- Manual report citation and groundedness checks.

## 2. Evaluation dataset

| Property | Value |
|---|---:|
| Evaluation questions | 20 |
| Original questions retained | 9 |
| Additional questions | 11 |
| Source documents | 4 |
| Original corpus chunks | 21 |
| Embedding dimensions | 384 |

Relevance labels were manually assigned through inspection of
the original 21 chunk contents.

Both expected source IDs and expected chunk IDs were validated.

Dataset validation result: PASSED.

## 3. Technology and baseline configuration

| Component | Configuration |
|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Distance metric | Cosine |
| Storage | Local PersistentClient |
| Hardware | NVIDIA RTX 4050 Laptop GPU |
| Chunk size | 800 characters |
| Overlap | 120 characters |
| Maximum tokens | 240 |
| Initial Top-K | 5 |

The original production collection was preserved during experiments.

## 4. Baseline retrieval metrics

The initial baseline evaluation produced:

| Metric | Result |
|---|---:|
| Hit Rate@5 | 100% |
| Recall@5 | 86.25% |
| Precision@5 | 41.00% |

Results file: baseline_top5.json

## 5. Top-K comparison

A subsequent evaluation compared three retrieval depths.

| Metric | Top-3 | Top-5 | Top-7 |
|---|---:|---:|---:|
| Hit Rate | 100% | 100% | 100% |
| Recall | 65.00% | 90.42% | 98.75% |
| Precision | 48.33% | 43.00% | 33.57% |

All metrics are macro-averaged over 20 questions.

### Interpretation

Top-3 has higher precision but retrieves fewer relevant
chunks overall.

Top-7 achieves higher recall but introduces more irrelevant
results into the retrieval context.

Top-5 offers a practical balance between retrieval completeness
and context size.

Selected Top-K: 5.

## 6. Historical Top-5 measurement discrepancy

The initial baseline and subsequent Top-K comparison produced
different Top-5 results.

| Metric | Initial baseline | Subsequent evaluation |
|---|---:|---:|
| Hit Rate | 100% | 100% |
| Recall | 86.25% | 90.42% |
| Precision | 41.00% | 43.00% |

The question text and relevance labels were verified as unchanged.

Only Q01 and Q11 had different retrieved chunk rankings.

The newer rankings were repeated five times per question and
were stable within the tested process.

The precise reason for the difference between historical
retrieval snapshots was not established.

Both results are retained. The later repeatedly verified
Top-5 measurement is used as the current experimental reference.

This discrepancy is documented rather than hidden.

## 7. Chunking configuration comparison

Three chunking configurations were tested.

| Configuration | Chunk size | Overlap | Chunks |
|---|---:|---:|---:|
| Small | 600 | 80 | 22 |
| Baseline | 800 | 120 | 21 |
| Large | 1000 | 150 | 21 |

Maximum token limit: 240.

### Source-document-level retrieval results

These metrics use unique retrieved source documents,
rather than exact chunk matches.

| Configuration | K | Hit Rate | Recall | Precision |
|---|---:|---:|---:|---:|
| Small 600/80 | 3 | 100% | 100% | 77.50% |
| Small 600/80 | 5 | 100% | 100% | 55.00% |
| Small 600/80 | 7 | 100% | 100% | 44.58% |
| Baseline 800/120 | 3 | 100% | 100% | 77.50% |
| Baseline 800/120 | 5 | 100% | 100% | 54.17% |
| Baseline 800/120 | 7 | 100% | 100% | 44.17% |
| Large 1000/150 | 3 | 100% | 100% | 77.50% |
| Large 1000/150 | 5 | 100% | 100% | 54.17% |
| Large 1000/150 | 7 | 100% | 100% | 44.17% |

Source-document precision uses unique retrieved source documents
as its denominator. These metrics must not be directly compared
with chunk-level precision from the Top-K evaluation.

### Interpretation

The smaller configuration achieved marginally higher
source-document precision at Top-5 and Top-7.

However, the difference was small.

The original 800/120 configuration produced the same number
of chunks as the 1000/150 configuration and retained the
existing production corpus.

No evidence justified replacing the original chunking setup.

## 8. Selected retrieval configuration

| Parameter | Selected value |
|---|---:|
| Chunk size | 800 characters |
| Chunk overlap | 120 characters |
| Maximum tokens | 240 |
| Top-K | 5 |
| Embedding model | all-MiniLM-L6-v2 |
| Distance metric | Cosine |
| Vector database | ChromaDB PersistentClient |

This is a pragmatic selection for the current small corpus,
not a claim of globally optimal retrieval performance.

## 9. Citation and groundedness audit

Two reports were manually inspected.

### Report A — Supported troubleshooting investigation

- Incident contained a DataNode writeBlock IOException.
- Generated using the real Gemini provider.
- Retrieved troubleshooting passages were included.
- Four source references were validated and enriched.
- Three diagnostic checks were recommended.
- Evidence was classified as insufficient.
- No confirmed root cause was invented.

### Report B — Unanswerable investigation

- Incident contained informational block reception and allocation events.
- Generated using a mocked LLM.
- Retrieved troubleshooting passages were supplied.
- One source reference was validated.
- Evidence was classified as insufficient.
- Possible causes remained empty.
- Report persisted successfully in SQLite.

### Citation audit findings

Both reports passed the manual reference and uncertainty checks.

The supported report included one recommended check without
a direct retrieved-document citation. This was retained as a
limitation rather than presented as a sourced claim.

No unsupported root cause was asserted.

The two-report review is qualitative and does not establish
a general statistical citation-accuracy rate.

## 10. Limitations

1. The troubleshooting corpus contains only four documents
   and 21 chunks.

2. The evaluation dataset contains 20 manually labelled questions.
   Results may not generalise to broader Hadoop troubleshooting
   queries.

3. Semantic relevance and manual chunk labels can involve
   subjective judgments.

4. The source-document-level metrics measure document coverage,
   not passage-level relevance.

5. The initial and subsequent Top-5 evaluation snapshots differed
   for Q01 and Q11. The precise reason remains unresolved.

6. The real Gemini report and mocked abstention report provide
   only two manually inspected examples.

7. High retrieval similarity does not establish that a retrieved
   explanation is the actual cause of an incident.

## 11. Final outcome

The existing RAG pipeline demonstrated repeatable retrieval
within the tested configuration, measurable retrieval quality,
and traceable source references in structured incident reports.

The baseline 800/120 chunk configuration and Top-5 retrieval
were retained.

Future improvements may include:
- Expanding the troubleshooting corpus.
- Improving retrieval ranking for difficult questions.
- Adding reranking.
- Expanding the evaluation dataset.
- Automating citation faithfulness checks.
- Measuring retrieval latency at larger corpus sizes.

Day 12 evaluation completed with documented results
and known limitations.
