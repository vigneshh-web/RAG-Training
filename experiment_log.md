# Experiment Log

## Baseline

Model: Previous baseline model

Faithfulness: 0.95
Answer Relevancy: 0.74
Context Precision: 0.25
Context Recall: 1.0

## Improved Experiment

Model: gemini-3-flash-preview

Changes:
- Document chunking with overlapping text.
- Top 3 relevant chunks.
- Improved answer prompt.
- Document embedding cache.
- Question embedding cache.
- Answer checkpoint and resume support.

Faithfulness: 1.0
Answer Relevancy: 0.882
Context Precision: None
Context Recall: 1.0

Target faithfulness: Above 0.85
