# Enterprise Knowledge Assistant

## Architecture

1. Extract text from PDF documents using PyMuPDF.
2. Split documents into overlapping chunks.
3. Generate Gemini document embeddings.
4. Retrieve the top three chunks using cosine similarity.
5. Generate answers using Gemini Flash.
6. Evaluate using RAGAS.

## Setup

Install dependencies:

pip install google-genai ragas datasets python-dotenv pymupdf numpy pandas langchain-google-genai

Add GEMINI_API_KEY to the .env file.

Set GEMINI_MODEL=gemini-3-flash-preview. The Google GenAI client uses the v1beta API.

Run:

python Task2.py

## Evaluation Results

| Metric | Before | After |
|---|---:|---:|
| Faithfulness | 0.95 | 1.0 |
| Answer Relevancy | 0.74 | 0.882 |
| Context Precision | 0.25 | None |
| Context Recall | 1.0 | 1.0 |

## Limitations

- Results depend on Gemini API availability.
- Retrieval is based on semantic similarity.
- Answers are limited to the supplied PDF documents.
- RAGAS evaluation may be affected by API timeouts.
