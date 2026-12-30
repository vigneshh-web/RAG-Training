import os
import json
import time
import hashlib
import fitz
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.run_config import RunConfig
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "documents"

MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
EMBED_MODEL = "gemini-embedding-001"

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(api_version="v1beta")
)

CACHE_FILE = BASE_DIR / "embedding_cache.json"
QUERY_CACHE_FILE = BASE_DIR / "query_cache.json"
ANSWER_CACHE_FILE = BASE_DIR / "answer_cache.json"
CHECKPOINT_FILE = BASE_DIR / "task2_checkpoint.json"
BASELINE_FILE = BASE_DIR / "baseline_metrics.json"


def load_json(path, default):
    if path.exists():
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def api_call(function):
    waits = [30, 60, 120]

    for attempt in range(4):
        try:
            return function()

        except Exception as error:
            message = str(error).lower()

            temporary = any(
                word in message
                for word in [
                    "503",
                    "unavailable",
                    "high demand",
                    "429",
                    "resource exhausted",
                    "500",
                    "502",
                    "504",
                    "timeout"
                ]
            )

            if not temporary or attempt == 3:
                raise

            print(
                f"Temporary API issue. Retrying in {waits[attempt]} seconds..."
            )

            time.sleep(waits[attempt])


def create_chunks():
    chunks = []

    for file in DOCS_DIR.glob("*.pdf"):
        pdf = fitz.open(file)

        for page_number, page in enumerate(pdf):
            text = page.get_text().strip()

            if not text:
                continue

            start = 0

            while start < len(text):
                end = min(start + 1200, len(text))

                chunks.append({
                    "file": file.name,
                    "page": page_number + 1,
                    "text": text[start:end]
                })

                if end == len(text):
                    break

                start = end - 150

        pdf.close()

    return chunks


def get_embeddings(documents):
    cache = load_json(CACHE_FILE, {})
    missing = []

    for item in documents:
        key = hashlib.md5(
            (item["file"] + str(item["page"]) + item["text"]).encode()
        ).hexdigest()

        item["key"] = key

        if key in cache:
            item["embedding"] = np.array(cache[key])
        else:
            missing.append(item)

    print(f"Cached document chunks: {len(documents) - len(missing)}")
    print(f"New document chunks: {len(missing)}")

    for start in range(0, len(missing), 10):
        batch = missing[start:start + 10]

        response = api_call(
            lambda: client.models.embed_content(
                model=EMBED_MODEL,
                contents=[item["text"] for item in batch],
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT"
                )
            )
        )

        for item, result in zip(batch, response.embeddings):
            cache[item["key"]] = result.values
            item["embedding"] = np.array(result.values)

        save_json(CACHE_FILE, cache)

    return documents


def retrieve(question, documents):
    cache = load_json(QUERY_CACHE_FILE, {})
    key = hashlib.md5(question.encode()).hexdigest()

    if key in cache:
        query_vector = np.array(cache[key])
    else:
        result = api_call(
            lambda: client.models.embed_content(
                model=EMBED_MODEL,
                contents=question,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY"
                )
            )
        )

        query_vector = np.array(result.embeddings[0].values)
        cache[key] = query_vector.tolist()
        save_json(QUERY_CACHE_FILE, cache)

    scores = []

    for item in documents:
        score = np.dot(query_vector, item["embedding"]) / (
            np.linalg.norm(query_vector) *
            np.linalg.norm(item["embedding"])
        )

        scores.append((score, item))

    scores.sort(key=lambda x: x[0], reverse=True)

    return [item for score, item in scores[:3]]


def generate_answer(question, contexts, cache):
    context = "\n\n".join(item["text"] for item in contexts)

    key = hashlib.md5(
        (question + context).encode()
    ).hexdigest()

    if key in cache:
        return cache[key]

    prompt = f"""
You are an enterprise knowledge assistant.

Answer using only the provided context.

Give a short and accurate answer.
Do not guess or invent information.
Do not combine unrelated information.

If the answer is unavailable, respond:
Information not found in the provided documents.

Context:
{context}

Question:
{question}
"""

    response = api_call(
        lambda: client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0
            )
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty answer.")

    answer = response.text.strip()

    cache[key] = answer
    save_json(ANSWER_CACHE_FILE, cache)

    return answer


def calculate_metrics(results):
    dataset = Dataset.from_list(results)

    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=MODEL,
            google_api_key=API_KEY,
            temperature=0,
            max_retries=3,
            api_version="v1beta"
        )
    )

    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model="models/" + EMBED_MODEL,
            google_api_key=API_KEY,
            api_version="v1beta"
        )
    )

    answer_relevancy.strictness = 1

    scores = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
        batch_size=1,
        run_config=RunConfig(
            max_workers=1,
            timeout=300,
            max_retries=3
        )
    )

    data = scores.to_pandas()

    metrics = {}

    for name in [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    ]:
        if name in data and data[name].notna().any():
            metrics[name] = round(
                float(data[name].mean()), 3
            )
        else:
            metrics[name] = None

    return data, metrics


def main():
    golden_file = BASE_DIR / "golden.jsonl"

    with open(golden_file, encoding="utf-8") as file:
        all_questions = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    answerable = [
        item for item in all_questions
        if item.get("question_type") != "unanswerable"
    ]

    unanswerable = [
        item for item in all_questions
        if item.get("question_type") == "unanswerable"
    ]

    if len(answerable) < 17 or len(unanswerable) < 3:
        raise ValueError(
            "Dataset must contain at least 17 answerable and 3 unanswerable questions."
        )

    questions = answerable[:17] + unanswerable[:3]

    print("Preparing document chunks...")

    documents = create_chunks()

    if not documents:
        raise ValueError("No PDF documents found.")

    documents = get_embeddings(documents)

    answer_cache = load_json(ANSWER_CACHE_FILE, {})
    checkpoint = load_json(CHECKPOINT_FILE, {})

    completed = checkpoint.get("results", {})

    results = []

    print("\nEvaluating 20 questions...")

    for number, item in enumerate(questions, 1):
        question = item["question"]
        question_id = str(number)

        if question_id in completed:
            print(f"Question {number}/20 - Using saved result")
            saved = completed[question_id]

            if "user_input" not in saved:
                saved = {
                    "user_input": saved.get("question", question),
                    "response": saved.get("answer", ""),
                    "retrieved_contexts": saved.get("contexts", []),
                    "reference": saved.get(
                        "ground_truth",
                        item["correct_answer"]
                    )
                }

                completed[question_id] = saved
                checkpoint["results"] = completed
                save_json(CHECKPOINT_FILE, checkpoint)

            results.append(saved)
            continue

        print(f"Question {number}/20")

        contexts = retrieve(question, documents)

        answer = generate_answer(
            question,
            contexts,
            answer_cache
        )

        result = {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": [
                context["text"] for context in contexts
            ],
            "reference": item["correct_answer"]
        }

        results.append(result)

        completed[question_id] = result

        checkpoint["results"] = completed
        save_json(CHECKPOINT_FILE, checkpoint)

    print("\nAll 20 answers are ready.")

    print("\nRunning RAGAS evaluation...")

    data, after = calculate_metrics(results)

    data.to_csv(
        BASE_DIR / "ragas_final_results.csv",
        index=False
    )

    save_json(
        BASE_DIR / "final_metrics.json",
        after
    )

    before = load_json(BASELINE_FILE, {})

    if not before:
        raise ValueError(
            "Baseline metrics file is missing. Existing baseline must be preserved."
        )

    comparison = pd.DataFrame([
        {"Stage": "Before", **before},
        {"Stage": "After", **after}
    ])

    comparison.to_csv(
        BASE_DIR / "before_after_metrics.csv",
        index=False
    )

    metric_columns = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    ]

    available = [
        column for column in metric_columns
        if column in data.columns
    ]

    data["failure_score"] = data[available].mean(axis=1)

    worst = data.sort_values(
        "failure_score",
        na_position="first"
    ).head(5)

    worst.to_csv(
        BASE_DIR / "worst_5_errors.csv",
        index=False
    )

    log = f"""# Experiment Log

## Baseline

Model: Previous baseline model

Faithfulness: {before.get("faithfulness")}
Answer Relevancy: {before.get("answer_relevancy")}
Context Precision: {before.get("context_precision")}
Context Recall: {before.get("context_recall")}

## Improved Experiment

Model: {MODEL}

Changes:
- Document chunking with overlapping text.
- Top 3 relevant chunks.
- Improved answer prompt.
- Document embedding cache.
- Question embedding cache.
- Answer checkpoint and resume support.

Faithfulness: {after.get("faithfulness")}
Answer Relevancy: {after.get("answer_relevancy")}
Context Precision: {after.get("context_precision")}
Context Recall: {after.get("context_recall")}

Target faithfulness: Above 0.85
"""

    (BASE_DIR / "experiment_log.md").write_text(
        log,
        encoding="utf-8"
    )

    readme = f"""# Enterprise Knowledge Assistant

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
| Faithfulness | {before.get("faithfulness")} | {after.get("faithfulness")} |
| Answer Relevancy | {before.get("answer_relevancy")} | {after.get("answer_relevancy")} |
| Context Precision | {before.get("context_precision")} | {after.get("context_precision")} |
| Context Recall | {before.get("context_recall")} | {after.get("context_recall")} |

## Limitations

- Results depend on Gemini API availability.
- Retrieval is based on semantic similarity.
- Answers are limited to the supplied PDF documents.
- RAGAS evaluation may be affected by API timeouts.
"""

    (BASE_DIR / "README.md").write_text(
        readme,
        encoding="utf-8"
    )

    print("\nFINAL RAGAS RESULTS")
    print("-" * 45)

    for name, value in after.items():
        print(f"{name}: {value}")

    print("-" * 45)

    print("\nBEFORE / AFTER RESULTS")
    print(comparison.to_string(index=False))

    print("\nAll deliverables saved successfully.")


if __name__ == "__main__":
    main()