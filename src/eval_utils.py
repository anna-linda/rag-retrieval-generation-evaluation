"""Evaluation utilities for retrieval and generation in the RAG pipeline."""

import ast
import pandas as pd
import evaluate

def recall_at_k(retrieved, gold):
    """Compute recall@k for a single query given retrieved and gold items."""
    if not gold:
        return 0.0

    retrieved_k = set(retrieved)
    gold_set = set(gold)

    return len(retrieved_k & gold_set) / len(gold_set)

def hit_rate_at_k(retrieved, gold):
    """Compute hit rate@k for a single query given retrieved and gold items."""
    if not gold:
        return 0

    retrieved_set = set(retrieved)
    gold_set = set(gold)

    return int(len(retrieved_set & gold_set) > 0)

def evaluate_retr(df):
    """Evaluate mean recall@k and hit rate over all rows in a retrieval results DataFrame."""
    
    df["retrieved_article_names"] = df["retrieved_article_names"].apply(ast.literal_eval)
    df["gold_articles_names"] = df["gold_articles_names"].apply(ast.literal_eval)

    recalls = []
    hit_rates = []

    for _, row in df.iterrows():
        r = recall_at_k(row["retrieved_article_names"], row["gold_articles_names"])
        recalls.append(r)
        h = hit_rate_at_k(row["retrieved_article_names"], row["gold_articles_names"])
        hit_rates.append(h)
    
    mean_recall = sum(recalls) / len(recalls)
    mean_hit_rate = sum(hit_rates) / len(hit_rates)

    return mean_recall, mean_hit_rate

# load BERTscore
_bertscore = evaluate.load("bertscore")

def compute_bertscore(explanation, retrieved_docs, model_type="microsoft/deberta-xlarge-mnli"):
    """Compute BERTScore precision between an explanation and retrieved documents."""

    if not retrieved_docs or explanation.strip() == "":
        return {"precision": 0.0}
    
    reference = " ".join(retrieved_docs)

    results = _bertscore.compute(
        predictions=[explanation],
        references=[reference],
        model_type=model_type,
        lang="en")

    return {
        "precision": results["precision"][0],
    }
