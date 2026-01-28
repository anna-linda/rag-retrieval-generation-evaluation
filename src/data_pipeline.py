"""Data pipeline for Climate-FEVER and Wikipedia vector stores.

Loads the Climate-FEVER dataset, extracts gold evidence, and builds sentence-level
and article-level chunked Chroma vector stores from Climate-FEVER and pre-downloaded
Wikipedia articles.
"""


import os
import json

import pandas as pd
from datasets import load_dataset
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


EMBEDDINGS_MODEL = "sentence-transformers/all-mpnet-base-v2"

DATA_DIR = "../data"
CLIMATE_SENTENCE_COLLECTION = "climate_sentences"
WIKI_ARTICLE_COLLECTION = "wiki_articles"
CLIMATE_CHROMA_DIR = os.path.join(DATA_DIR, "chroma_climate_fever")
WIKI_CHROMA_DIR = os.path.join(DATA_DIR, "chroma_wiki_articles")
WIKI_JSON_PATH = os.path.join(DATA_DIR, "wiki_articles.json")


def load_sentence_vector_store():
    """Load the Climate-FEVER sentence-level Chroma vector store."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)
    return Chroma(
        collection_name=CLIMATE_SENTENCE_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CLIMATE_CHROMA_DIR,
    )


def load_article_vector_store():
    """Load the Wikipedia article-level Chroma vector store."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)
    return Chroma(
        collection_name=WIKI_ARTICLE_COLLECTION,
        embedding_function=embeddings,
        persist_directory=WIKI_CHROMA_DIR,
    )


def build_climate_fever_sentence_store():
    """Build the Climate-FEVER sentence-level vector store and save CSVs."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)

    data = load_dataset("tdiggelm/climate_fever")
    queries = pd.DataFrame(
        {
            "query_id": [item["claim_id"] for item in data["test"]],
            "query": [item["claim"] for item in data["test"]],
            "gold_sentences": [[ev["evidence_id"] for ev in item["evidences"]] for item in data["test"]],
            "gold_articles": [list({ev["article"] for ev in item["evidences"]}) for item in data["test"]]
        }
    )

    sentences = pd.DataFrame(
        {
            "sentence": [ev["evidence"] for item in data["test"] for ev in item["evidences"]],
            "sentence_id": [ev["evidence_id"] for item in data["test"] for ev in item["evidences"]],
            "article_title": [ev["article"] for item in data["test"] for ev in item["evidences"]]
        }
    )

    sentences = sentences.drop_duplicates(subset=["sentence_id"])

    os.makedirs(DATA_DIR, exist_ok=True)
    queries.to_csv(os.path.join(DATA_DIR, "queries.csv"), index=False)
    sentences.to_csv(os.path.join(DATA_DIR, "sentences.csv"), index=False)
    print("Climate-FEVER dataset loaded and saved to CSV.")

    # Create sentence-level vector store
    sentence_vector_store = Chroma(
        collection_name=CLIMATE_SENTENCE_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CLIMATE_CHROMA_DIR,
    )

    sentence_docs = [
        Document(
            page_content=row.sentence,
            metadata={"article": row.article_title, "sentence_id": row.sentence_id},
        )
        for _, row in sentences.iterrows()
    ]

    # Add sentences to vector store in batches
    batch_size = 1000
    for i in range(0, len(sentence_docs), batch_size):
        batch = sentence_docs[i : i + batch_size]
        sentence_vector_store.add_documents(
            batch, ids=[doc.metadata["sentence_id"] for doc in batch]
        )

    print("Sentence vector store created and saved (Climate-FEVER).")
    return queries, sentences, sentence_vector_store


def build_wiki_article_store():
    """Build the Wikipedia article-level vector store from a pre-downloaded JSON file."""
    if not os.path.exists(WIKI_JSON_PATH):
        raise FileNotFoundError(
            f"Expected Wikipedia JSON at {WIKI_JSON_PATH}. "
            "Please download Wikipedia articles locally and save them as 'wiki_articles.json' in the data directory."
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)

    # Load pre-downloaded Wikipedia articles
    with open(WIKI_JSON_PATH, "r", encoding="utf-8") as f:
        wiki_data = json.load(f)

    wiki_articles = pd.DataFrame(
        {"article_title": list(wiki_data.keys()),
        "article_text": list(wiki_data.values())}
    )

    os.makedirs(DATA_DIR, exist_ok=True)
    wiki_articles.to_csv(os.path.join(DATA_DIR, "wiki_articles.csv"), index=False)
    print("Wikipedia articles loaded and saved to CSV.")

    # Chunk Wikipedia articles
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )

    article_docs = [
        Document(
            page_content=row.article_text,
            metadata={"article": row.article_title},
        )
        for _, row in wiki_articles.iterrows()
    ]

    article_chunks = splitter.split_documents(article_docs)

    # Create article-level vector store
    article_vector_store = Chroma(
        collection_name=WIKI_ARTICLE_COLLECTION,
        embedding_function=embeddings,
        persist_directory=WIKI_CHROMA_DIR,
    )

    batch_size = 1000
    for i in range(0, len(article_chunks), batch_size):
        batch = article_chunks[i : i + batch_size]
        article_vector_store.add_documents(batch)

    print("Wikipedia article vector store created and saved.")
    return wiki_articles, article_chunks, article_vector_store


def main():
    """Run the full data pipeline to build Climate-FEVER and Wikipedia vector stores."""
    print("Building Climate-FEVER sentence-level store...")
    queries, sentences, sentence_vector_store = build_climate_fever_sentence_store()

    print("\nBuilding Wikipedia article-level store...")
    wiki_articles, article_chunks, article_vector_store = build_wiki_article_store()

    # Sanity checks
    print("\n#### Sanity check article chunking ####")
    print("Number of article chunks:", len(article_chunks))
    for i, c in enumerate(article_chunks[:5]):
        print(f"--- Chunk {i} ---")
        print(c.page_content[:200], "...")
        print("Metadata:", c.metadata)
        print()

    print("\n#### Sanity check sentence vector store: ####")
    results = sentence_vector_store.similarity_search_with_score(
        queries.iloc[0].query, k=5
    )
    for res, score in results:
        print(f"* [SIM={score:3f}] {res.page_content} [{res.metadata}]")

    print("\n#### Sanity check article vector store: ####")
    results = article_vector_store.similarity_search_with_score(
        queries.iloc[0].query, k=5
    )
    for res, score in results:
        print(f"* [SIM={score:3f}] {res.page_content} [{res.metadata}]")


if __name__ == "__main__":
    main()
