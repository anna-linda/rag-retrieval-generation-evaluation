"""Run end-to-end RAG pipeline: retrieval, generation, and evaluation"""

import pandas as pd
import time
import torch
import sys


from langchain_community.llms import HuggingFacePipeline

from data_pipeline import load_sentence_vector_store, load_article_vector_store
from rag_pipeline import retrieve_evidence, generate_batch
from eval_utils import evaluate_retr, compute_bertscore

def main():
   
    dataset = sys.argv[1]   # "sentences" or "articles"
    k = int(sys.argv[2])    # 5, 10, 15, 20

    start = time.time()
    print("\nStarting...")
    
    # 1. Load queries
    queries = pd.read_csv("../data/queries.csv")
    print("\nQueries loaded.")

    # 2. Load LLM
    if torch.cuda.is_available():
        device = 0
        print("Using device: cuda")
    else:
        device = -1
        print("Using device: cpu")

    print("\nLoading LLM...")
    model_name = "Qwen/Qwen2.5-7B-Instruct"

    llm = HuggingFacePipeline.from_model_id(
        model_id=model_name,
        task="text-generation",
        device=device,
        pipeline_kwargs={
            "max_new_tokens": 100,
            "temperature": 0.01,
            "return_full_text": False
        }
    )
    print(f"\nLLM loaded. Model: {model_name}")

    # 3. Load vector store
    if dataset == "sentences":
        vector_store = load_sentence_vector_store()
    else:
        vector_store = load_article_vector_store()
    print(f"\nVector store for {dataset} loaded.")
    
    
    # 4. RAG retrieval
    print("\nStart retrieval...")
    rag_results = []
    for idx, row in queries.iterrows():
        if (idx%10) == 0:
            print(idx)

        query_text = row["query"]
        retrieved_docs = retrieve_evidence(query_text, vector_store, k=k)

        article_names = [doc.metadata["article"] for doc in retrieved_docs]
        article_contents = [doc.page_content for doc in retrieved_docs]

        rag_results.append({"query" : query_text,
                        "retrieved_docs" : article_contents,
                        "retrieved_article_names" : article_names,
                        "gold_articles_names" : row["gold_articles"]})
        
    rag_results = pd.DataFrame(rag_results)
    rag_results.to_csv(f"../data/retr_results_{dataset}_k{k}.csv", index=False)
    print(f"\nSaved retrieval results to ../data/retr_results_{dataset}_k{k}.csv")

    # 5. Retrieval evaluation
    df = pd.read_csv(f"../data/retr_results_{dataset}_k{k}.csv")
    mean_recall, mean_hit_rate = evaluate_retr(df)

    print("Retrieval Evaluation Results\n")
    print(f"{dataset} level | k = {k}")
    print(f"  Recall:   {mean_recall:.4f}")
    print(f"  Hit Rate: {mean_hit_rate:.4f}")
    print("-" * 40)

    # 6. Batched generation
    print("\nStart batched generation")
    batch_size = 16
    results = []
    batch_queries, batch_docs = [], []

    for _, row in df.iterrows():
        batch_queries.append(row["query"])
        batch_docs.append(row["retrieved_docs"])

        if len(batch_queries) == batch_size:
            outputs = generate_batch(llm, batch_queries, batch_docs)
            for q, docs, out in zip(batch_queries, batch_docs, outputs):
                results.append({
                    "query": q,
                    "retrieved_docs": docs,
                    "explanation": out
                })
            batch_queries, batch_docs = [], []
    
    # last batch
    if batch_queries:
        outputs = generate_batch(llm, batch_queries, batch_docs)
        for q, docs, out in zip(batch_queries, batch_docs, outputs):
            results.append({
                "query": q,
                "retrieved_docs": docs,
                "explanation": out
            })

    # save output
    gen_out_path = f"../data/gen_results_{dataset}_k{k}.csv"
    generator_df = pd.DataFrame(results)
    generator_df.to_csv(gen_out_path, index=False)
    print(f"Saved generator results to {gen_out_path}")

    # 7. Generation evaluation (BERTScore precision)
    print("\nStart evaluation")
    print("\nStart computing bertscore")
    bert_results = generator_df.apply(
        lambda row: compute_bertscore(row["explanation"], row["retrieved_docs"]),
        axis=1,
    )

    bert_df = pd.DataFrame(list(bert_results))
    generator_eval_df = pd.concat([generator_df, bert_df], axis=1)

    avg_bert_p = generator_eval_df["precision"].mean()

    print("\n#### BERTScore (average over queries) ####")
    print(f"Precision: {avg_bert_p:.4f}")

    print("\nBERTScore summary:")
    print(generator_eval_df[["precision"]].describe())

    eval_out_path = f"../data/eval_results_{dataset}_k{k}.csv"
    generator_eval_df.to_csv(eval_out_path, index=False)
    print(f"Saved evaluated results to {eval_out_path}")

    end = time.time()
    time_taken = end - start
    print(f"\nTotal time taken (in seconds): {time_taken}")


if __name__ == "__main__":
    main()