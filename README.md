# Retrieval-Augmented Generation for Climate-FEVER

RAG project that retrieves climate-related evidence and generates explanations for claims using a large language model and dense vector stores.

## Authors

This project was originally developed as a course project.  
This repository contains my personal, cleaned-up version of the code.

## Overview

This project investigates whether we can generate explanations based on climate-related claims by combining:
- Dense retrieval over climate-related Wikipedia evidence (Climate-FEVER)
- Sentence- and article-level vector stores
- A large language model (LLM) that generates natural language explanations conditioned on retrieved evidence

The work focuses on:
- Building reproducible data pipelines for Climate-FEVER queries and evidence
- Constructing and loading sentence- and article-level vector stores
- Running an end-to-end RAG pipeline (retrieve → generate → evaluate)
- Evaluating retrieval (Recall@k, Hit Rate@k) and generation quality (BERTScore)

> Note: The goal is **not** to build a production system, but to explore how RAG behaves on a real-world climate claims dataset and how well the retrieval step supports LLM explanations.

## Repository structure

.
├── src/  
│   ├── main.py                # End-to-end RAG pipeline: retrieval, generation, 
│   ├── data_pipeline.py       # Load/build sentence- and article-level vector stores  
│   ├── rag_pipeline.py        # Retrieval function and batched LLM generation
│   ├── prompts.py             # Prompt builder for LLM  
│   └── eval_utils.py          # Retrieval metrics and BERTScore computation
├── requirements.txt  
└── README.md  

## Data sources

This repository does not include any data files.

The experiments use:

Climate-FEVER dataset (claims and evidence about climate change): https://arxiv.org/abs/2012.00614

Climate-FEVER on Hugging Face Datasets: https://huggingface.co/datasets/tdiggelm/climate_fever

Wikipedia articles are fetched locally via the official API.