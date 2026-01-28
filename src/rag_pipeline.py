"""RAG pipeline with retrieval and generation utilities."""

from prompts import build_generator_prompt

def retrieve_evidence(query, vector_store, k=10):
    """Retrieve the top-k most relevant documents for a query from a vector store."""
    return vector_store.similarity_search(query, k=k)


def generate(llm, query, evidence_docs):
    """Generate an explanation for a query given retrieved evidence documents."""
    evidences = [doc.page_content for doc in evidence_docs]
    prompt = build_generator_prompt(query, evidences)
    output = llm.invoke(prompt).strip()

    return output


def generate_batch(llm, queries, evidence_docs):
    """Generate explanations in batch for multiple queries and their evidence documents."""
    prompts = [
        build_generator_prompt(q, docs)
        for q, docs in zip(queries, evidence_docs)
    ]
    outputs = llm.batch(prompts)

    return [o.strip() for o in outputs]