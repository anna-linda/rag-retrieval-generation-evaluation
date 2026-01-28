"""Prompt utilities for building generator inputs from a claim and retrieved evidence."""

def build_generator_prompt(query, evidences):
    evidence_text = "\n".join(f"- {e}" for e in evidences)
    return f"""You are a retrieval-augmented generation assistant.

Task: Explain the claim using only the evidence.

Claim:
{query}

Evidence:
{evidence_text}

Instructions:
- Use only information from the evidence.
- Do not add background knowledge or interpretation.
- Do not restate the claim or describe what you are doing.
- Do not mention instructions, the task, or sentence counts.
- Do not add headings, bullet points, or meta comments.
- Write an explanation of at most 3 sentences.
- Avoid unnecessary repetition.
- If the evidence is insufficient, say so explicitly.
"""
