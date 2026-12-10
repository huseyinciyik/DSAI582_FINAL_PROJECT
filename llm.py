"""One place to create the chat model, so the agent and all baselines use identical settings."""
from __future__ import annotations

from langchain_ollama import ChatOllama

from config import LLM_MODEL, LLM_NUM_CTX, OLLAMA_HOST


def get_llm(json_mode: bool = False, temperature: float = 0.0, model: str | None = None) -> ChatOllama:
    return ChatOllama(
        model=model or LLM_MODEL,
        base_url=OLLAMA_HOST,
        temperature=temperature,
        num_ctx=LLM_NUM_CTX,   # Ollama's default window is small and silently truncates long prompts
        format="json" if json_mode else None,
    )
