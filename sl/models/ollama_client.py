# sl/models/ollama_client.py
import json
import re
import ollama
from typing import Any, Iterator

DEFAULT_MODEL = "sl"
FALLBACK_MODELS = ["llama3:latest", "llama3", "qwen2.5:3b", "qwen2.5"]


class OllamaBackend:
    """Ollama adapter implementing the product Backend protocol."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self.name = f"ollama:{model}"

    def capabilities(self) -> set[str]:
        return {"stream", "json"}

    def generate(self, messages, *, params: dict[str, Any] | None = None, stream: bool = False):
        active_model = _get_active_model(self.model)
        prompt = "\n\n".join(
            f"{message['role'].upper()}: {message['content']}" for message in messages
        )
        options = dict(params or {})
        if not stream:
            response = ollama.generate(model=active_model, prompt=prompt, options=options)
            return response["response"].strip()

        def chunks() -> Iterator[str]:
            for part in ollama.generate(model=active_model, prompt=prompt, options=options, stream=True):
                text = part.get("response", "")
                if text:
                    yield text
        return chunks()

def _get_active_model(preferred_model: str = DEFAULT_MODEL) -> str:
    """Check installed models via ollama and return preferred or best fallback."""
    try:
        models_response = ollama.list()
        # handle dict or object response from ollama library
        if isinstance(models_response, dict):
            available = [m.get('name', '') for m in models_response.get('models', [])]
        else:
            available = [getattr(m, 'name', str(m)) for m in getattr(models_response, 'models', [])]
        
        for name in available:
            if preferred_model in name:
                return name
        for fallback in FALLBACK_MODELS:
            for name in available:
                if fallback in name:
                    return name
    except Exception:
        pass
    return preferred_model

def generate(prompt: str, model: str = DEFAULT_MODEL, max_tokens: int = 512) -> str:
    """Generate a completion from Ollama. Returns raw string."""
    active_model = _get_active_model(model)
    response = ollama.generate(
        model=active_model,
        prompt=prompt,
        options={"num_predict": max_tokens, "temperature": 0.8}
    )
    return response["response"].strip()

def generate_branches(
    problem: str,
    current_state: str,
    K: int = 2,
    model: str = DEFAULT_MODEL,
) -> list[str]:
    """
    Generate K structurally different reasoning continuations.
    Returns a list of K strings.
    """
    prompt = f"""You are an advanced reasoning engine.

Problem: {problem}

Reasoning context so far:
{current_state if current_state else "(start of reasoning)"}

Generate exactly {K} fundamentally DIFFERENT next reasoning steps.
Each step must explore a distinct architectural or logical hypothesis, approach, or perspective.
Do NOT conclude prematurely. Do NOT say "therefore" or "the answer is".
Each step should open new exploratory directions.

Respond with a JSON array of {K} strings. Example format:
["First distinct reasoning hypothesis...", "Second distinct reasoning hypothesis..."]

JSON array only. No explanation."""

    raw = generate(prompt, model=model, max_tokens=400)

    # Attempt JSON parsing
    try:
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            branches = json.loads(match.group())
            if isinstance(branches, list) and len(branches) >= 1:
                return [str(b).strip() for b in branches[:K]]
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: line splitting
    lines = [l.strip(' -"\'123456789.') for l in raw.split('\n') if l.strip() and len(l) > 15]
    if len(lines) >= K:
        return lines[:K]

    return [raw[:500]] if raw else ["Explore foundational architectural components and constraints."]

def generate_committed_answer(
    problem: str,
    best_reasoning: str,
    model: str = DEFAULT_MODEL,
) -> str:
    """Generate the final committed answer from the highest-scoring MCTS branch."""
    prompt = f"""Problem: {problem}

Validated Reasoning Trajectory:
{best_reasoning}

Based on this validated multi-branch reasoning trajectory, provide a complete, well-structured final answer.
Be direct, rigorous, and specific."""
    return generate(prompt, model=model, max_tokens=800)
