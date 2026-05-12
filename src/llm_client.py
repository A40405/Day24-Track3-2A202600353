"""Small optional LLM client helpers for OpenAI and GitHub Models."""

import json
import os
import urllib.error
import urllib.request

from config import GITHUB_MODELS_BASE_URL, GITHUB_MODELS_MODEL, GITHUB_TOKEN, OPENAI_API_KEY, USE_GITHUB_MODELS


def chat_completion(
    system: str,
    user: str,
    *,
    max_tokens: int = 300,
    temperature: float = 0.0,
    raise_on_error: bool = False,
) -> str | None:
    """Return a chat completion from GitHub Models/OpenAI, or None on failure."""
    errors: list[str] = []
    if USE_GITHUB_MODELS and GITHUB_TOKEN:
        result = _github_models_chat(system, user, max_tokens=max_tokens, temperature=temperature, errors=errors)
        if result:
            return result
    if OPENAI_API_KEY and os.getenv("USE_OPENAI_GENERATION", "").lower() in {"1", "true", "yes"}:
        result = _openai_chat(system, user, max_tokens=max_tokens, temperature=temperature, errors=errors)
        if result:
            return result
    if raise_on_error:
        detail = " | ".join(errors) if errors else "No LLM provider is enabled."
        raise RuntimeError(f"LLM request failed: {detail}")
    return None


def _github_models_chat(
    system: str,
    user: str,
    *,
    max_tokens: int,
    temperature: float,
    errors: list[str],
) -> str | None:
    sdk_result = _github_openai_compatible_chat(system, user, max_tokens=max_tokens, temperature=temperature, errors=errors)
    if sdk_result:
        return sdk_result

    endpoint = "https://models.github.ai/inference/chat/completions"
    payload = {
        "model": GITHUB_MODELS_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=data,
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2026-03-10",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        errors.append(f"GitHub REST endpoint: {type(exc).__name__}: {exc}")
        return None
    choices = body.get("choices") or []
    if not choices:
        return None
    message = choices[0].get("message", {})
    content = message.get("content", "")
    return content.strip() or None


def _github_openai_compatible_chat(
    system: str,
    user: str,
    *,
    max_tokens: int,
    temperature: float,
    errors: list[str],
) -> str | None:
    try:
        from openai import OpenAI

        client = OpenAI(base_url=GITHUB_MODELS_BASE_URL, api_key=GITHUB_TOKEN, timeout=90, max_retries=2)
        response = client.chat.completions.create(
            model=GITHUB_MODELS_MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        errors.append(f"GitHub OpenAI-compatible endpoint: {type(exc).__name__}: {exc}")
        return None


def _openai_chat(system: str, user: str, *, max_tokens: int, temperature: float, errors: list[str]) -> str | None:
    try:
        from openai import OpenAI

        client = OpenAI(timeout=90, max_retries=2)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        errors.append(f"OpenAI endpoint: {type(exc).__name__}: {exc}")
        return None
