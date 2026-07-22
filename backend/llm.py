"""Thin wrapper around NVIDIA NIM (OpenAI-compatible) for chat + embeddings.

Confirmed working via sanity_check.py:
  - chat model:      meta/llama-3.1-70b-instruct
  - embedding model:  nvidia/nv-embedqa-e5-v5  (1024-dim, needs input_type query/passage)
"""
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

CHAT_MODEL = "meta/llama-3.1-70b-instruct"
EMBED_MODEL = "nvidia/nv-embedqa-e5-v5"
EMBED_BATCH_SIZE = 10  # NIM embedding endpoints reject overly large batches

_api_key = os.environ.get("NVIDIA_API_KEY")
if not _api_key:
    raise RuntimeError("NVIDIA_API_KEY is not set (expected in backend/.env)")

client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=_api_key)


def chat(messages, temperature=0.2, max_tokens=1024):
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


def chat_json(messages, temperature=0.0, max_tokens=1024):
    """Ask the model for JSON and parse it, tolerating markdown code fences or stray prose."""
    system_nudge = {
        "role": "system",
        "content": "You must respond with ONLY valid JSON. No prose, no markdown code fences, no explanation.",
    }
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[system_nudge] + messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    raw = resp.choices[0].message.content.strip()
    return _parse_json_loose(raw)


def _parse_json_loose(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass
    brace_match = re.search(r"\{[\s\S]*\}|\[[\s\S]*\]", raw)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse JSON from model response: {raw[:300]}")


def embed(texts, input_type="passage"):
    """Embed a list of strings. input_type is 'passage' for documents, 'query' for questions."""
    if not texts:
        return []
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=batch,
            extra_body={"input_type": input_type, "truncate": "END"},
        )
        vectors.extend([d.embedding for d in resp.data])
    return vectors


def embed_one(text, input_type="query"):
    return embed([text], input_type=input_type)[0]
