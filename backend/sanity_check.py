"""One-off script to confirm NVIDIA NIM connectivity before building the pipeline.
Tests: (1) chat completion with meta/llama-3.1-70b-instruct, (2) candidate embedding models.
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.environ.get("NVIDIA_API_KEY")
if not api_key:
    raise SystemExit("NVIDIA_API_KEY not set (checked backend/.env)")

client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)

print("=== Chat completion test: meta/llama-3.1-70b-instruct ===")
try:
    resp = client.chat.completions.create(
        model="meta/llama-3.1-70b-instruct",
        messages=[{"role": "user", "content": "Reply with exactly one word: OK"}],
        max_tokens=10,
        temperature=0,
    )
    print("SUCCESS:", resp.choices[0].message.content)
except Exception as e:
    print("FAILED:", repr(e))

print()
print("=== Embedding model tests ===")
candidates = [
    "nvidia/nv-embedqa-e5-v5",
    "nvidia/nv-embed-v1",
    "baai/bge-m3",
    "nvidia/nv-embedqa-mistral-7b-v2",
]
for model in candidates:
    try:
        resp = client.embeddings.create(
            model=model,
            input=["industrial pump maintenance record"],
            extra_body={"input_type": "query"},
        )
        dim = len(resp.data[0].embedding)
        print(f"SUCCESS: {model} -> dim {dim}")
    except Exception as e:
        msg = str(e)
        print(f"FAILED: {model} -> {msg[:200]}")
