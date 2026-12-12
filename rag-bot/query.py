import os
import argparse
from dotenv import load_dotenv

load_dotenv()

# Suppress ChromaDB telemetry noise
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

# Model preference order - try newest models first (separate quota buckets)
GEMINI_MODEL_PREFERENCE = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash-lite-001",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-pro",
]

_genai_configured = False
_working_model = None
_available_models = []  # populated on first call


def configure_genai():
    """Configure the official Google Generative AI SDK."""
    global _genai_configured
    import google.generativeai as genai
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in your .env file!")
    genai.configure(api_key=api_key)
    _genai_configured = True


def get_working_model() -> str:
    """Find the first Gemini model available for this API key."""
    global _working_model, _available_models
    import google.generativeai as genai
    if _working_model:
        return _working_model

    try:
        _available_models = [m.name.replace("models/", "") for m in genai.list_models()
                     if "generateContent" in m.supported_generation_methods
                     and "-tts" not in m.name.lower()
                     and "gemma" not in m.name.lower()
                     and "lyria" not in m.name.lower()]
        print(f"[RAG Bot] Available Gemini models: {_available_models}")

        for preferred in GEMINI_MODEL_PREFERENCE:
            if preferred in _available_models:
                _working_model = preferred
                print(f"[RAG Bot] Selected model: {_working_model}")
                return _working_model

        # Use the first available one
        if _available_models:
            _working_model = _available_models[0]
            return _working_model
    except Exception as e:
        print("[RAG Bot] Model discovery unavailable.")

    # Hard fallback
    _working_model = "gemini-2.0-flash"
    _available_models = ["gemini-2.0-flash"]
    return _working_model


def call_gemini(prompt_text: str) -> str:
    """Call Gemini using the official SDK. Tries two models on errors before Ollama fallback."""
    global _working_model, _available_models
    import google.generativeai as genai
    if not _genai_configured:
        configure_genai()

    # Ensure available models are loaded
    if not _available_models:
        get_working_model()

    # Sort available models: preferred first (in preference order), then others
    preferred_available = [m for m in GEMINI_MODEL_PREFERENCE if m in _available_models]
    others_available = [m for m in _available_models if m not in GEMINI_MODEL_PREFERENCE]
    ordered = preferred_available + others_available

    # Put the last working model at the very beginning of the list to speed up subsequent requests
    if _working_model and _working_model in ordered:
        ordered = [_working_model] + [m for m in ordered if m != _working_model]

    for model_name in ordered[:2]:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(
                prompt_text,
                generation_config={"temperature": 0.0, "response_mime_type": "application/json"}
            )
            _working_model = model_name  # Cache the model that worked
            return response.text
        except Exception as e:
            err_str = str(e)
            # If it's a hard API key validation issue, raise it immediately
            if "key" in err_str.lower() and ("valid" in err_str.lower() or "invalid" in err_str.lower() or "not found" in err_str.lower()):
                raise ValueError("Check Gemini configuration.")
                
            print("[RAG Bot] Trying the next model.")
            _working_model = None
            continue  # Try next model

    # Gemini attempts exhausted — try Ollama
    print("[RAG Bot] Gemini unavailable, trying local Ollama fallback...")
    return call_ollama(prompt_text)


def call_ollama(prompt_text: str) -> str:
    """Call a local Ollama instance as fallback when Gemini quota is exceeded."""
    import requests as req
    ollama_models = ["gemma3:1b", "gemma2:2b", "llama3.2:1b", "llama3:8b", "mistral"]
    for model in ollama_models:
        try:
            response = req.post(
                "http://localhost:11434/api/generate",
                json={"model": model, "prompt": prompt_text, "stream": False},
                timeout=60
            )
            if response.status_code == 200:
                result = response.json().get("response", "").strip()
                if result:
                    print(f"[RAG Bot] Answered via local Ollama model: {model}")
                    return result
        except Exception:
            continue
    raise Exception(
        "❌ Gemini API quota exceeded AND no local Ollama model found.\n\n"
        "To fix: (1) Create a NEW Google AI Studio project at https://aistudio.google.com "
        "and paste its API key in your .env file, OR (2) Install Ollama from https://ollama.ai "
        "and run: ollama pull gemma3:1b"
    )


def ask_question(query: str, db=None):
    from grounding import STARTERS, sample_files, prompt_for, parse_answer, REFUSAL

    if db is None:
        from index import CHROMA_DB_DIR, get_embeddings, Chroma
        if not os.path.isdir(CHROMA_DB_DIR):
            return "Build the vector index first.", []
        db = Chroma(persist_directory=CHROMA_DB_DIR, embedding_function=get_embeddings())
    sampled = False
    if query in STARTERS.values():
        passages, sampled = sample_files(db)
    else:
        passages = [(doc.page_content, doc.metadata) for doc in db.similarity_search(query, k=8)]
    if not passages:
        return REFUSAL, []
    try:
        answer, sources = parse_answer(call_gemini(prompt_for(query, passages)), passages)
    except (KeyError, TypeError, AttributeError, ValueError):
        return "Could not verify the response. Check model settings and retry.", []
    except Exception:
        return "Generation unavailable. Please retry later.", []
    if sampled and sources:
        answer = "Based on selected excerpts only.\n\n" + answer
    return answer, sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the local document index")
    parser.add_argument("--query", required=True)
    answer, sources = ask_question(parser.parse_args().query)
    print(answer)
    for source in sources:
        print(source["source"], source.get("page", ""), source["content"])
