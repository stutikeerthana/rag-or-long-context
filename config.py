"""
Central configuration for the RAG-vs-Long-Context router project.
Everything you may want to change is here (or in the .env file).
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
for d in (DATA_DIR, RESULTS_DIR, MODELS_DIR):
    d.mkdir(exist_ok=True)

# ---------------- LLM ----------------
#   local  : Qwen2.5-3B-Instruct running on the Colab GPU (no API key)
#   mock   : no model at all (fake answers) -> ONLY for testing that the code runs
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "local")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")   # unused for the local model
# Copy the exact model ID from your provider's console (names change often).
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
# Context window of the model, in tokens. LC route truncates documents that don't fit.
CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", "12000"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "100"))

# Prices used for the COST ESTIMATE (USD per 1M tokens). Even if you are on a
# free tier, we use list prices so that cost comparisons are meaningful.
PRICE_INPUT_PER_M = float(os.getenv("PRICE_INPUT_PER_M", "1.00"))
PRICE_OUTPUT_PER_M = float(os.getenv("PRICE_OUTPUT_PER_M", "5.00"))
USD_TO_INR = float(os.getenv("USD_TO_INR", "85"))

# Seconds to sleep between API calls (avoid free-tier rate limits, e.g. 15 RPM -> 4s)
SLEEP_BETWEEN_CALLS = float(os.getenv("SLEEP_BETWEEN_CALLS", "0"))

# ---------------- RAG ----------------
CHUNK_SIZE_WORDS = 250
CHUNK_OVERLAP_WORDS = 50
TOP_K = 5
# "minilm" = sentence-transformers all-MiniLM-L6-v2 (semantic); "tfidf" = lexical baseline
EMBEDDER = os.getenv("EMBEDDER", "minilm")

# ---------------- Labelling objective ----------------
# Decided BEFORE looking at results (quality-cost objective):
#  * LC is chosen only if it improves answer F1 by at least QUALITY_TOLERANCE,
#    OR if it is at least as good AND not more expensive.
#  * Otherwise RAG (cheaper) is preferred.
QUALITY_TOLERANCE = float(os.getenv("QUALITY_TOLERANCE", "0.10"))

RANDOM_SEED = 42
