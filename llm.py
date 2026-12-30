"""
LLM wrapper (LOCAL version): one function `generate()` that returns the answer +
token usage + latency + cost. Runs Qwen2.5-3B-Instruct on the Colab GPU.
"""
import gc
import re
import time

import config

_tok = None
_model = None


def approx_tokens(text: str) -> int:
    """Fast token estimate (~4 characters per token for English)."""
    return max(1, len(text) // 4)


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    """Estimated cost in USD at the reference API prices in config.py."""
    return (input_tokens * config.PRICE_INPUT_PER_M
            + output_tokens * config.PRICE_OUTPUT_PER_M) / 1_000_000


def _load():
    """Load tokenizer + model once (first call takes ~1-2 minutes)."""
    global _tok, _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError(
                "No GPU found. Runtime -> Change runtime type -> T4 GPU, then run again.")
        _tok = AutoTokenizer.from_pretrained(config.LLM_MODEL)
        try:
            _model = AutoModelForCausalLM.from_pretrained(
                config.LLM_MODEL, dtype=torch.float16, device_map="cuda")
        except TypeError:   # older transformers versions use torch_dtype
            _model = AutoModelForCausalLM.from_pretrained(
                config.LLM_MODEL, torch_dtype=torch.float16, device_map="cuda")
        _model.eval()
    return _tok, _model


SYSTEM_PROMPT = (
    "You answer questions about a research paper using ONLY the provided text.\n"
    "Rules:\n"
    "- Be short: give the answer phrase or one sentence, no explanation.\n"
    "- If it is a yes/no question, answer only 'Yes' or 'No'.\n"
    "- If the text does not contain the answer, reply exactly 'Unanswerable'."
)


def build_prompt(context: str, question: str) -> str:
    return f"PAPER TEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"


def _mock_answer(context: str, question: str) -> str:
    """Fake answer for offline testing only: picks the context sentence with most
    word overlap with the question. NEVER use for real results."""
    q = set(re.findall(r"\w+", question.lower()))
    best, best_s = "Unanswerable", 0
    for s in re.split(r"(?<=[.!?])\s+", context):
        score = len(q & set(re.findall(r"\w+", s.lower())))
        if score > best_s:
            best, best_s = s, score
    return " ".join(best.split()[:20])


def _run_once(context: str, question: str, cap_tokens: int):
    """One generation with the context cut to at most `cap_tokens` tokens."""
    import torch
    tok, model = _load()
    ids = tok(context, add_special_tokens=False)["input_ids"]
    hard_truncated = len(ids) > cap_tokens
    if hard_truncated:
        context = tok.decode(ids[:cap_tokens])
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(context, question)}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    in_tok = inputs["input_ids"].shape[1]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=config.MAX_OUTPUT_TOKENS,
                             do_sample=False)
    torch.cuda.synchronize()
    latency = time.perf_counter() - t0
    gen = out[0][in_tok:]
    answer = tok.decode(gen, skip_special_tokens=True).strip()
    out_tok = len(gen)
    del inputs, out
    return answer, in_tok, out_tok, latency, hard_truncated


def generate(context: str, question: str) -> dict:
    hard_truncated = False
    if config.LLM_PROVIDER == "mock":
        t0 = time.perf_counter()
        answer = _mock_answer(context, question)
        in_tok = approx_tokens(SYSTEM_PROMPT + build_prompt(context, question))
        out_tok = approx_tokens(answer)
        latency = 0.4 + in_tok / 20000      # simulated: grows with input size
    else:
        import torch
        top = max(1000, config.CONTEXT_WINDOW - 600)
        caps = sorted({top, min(top, 8000), min(top, 6000)}, reverse=True)
        result = None
        for cap in caps:                    # on GPU out-of-memory, retry with a shorter context
            try:
                result = _run_once(context, question, cap)
                break
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                print(f"  [GPU out of memory at {cap} tokens -> retrying shorter]")
        if result is None:
            raise RuntimeError("GPU out of memory even at the smallest context cap.")
        answer, in_tok, out_tok, latency, hard_truncated = result
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "answer": answer,
        "input_tokens": int(in_tok),
        "output_tokens": int(out_tok),
        "total_tokens": int(in_tok) + int(out_tok),
        "latency_s": round(latency, 3),
        "cost_usd": estimate_cost(in_tok, out_tok),
        "hard_truncated": hard_truncated,
    }
