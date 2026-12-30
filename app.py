"""Gradio demo: upload a paper, ask a question, see which route the router picks."""
import importlib, sys, html
sys.path.insert(0, '.')
import gradio as gr
import config; importlib.reload(config)
from document import load_pdf
from retriever import Retriever
from features import extract_features
from router import get_router
from pipelines import run_rag, run_lc

_cache = {}


def answer(pdf_path, question, mode):
    if not pdf_path:
        return "<p style='color:#b91c1c'>Please upload a PDF first.</p>", "", "", ""
    if not question or not question.strip():
        return "<p style='color:#b91c1c'>Please type a question.</p>", "", "", ""
    if pdf_path not in _cache:                      # read + index each paper once
        doc = load_pdf(pdf_path)
        _cache[pdf_path] = (doc, Retriever(doc.chunks))
    doc, retriever = _cache[pdf_path]

    feats = extract_features(doc, question, retriever)          # 1. analyse
    router = get_router()
    d = router.decide(feats)                                     # 2. decide
    route = {"Automatic (router decides)": d["route"], "Force RAG": "RAG",
             "Force Long Context": "LC"}[mode]
    out = run_rag(doc, question, retriever) if route == "RAG" else run_lc(doc, question)  # 3. answer

    color = "#047857" if d["route"] == "RAG" else "#b45309"
    name = "RAG (retrieval)" if d["route"] == "RAG" else "Long Context (full paper)"
    conf = d["prob_lc"] if d["route"] == "LC" else 1 - d["prob_lc"]
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in d["reasons"])
    decision_html = (
        f"<div style='background:{color};color:white;padding:16px 20px;border-radius:12px'>"
        f"<span style='color:white'>Decision: </span><b style='font-size:1.5em;color:white'>{name}</b>"
        f"<br><span style='color:white'>Confidence {conf:.0%} · {router.name}</span>"
        f"</div><ul style='margin-top:8px'>{reasons}</ul>"
        + ("" if route == d["route"] else f"<p><i>Manually forced to {route}.</i></p>"))

    saved = 100 * (1 - feats["est_rag_cost"] / max(feats["est_lc_cost"], 1e-12))
    stats = (f"**Answered with:** {'RAG' if route == 'RAG' else 'Long Context'}  \n"
             f"**Time:** {out['latency_s']:.2f}s · **Tokens:** {out['total_tokens']:,} · "
             f"**Cost:** ₹{out['cost_usd'] * config.USD_TO_INR:.4f}"
             + (f"  \n💰 About {saved:.0f}% cheaper than sending the whole paper."
                if route == "RAG" and saved >= 5 else ""))
    passages = ("\n\n".join(f"**Chunk {h['chunk_id']}** (similarity {h['score']})\n\n"
                            f"{h['text'][:800]}..." for h in out["retrieved"])
                if route == "RAG" else "_Long Context used the whole paper._")
    return decision_html, out["answer"], stats, passages


with gr.Blocks(title="RAG or Long Context?") as demo:
    gr.HTML("<div style='padding:22px 26px;border-radius:14px;color:white;"
            "background:linear-gradient(120deg,#1e3a8a,#4f46e5 60%,#7c3aed)'>"
            "<h1 style='color:white;margin:0'>🔀 RAG or Long Context?</h1>"
            "<p style='margin:6px 0 0;color:white'>Upload a research paper and ask a question. A router "
            "trained on real experiments decides the most cost-efficient way to answer.</p></div>")
    with gr.Row():
        with gr.Column(scale=1):
            pdf = gr.File(label="Research paper (PDF)", file_types=[".pdf"], type="filepath")
            q = gr.Textbox(label="Your question", placeholder="e.g. What dataset did the authors use?")
            with gr.Accordion("Advanced (for analysis)", open=False):
                mode = gr.Dropdown(["Automatic (router decides)", "Force RAG", "Force Long Context"],
                                   value="Automatic (router decides)", label="Mode")
            btn = gr.Button("Get answer →", variant="primary")
        with gr.Column(scale=1):
            dec = gr.HTML()
            ans = gr.Textbox(label="Answer", lines=3)
            stats = gr.Markdown()
            with gr.Accordion("Passages used", open=False):
                psg = gr.Markdown()
    btn.click(answer, [pdf, q, mode], [dec, ans, stats, psg])

if __name__ == "__main__":
    demo.launch()
