# RAG or Long Context?

**A cost-aware router that decides, per question, how an LLM should read a long research paper.**

On 106 questions from 40 unseen papers, it cut estimated cost by **51.8%** compared with always sending the full paper, while keeping **92%** of the answer F1.

## The idea

- **Long Context (LC)** sends the whole paper to the LLM. It is thorough but costly.
- **RAG** sends only the top 5 chunks. It is cheap but can miss evidence.

The router predicts which one to use **before generating any answer**, then runs only that route.

```mermaid
flowchart LR
    A[Paper + question] --> B[30 pre-answer features]
    B --> C{Decision Tree router}
    C -- RAG --> D[Top-5 chunks]
    C -- LC --> E[Full paper]
    D --> F[Qwen2.5-3B-Instruct]
    E --> F
```

## Results

| Strategy | Answer F1 | Tokens / question | Total cost (₹) | Latency (s) | % to LC |
|---|---|---|---|---|---|
| Always RAG | 0.278 | 1,863 | 17.41 | 1.57 | 0 |
| Always LC | 0.334 | 5,678 | 51.69 | 3.20 | 100 |
| Rule-based | 0.316 | 4,293 | 39.19 | 2.52 | 71 |
| Question-only router | 0.309 | 3,905 | 35.75 | 2.43 | 57 |
| Self-Route (simulated) | 0.317 | 2,956 | 27.31 | 2.11 | 21 |
| **Learned router** | **0.307** | **2,697** | **24.90** | **1.91** | **25** |
| Oracle (upper bound) | 0.418 | 2,851 | 26.27 | 1.97 | 26 |

The router is the cheapest of the routing strategies tested. Its F1 differences from Always LC, Self-Route and the other routers are **not statistically significant** (95% bootstrap intervals include zero). Costs are estimates at reference API prices.

![Quality vs cost](quality_vs_cost.png)

**When does LC help?** It was the preferred route for 37.9% of questions where retrieval missed all the gold evidence, against 18.5% where it found all of it.

![Feature importance](feature_importance.png)

## Method

- **Data:** 546 QASPER questions from 200 papers, split by paper (440 development, 106 test).
- **Features:** 30 signals about the document, question, retrieval, keyword coverage, semantic evidence and cost.
- **Labels:** LC only if it beats RAG's F1 by at least 0.10, or is at least as good and no more expensive.
- **Model selection:** four classifiers with grouped 5-fold cross-validation; a Decision Tree scored best.

## Run it

Needs a GPU (developed on a Colab T4).

```bash
pip install -r requirements.txt
python 1_collect_data_v2.py --papers 150 --questions-per-paper 4
python 2_train_router.py
python 3_evaluate.py
python 4_analysis.py
python app.py
```

A fresh collection samples differently from the original run, which also included 180 questions from an earlier pass (`1_collect_data.py`), so numbers will differ slightly. Without a trained `models/router.joblib`, the demo uses the rule-based router.

## Limitations

- One small LLM, with input capped at 12,000 tokens.
- Small test set, so modest F1 differences cannot be detected reliably.
- Token F1 penalises correct answers worded differently.

## Team

P. Stuti Keerthana and Ananya R Nair, supervised by Dr. J. Vijaya, Dr. SPM IIIT Naya Raipur.
