"""
Routers: decide RAG or LC from the features.

* RuleRouter     - fixed, hand-picked thresholds (BASELINE we compare against)
* LearnedRouter  - classifier trained on real RAG-vs-LC outcomes (OUR METHOD)
"""
import joblib
import numpy as np

import config
from features import FEATURE_NAMES

MODEL_PATH = config.MODELS_DIR / "router.joblib"


class RuleRouter:
    """Hand-written rule: use LC when retrieval looks weak or the question looks
    multi-hop, as long as the document fits the context window."""
    name = "Rule-based router"

    def __init__(self, sim_threshold=0.45, coverage_threshold=0.6):
        self.sim_threshold = sim_threshold
        self.coverage_threshold = coverage_threshold

    def decide(self, f: dict) -> dict:
        reasons = []
        if f["context_fit"] > 1.0:
            return {"route": "RAG", "prob_lc": 0.0,
                    "reasons": ["Document is larger than the context window"]}
        if f["top1_sim"] < self.sim_threshold:
            reasons.append(f"top-1 similarity {f['top1_sim']:.2f} < {self.sim_threshold}")
        if f["evidence_coverage"] < self.coverage_threshold:
            reasons.append(f"evidence coverage {f['evidence_coverage']:.2f} < "
                           f"{self.coverage_threshold}")
        if f["multihop_score"] >= 2:
            reasons.append("question looks multi-hop")
        route = "LC" if reasons else "RAG"
        if not reasons:
            reasons = ["retrieval looks strong -> cheaper RAG is enough"]
        return {"route": route, "prob_lc": 1.0 if route == "LC" else 0.0, "reasons": reasons}


class LearnedRouter:
    name = "Learned router"

    def __init__(self, path=MODEL_PATH):
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.threshold = bundle.get("threshold", 0.5)
        self.model_name = bundle.get("model_name", "model")
        self.importances = bundle.get("importances", {})

    @staticmethod
    def available(path=MODEL_PATH) -> bool:
        return path.exists()

    def prob_lc(self, feature_rows: list[dict]) -> np.ndarray:
        X = np.array([[r[n] for n in self.features] for r in feature_rows])
        return self.model.predict_proba(X)[:, 1]

    def decide(self, f: dict) -> dict:
        p = float(self.prob_lc([f])[0])
        route = "LC" if p >= self.threshold else "RAG"
        top = sorted(self.importances.items(), key=lambda kv: -kv[1])[:3]
        reasons = [f"P(LC better) = {p:.2f} (threshold {self.threshold:.2f}, "
                   f"model: {self.model_name})"]
        if top:
            reasons.append("Most influential features: " +
                           ", ".join(f"{k}={f[k]:.3g}" for k, _ in top))
        return {"route": route, "prob_lc": p, "reasons": reasons}


def get_router():
    if LearnedRouter.available():
        return LearnedRouter()
    return RuleRouter()


assert FEATURE_NAMES  # router models are trained on exactly these features
