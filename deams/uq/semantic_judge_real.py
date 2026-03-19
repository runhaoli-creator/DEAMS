"""Real Phi-3.5-mini-powered semantic entailment judge for uncertainty quantification.

Clusters M sampled rationales by testing bidirectional entailment via
Phi-3.5-mini-instruct, then computes Semantic Entropy.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SemanticCluster:
    label: str
    count: int
    probability: float


# ---------------------------------------------------------------------------

class PhiJudge:
    """Real Phi-3.5-mini entailment judge for semantic clustering."""

    ENTAILMENT_PROMPT = (
        "You are a semantic equivalence judge. Given two statements A and B, "
        "determine whether they express the same meaning.\n\n"
        "Statement A: {a}\n"
        "Statement B: {b}\n\n"
        "Answer ONLY 'yes' or 'no'."
    )

    def __init__(
        self,
        model_name: str = "microsoft/Phi-3.5-mini-instruct",
        device: str = "cuda:7",          # use the last GPU for the judge
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading Phi judge %s on %s…", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            device_map=self.device,
        )
        self._model.eval()
        logger.info("✓ Phi judge loaded on %s", self.device)

    @torch.inference_mode()
    def entails(self, a: str, b: str) -> bool:
        """Check bidirectional entailment between two statements."""
        self.load()
        prompt = self.ENTAILMENT_PROMPT.format(a=a, b=b)
        messages = [{"role": "user", "content": prompt}]
        text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer(text, return_tensors="pt").to(self.device)
        gen_cfg = GenerationConfig(max_new_tokens=4, do_sample=False)
        ids = self._model.generate(**inputs, generation_config=gen_cfg)
        answer = self._tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
        return answer.startswith("yes")

    def cluster(self, samples: list[str]) -> list[SemanticCluster]:
        """Cluster samples by bidirectional entailment."""
        if not samples:
            return []

        self.load()
        clusters: list[list[str]] = []

        for sample in samples:
            merged = False
            for cluster in clusters:
                representative = cluster[0]
                if self.entails(representative, sample) and self.entails(sample, representative):
                    cluster.append(sample)
                    merged = True
                    break
            if not merged:
                clusters.append([sample])

        total = len(samples)
        return [
            SemanticCluster(
                label=cluster[0],
                count=len(cluster),
                probability=len(cluster) / total,
            )
            for cluster in clusters
        ]


# ---------------------------------------------------------------------------

class SemanticEntropyEstimator:
    """Estimate semantic entropy from M sampled responses using a real judge."""

    def __init__(self, judge: PhiJudge | None = None) -> None:
        self.judge = judge or PhiJudge()

    def estimate(self, samples: list[str]) -> tuple[float, list[SemanticCluster], str]:
        clusters = self.judge.cluster(samples)
        entropy = 0.0
        for cluster in clusters:
            p = cluster.probability
            if p > 0:
                entropy -= p * math.log(p)
        most_probable = max(clusters, key=lambda c: c.probability).label if clusters else "unknown"
        return entropy, clusters, most_probable
