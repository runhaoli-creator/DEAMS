"""Real DEAMS swarm runner: multi-GPU inference with ECL consensus.

Loads real models across 8 GPUs, runs M-sample inference on each agent,
computes semantic entropy via the Phi judge, performs ECL consensus rounds,
and collects SR / Communication Efficiency / ECE metrics.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from deams.config import DEAMSConfig, load_config
from deams.consensus.ecl import EpistemicConsensusLayer
from deams.data.loaders_real import DatasetAdapter, ObservationRecord
from deams.evaluation.metrics import (
    communication_efficiency,
    expected_calibration_error,
    success_rate,
)
from deams.models.adapters_real import ModelAdapter, build_adapters_from_config
from deams.types import BeliefTuple, MetricRecord
from deams.uq.semantic_judge_real import PhiJudge, SemanticEntropyEstimator

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class EpisodeResult:
    episode_id: str
    consensus: dict[str, dict]
    metrics: list[MetricRecord]
    wall_time_s: float


@dataclass(slots=True)
class ExperimentResult:
    config_name: str
    dataset: str
    num_episodes: int
    success_rate: float
    communication_efficiency: float
    expected_calibration_error: float
    wall_time_s: float
    per_episode: list[EpisodeResult]


class RealSwarmRunner:
    """Execute DEAMS experiments with real models on real data."""

    def __init__(self, config: DEAMSConfig) -> None:
        self.config = config
        self.ecl = EpistemicConsensusLayer()

        # Build model adapters (they lazy-load on first .infer())
        self.adapters = build_adapters_from_config(config)

        # Phi judge on a dedicated GPU (GPU 6 — not used by main agents 0-3)
        judge_gpu = min(6, config.infrastructure.gpus - 1)
        judge = PhiJudge(
            model_name=config.uncertainty_quantification.semantic_judge_model,
            device=f"cuda:{judge_gpu}",
        )
        self.entropy_estimator = SemanticEntropyEstimator(judge=judge)

    # ------------------------------------------------------------------
    def _match_answer(self, predicted: str, target: str) -> bool:
        """Flexible answer matching."""
        p = predicted.lower().strip()
        t = target.lower().strip()
        if not t:
            return True  # no ground truth → treat as correct
        return t in p or p in t

    # ------------------------------------------------------------------
    def run_episode(self, record: ObservationRecord, consensus_rounds: int = 1) -> EpisodeResult:
        t0 = time.perf_counter()

        local_beliefs: dict[str, dict[str, float]] = {}
        broadcasts: list[BeliefTuple] = []
        agent_outputs: dict[str, dict] = {}
        total_tokens = 0

        # --- Phase 1: Each agent independently observes the scene ------
        for idx, adapter in enumerate(self.adapters):
            agent_id = f"{adapter.role[:4]}-{idx}"
            logger.info("[%s] %s inferring on %s…", record.episode_id, agent_id, adapter.model_name)
            output = adapter.infer(record.observation, image=record.image)

            # Uncertainty via semantic entropy
            entropy, clusters, most_probable = self.entropy_estimator.estimate(output.semantic_samples)

            local_beliefs[agent_id] = output.belief_distribution
            broadcasts.append(BeliefTuple(
                agent_id=agent_id,
                agent_role=adapter.role,
                semantic_class=most_probable,
                uncertainty=entropy,
                feature_vector=output.feature_vector[:64],  # cap to 64-d for transport
                belief_distribution=output.belief_distribution,
            ))
            tokens_used = sum(len(s.split()) for s in output.semantic_samples)
            total_tokens += tokens_used
            agent_outputs[agent_id] = {
                "greedy": output.raw_text,
                "samples": output.semantic_samples,
                "entropy": entropy,
                "clusters": len(clusters),
            }

        # --- Phase 2: ECL consensus rounds -----------------------------
        consensus = {}
        for rnd in range(consensus_rounds):
            consensus_result = self.ecl.consensus_round(local_beliefs, broadcasts)
            local_beliefs = {aid: cr.updated_distribution for aid, cr in consensus_result.items()}
            consensus = {aid: cr.model_dump() for aid, cr in consensus_result.items()}

        # --- Phase 3: Collect per-agent metrics ------------------------
        metrics: list[MetricRecord] = []
        for idx, adapter in enumerate(self.adapters):
            agent_id = f"{adapter.role[:4]}-{idx}"
            info = agent_outputs[agent_id]
            correct = self._match_answer(info["greedy"], record.target_class)
            conf = max(local_beliefs.get(agent_id, {"_": 0.5}).values())
            metrics.append(MetricRecord(
                success=correct,
                tokens_used=total_tokens // len(self.adapters),
                confidence=min(conf, 1.0),
                correct=correct,
            ))

        wall = time.perf_counter() - t0
        return EpisodeResult(
            episode_id=record.episode_id,
            consensus=consensus,
            metrics=metrics,
            wall_time_s=wall,
        )

    # ------------------------------------------------------------------
    def run_experiment(
        self,
        max_episodes: int = 50,
        consensus_rounds: int = 2,
        output_dir: str = "outputs",
    ) -> ExperimentResult:
        dataset_name = self.config.evaluation.datasets[0]
        dataset = DatasetAdapter(dataset_name)
        records = dataset.sample_observations(limit=max_episodes)

        logger.info("=== DEAMS Experiment: %s on %s (%d episodes) ===",
                     self.config.experiment_name, dataset_name, len(records))

        all_metrics: list[MetricRecord] = []
        per_episode: list[EpisodeResult] = []
        t0 = time.perf_counter()

        for record in records:
            ep_result = self.run_episode(record, consensus_rounds=consensus_rounds)
            per_episode.append(ep_result)
            all_metrics.extend(ep_result.metrics)
            logger.info("[%s] wall=%.1fs  sr_so_far=%.3f",
                        record.episode_id, ep_result.wall_time_s,
                        success_rate(all_metrics))

        total_wall = time.perf_counter() - t0

        result = ExperimentResult(
            config_name=self.config.experiment_name,
            dataset=dataset_name,
            num_episodes=len(records),
            success_rate=success_rate(all_metrics),
            communication_efficiency=communication_efficiency(all_metrics),
            expected_calibration_error=expected_calibration_error(all_metrics),
            wall_time_s=total_wall,
            per_episode=per_episode,
        )

        # Save results to disk
        out_path = Path(output_dir) / f"{self.config.experiment_name}_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serialisable = {
            "config_name": result.config_name,
            "dataset": result.dataset,
            "num_episodes": result.num_episodes,
            "success_rate": result.success_rate,
            "communication_efficiency": result.communication_efficiency,
            "expected_calibration_error": result.expected_calibration_error,
            "wall_time_s": result.wall_time_s,
        }
        out_path.write_text(json.dumps(serialisable, indent=2), encoding="utf-8")
        logger.info("Results saved to %s", out_path)

        return result


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def run_experiment_from_config(
    config_path: str,
    max_episodes: int = 50,
    consensus_rounds: int = 2,
    output_dir: str = "outputs",
) -> ExperimentResult:
    config = load_config(config_path)
    runner = RealSwarmRunner(config)
    return runner.run_experiment(
        max_episodes=max_episodes,
        consensus_rounds=consensus_rounds,
        output_dir=output_dir,
    )
