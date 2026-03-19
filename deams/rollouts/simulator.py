from __future__ import annotations

from collections.abc import Callable

from deams.consensus.ecl import EpistemicConsensusLayer
from deams.config import DEAMSConfig, load_config
from deams.models.adapters import ModelAdapter, build_default_adapters
from deams.training.magrpo import MAGRPOTrainer, RolloutSample
from deams.types import BeliefTuple
from deams.uq.semantic_judge import SemanticEntropyEstimator


class LocalSwarmSimulator:
    """Lightweight, model-free simulator for exercising DEAMS logic locally."""

    def __init__(
        self,
        config: DEAMSConfig | None = None,
        adapter_factory: Callable[[DEAMSConfig | None], list[ModelAdapter]] | None = None,
    ) -> None:
        self.config = config
        if adapter_factory is not None and config is not None:
            self.adapters = adapter_factory(config)
        else:
            self.adapters = build_default_adapters()
        self.entropy_estimator = SemanticEntropyEstimator()
        self.ecl = EpistemicConsensusLayer()
        self.trainer = MAGRPOTrainer()

    @classmethod
    def from_config_path(cls, config_path: str) -> "LocalSwarmSimulator":
        config = load_config(config_path)
        return cls(config=config)

    def run_episode(self, observation: str, target_class: str = "red_block") -> dict[str, object]:
        local_beliefs: dict[str, dict[str, float]] = {}
        broadcasts: list[BeliefTuple] = []
        samples: list[RolloutSample] = []

        for index, adapter in enumerate(self.adapters):
            output = adapter.infer(observation)
            entropy, _, semantic_class = self.entropy_estimator.estimate(output.semantic_samples)
            agent_id = f"agent-{index}"
            local_beliefs[agent_id] = output.belief_distribution
            broadcasts.append(
                BeliefTuple(
                    agent_id=agent_id,
                    agent_role=adapter.role,
                    semantic_class=semantic_class,
                    uncertainty=entropy,
                    feature_vector=output.feature_vector,
                    belief_distribution=output.belief_distribution,
                )
            )
            reward = output.belief_distribution.get("red_block", 0.0)
            samples.append(
                RolloutSample(
                    agent_id=agent_id,
                    reward=reward,
                    logprob=-0.1,
                    tokens_used=64 + index,
                    success=max(output.belief_distribution, key=output.belief_distribution.get) == target_class,
                    confidence=max(output.belief_distribution.values()),
                    correct=max(output.belief_distribution, key=output.belief_distribution.get) == target_class,
                )
            )

        consensus = self.ecl.consensus_round(local_beliefs, broadcasts)
        advantages = self.trainer.compute_group_advantages(samples)
        metrics = self.trainer.summarize_metrics(samples)
        return {
            "consensus": {agent_id: result.model_dump() for agent_id, result in consensus.items()},
            "advantages": advantages.relative_advantages,
            "metrics": [metric.model_dump() for metric in metrics],
        }
