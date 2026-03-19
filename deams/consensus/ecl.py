from __future__ import annotations

import math
from collections import defaultdict

from deams.types import BeliefTuple, ConsensusResult


class EpistemicConsensusLayer:
    """Uncertainty-weighted decentralized belief fusion for multimodal swarms."""

    def confidence_weight(self, uncertainty: float) -> float:
        return math.exp(-uncertainty)

    def update_distribution(
        self,
        local_distribution: dict[str, float],
        incoming_belief: BeliefTuple,
    ) -> dict[str, float]:
        # alpha = peer's confidence weight (high when peer is certain)
        # We use alpha as a *mixing coefficient* capped at 0.5 so no single
        # peer can fully overwrite the local belief.  The local agent always
        # retains at least half of its own belief.
        alpha = self.confidence_weight(incoming_belief.uncertainty) * 0.4  # max 0.4
        keys = set(local_distribution) | set(incoming_belief.belief_distribution)
        updated: dict[str, float] = {}
        for key in keys:
            p_local = local_distribution.get(key, 0.0)
            p_peer = incoming_belief.belief_distribution.get(key, 0.0)
            updated[key] = ((1 - alpha) * p_local) + (alpha * p_peer)

        total = sum(updated.values())
        if total == 0:
            return {key: 1.0 / len(updated) for key in updated}
        return {key: value / total for key, value in updated.items()}

    def consensus_round(
        self,
        local_beliefs: dict[str, dict[str, float]],
        broadcasts: list[BeliefTuple],
    ) -> dict[str, ConsensusResult]:
        results: dict[str, ConsensusResult] = {}
        for recipient_id, current_distribution in local_beliefs.items():
            updated = current_distribution.copy()
            contributors: list[str] = []
            confidence_accumulator = 0.0
            for broadcast in broadcasts:
                if broadcast.agent_id == recipient_id:
                    continue
                updated = self.update_distribution(updated, broadcast)
                contributors.append(broadcast.agent_id)
                confidence_accumulator += self.confidence_weight(broadcast.uncertainty)

            aggregate_confidence = 0.0
            if contributors:
                aggregate_confidence = min(confidence_accumulator / len(contributors), 1.0)

            results[recipient_id] = ConsensusResult(
                recipient_agent_id=recipient_id,
                updated_distribution=updated,
                aggregate_confidence=aggregate_confidence,
                contributing_peers=contributors,
            )
        return results

    def belief_map(self, broadcasts: list[BeliefTuple]) -> dict[str, list[BeliefTuple]]:
        grouped: dict[str, list[BeliefTuple]] = defaultdict(list)
        for belief in broadcasts:
            grouped[belief.semantic_class].append(belief)
        return dict(grouped)
