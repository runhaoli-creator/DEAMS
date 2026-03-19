from deams.consensus.ecl import EpistemicConsensusLayer
from deams.types import BeliefTuple


def test_confidence_weight_decreases_with_uncertainty() -> None:
    ecl = EpistemicConsensusLayer()
    assert ecl.confidence_weight(0.1) > ecl.confidence_weight(1.0)


def test_consensus_round_shifts_distribution_toward_confident_peer() -> None:
    ecl = EpistemicConsensusLayer()
    local_beliefs = {"agent-a": {"red": 0.2, "blue": 0.8}}
    broadcasts = [
        BeliefTuple(
            agent_id="agent-b",
            agent_role="perception",
            semantic_class="red",
            uncertainty=0.01,
            feature_vector=[0.1, 0.2],
            belief_distribution={"red": 0.95, "blue": 0.05},
        )
    ]

    result = ecl.consensus_round(local_beliefs, broadcasts)["agent-a"]

    assert result.updated_distribution["red"] > 0.2
    assert result.updated_distribution["blue"] < 0.8
    assert result.aggregate_confidence > 0.9
