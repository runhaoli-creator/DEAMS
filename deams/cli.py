from __future__ import annotations

from pathlib import Path

import typer
from rich import print

from deams.config import load_config
from deams.consensus.ecl import EpistemicConsensusLayer
from deams.distributed.launcher import build_launch_spec
from deams.training.topology import default_blackwell_swarm
from deams.types import BeliefTuple

app = typer.Typer(help="DEAMS research CLI")


@app.command("show-config")
def show_config(config_path: Path) -> None:
    config = load_config(config_path)
    print(config.model_dump())


@app.command("show-swarm")
def show_swarm() -> None:
    swarm = default_blackwell_swarm()
    print(swarm.model_dump())


@app.command("simulate-consensus")
def simulate_consensus(rounds: int = 1) -> None:
    ecl = EpistemicConsensusLayer()
    local_beliefs = {
        "qwen-0": {"red_block": 0.55, "blue_block": 0.45},
        "llama-4": {"red_block": 0.40, "blue_block": 0.60},
    }
    broadcasts = [
        BeliefTuple(
            agent_id="qwen-1",
            agent_role="perception",
            semantic_class="red_block",
            uncertainty=0.15,
            feature_vector=[0.1, 0.2, 0.3],
            belief_distribution={"red_block": 0.92, "blue_block": 0.08},
        ),
        BeliefTuple(
            agent_id="llama-5",
            agent_role="reasoning",
            semantic_class="red_block",
            uncertainty=0.35,
            feature_vector=[0.4, 0.1, 0.9],
            belief_distribution={"red_block": 0.70, "blue_block": 0.30},
        ),
    ]

    current = local_beliefs
    for step in range(rounds):
        results = ecl.consensus_round(current, broadcasts)
        current = {
            agent_id: result.updated_distribution for agent_id, result in results.items()
        }
        print({"round": step + 1, "results": {k: v.model_dump() for k, v in results.items()}})


@app.command("simulate-episode")
def simulate_episode(
    observation: str = "A room with a red block next to a blue block",
    config_path: Path | None = None,
) -> None:
    from deams.rollouts.simulator import LocalSwarmSimulator
    simulator = LocalSwarmSimulator.from_config_path(str(config_path)) if config_path else LocalSwarmSimulator()
    print(simulator.run_episode(observation))


@app.command("launch-spec")
def launch_spec(config_path: Path = Path("configs/deams_maniskill3.yaml")) -> None:
    print(build_launch_spec(config_path))


@app.command("train-prototype")
def train_prototype(
    config_path: Path = Path("configs/deams_maniskill3.yaml"),
    episodes: int = 4,
) -> None:
    from deams.train.runner import train_from_config
    print(train_from_config(config_path, max_episodes=episodes))


@app.command("run-experiment")
def run_experiment(
    config_path: Path = Path("configs/deams_vsbench.yaml"),
    episodes: int = 50,
    consensus_rounds: int = 2,
) -> None:
    """Run a real DEAMS experiment with actual models and datasets."""
    from deams.train.real_runner import run_experiment_from_config
    result = run_experiment_from_config(
        config_path=str(config_path),
        max_episodes=episodes,
        consensus_rounds=consensus_rounds,
    )
    print({
        "config": result.config_name,
        "dataset": result.dataset,
        "episodes": result.num_episodes,
        "SR": result.success_rate,
        "CE": result.communication_efficiency,
        "ECE": result.expected_calibration_error,
        "wall_time_s": result.wall_time_s,
    })


if __name__ == "__main__":
    app()
