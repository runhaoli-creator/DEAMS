from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from deams.config import DEAMSConfig, load_config
from deams.data.loaders import DatasetAdapter
from deams.reporting.summary import summarize_records
from deams.rollouts.simulator import LocalSwarmSimulator
from deams.train.runtime import RuntimeBackend
from deams.types import MetricRecord


@dataclass(slots=True)
class TrainSummary:
    config_path: str
    backend: str
    dataset_name: str
    num_episodes: int
    metrics: dict[str, float]


class DEAMSTrainRunner:
    def __init__(self, config: DEAMSConfig, backend: RuntimeBackend | None = None) -> None:
        self.config = config
        self.backend = backend or RuntimeBackend.from_config(config)
        self.simulator = LocalSwarmSimulator(adapter_factory=self.backend.build_adapters)

    def run(self, max_episodes: int = 4) -> TrainSummary:
        dataset_name = self.config.evaluation.datasets[0]
        dataset = DatasetAdapter(dataset_name)
        observations = dataset.sample_observations(limit=max_episodes)

        metric_records: list[MetricRecord] = []
        for record in observations:
            episode_result = self.simulator.run_episode(record.observation, target_class=record.target_class)
            metric_records.extend(MetricRecord.model_validate(item) for item in episode_result["metrics"])

        summary = summarize_records(metric_records)
        return TrainSummary(
            config_path=self.config.experiment_name,
            backend=self.backend.mode,
            dataset_name=dataset_name,
            num_episodes=len(observations),
            metrics=summary,
        )


def train_from_config(config_path: str | Path, max_episodes: int = 4) -> TrainSummary:
    config = load_config(config_path)
    runner = DEAMSTrainRunner(config)
    return runner.run(max_episodes=max_episodes)
