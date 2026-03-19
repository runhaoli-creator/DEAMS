from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class DatasetSpec:
    name: str
    task_focus: str
    preprocessing: list[str]
    metrics: list[str]


DATASETS = {
    "maniskill3": DatasetSpec(
        name="ManiSkill3 Track 1",
        task_focus="multi-agent embodied planning and object rearrangement",
        preprocessing=[
            "sample egocentric RGB-D frames at 224x224",
            "sample high-resolution crops at 448x448 for Qwen dynamic resolution",
            "serialize symbolic actions and multi-robot sub-team assignments",
        ],
        metrics=["success_rate", "communication_efficiency", "expected_calibration_error"],
    ),
    "vsbench": DatasetSpec(
        name="Visual Strategic Bench",
        task_focus="strategic reasoning in cooperative, competitive, and mixed-motive settings",
        preprocessing=[
            "convert game state into interleaved multi-image episodes",
            "attach per-turn belief messages and action labels",
            "normalize episode return for cross-game comparison",
        ],
        metrics=["success_rate", "communication_efficiency", "expected_calibration_error"],
    ),
    "cvdn": DatasetSpec(
        name="Cooperative Vision-and-Dialog Navigation",
        task_focus="uncertainty-aware dialog-grounded navigation",
        preprocessing=[
            "represent Navigator-Oracle turns as swarm interaction traces",
            "preserve dialogue history and panoramic observations",
            "tag clarification requests triggered by high semantic entropy",
        ],
        metrics=["success_rate", "communication_efficiency", "expected_calibration_error"],
    ),
}
