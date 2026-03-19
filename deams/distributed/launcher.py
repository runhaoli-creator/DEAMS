from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from deams.config import load_config


def build_launch_spec(config_path: str | Path) -> dict[str, object]:
    config = load_config(config_path)
    return {
        "world_size": config.infrastructure.gpus,
        "backend": "deepspeed",
        "deepspeed_config": "configs/deepspeed/zero3_nvfp4.json",
        "master_port": 29500,
        "training_algorithm": config.training.algorithm,
        "interconnect": config.infrastructure.interconnect,
        "use_unsloth": config.training.use_unsloth,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a launch spec for DEAMS distributed runs")
    parser.add_argument("--config", default="configs/deams_maniskill3.yaml")
    parser.add_argument("--output", default="-")
    args = parser.parse_args()

    spec = build_launch_spec(args.config)
    if args.output == "-":
        print(yaml.safe_dump(spec, sort_keys=False))
    else:
        Path(args.output).write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
