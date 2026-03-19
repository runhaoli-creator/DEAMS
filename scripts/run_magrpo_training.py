#!/usr/bin/env python3
"""Run real MAGRPO training.

Usage:
    python scripts/run_magrpo_training.py --dataset vsbench --steps 100 --output-dir outputs/training_vsbench
    python scripts/run_magrpo_training.py --dataset ALL --steps 60 --output-dir outputs/training
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from deams.config import DEAMSConfig
from deams.training.magrpo_real import MAGRPOTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("magrpo-cli")

DATASETS = ["vsbench", "cvdn", "maniskill3"]


def build_config(dataset: str, swarm_size: int = 4) -> DEAMSConfig:
    models_list = []
    model_names = ["Qwen/Qwen2.5-VL-7B-Instruct", "OpenGVLab/InternVL3-8B"]
    for i in range(swarm_size):
        m = model_names[i % len(model_names)]
        models_list.append({
            "model_name": m,
            "count": 1,
            "role": "perception" if "Qwen" in m else "reasoning",
            "quantization": "bf16",
        })
    cfg_dict = {
        "experiment_name": f"magrpo_training_{dataset}",
        "swarm_name": "deams-blackwell-8",
        "objective": "MAGRPO LoRA fine-tuning.",
        "models": models_list,
        "uncertainty_quantification": {
            "num_samples": 5,
            "temperature": 1.0,
            "top_p": 0.9,
            "semantic_judge_model": "microsoft/Phi-3.5-mini-instruct",
        },
        "belief_exchange": {
            "transport": "nvlink",
            "tuple_fields": ["semantic_class", "uncertainty", "feature_vector", "belief_distribution"],
            "consensus_rule": "confidence_weighted_bayesian_average",
        },
        "training": {
            "algorithm": "MAGRPO",
            "learning_rate": 2e-5,
            "lora_rank": 16,
            "group_size": swarm_size,
            "deepspeed_stage": "zero-3",
            "zero3_config": "configs/deepspeed/zero3_nvfp4.json",
            "optimizer": "adamw",
            "scheduler": "cosine",
            "use_unsloth": True,
            "max_steps": 100,
        },
        "infrastructure": {
            "gpus": 8,
            "interconnect": "nvlink",
            "precision": "bf16",
            "gpu_type": "NVIDIA Blackwell 6000",
            "gpu_memory_gb": 96,
        },
        "evaluation": {
            "datasets": [dataset],
            "baselines": [],
            "metrics": ["success_rate", "communication_efficiency", "expected_calibration_error"],
        },
    }
    return DEAMSConfig.model_validate(cfg_dict)


def main() -> None:
    parser = argparse.ArgumentParser(description="MAGRPO training")
    parser.add_argument("--dataset", default="vsbench",
                        help="Dataset name or ALL for sequential training on all 3")
    parser.add_argument("--steps", type=int, default=60,
                        help="Training steps per dataset")
    parser.add_argument("--rollouts", type=int, default=4,
                        help="Rollout episodes per step")
    parser.add_argument("--eval-every", type=int, default=10,
                        help="Evaluate every N steps")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--swarm-size", type=int, default=4)
    parser.add_argument("--output-dir", default="outputs/training")
    args = parser.parse_args()

    datasets = DATASETS if args.dataset.upper() == "ALL" else [args.dataset]

    logger.info("=" * 72)
    logger.info("MAGRPO TRAINING PIPELINE")
    logger.info("Datasets: %s", datasets)
    logger.info("Steps/dataset: %d, rollouts/step: %d", args.steps, args.rollouts)
    logger.info("=" * 72)

    all_results = {}
    t0 = time.perf_counter()

    for ds in datasets:
        logger.info("-" * 60)
        logger.info("Training on %s ...", ds)
        logger.info("-" * 60)

        config = build_config(ds, swarm_size=args.swarm_size)
        out_dir = Path(args.output_dir) / ds

        trainer = MAGRPOTrainer(
            config=config,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            learning_rate=args.lr,
            max_steps=args.steps,
            eval_every=args.eval_every,
            rollouts_per_step=args.rollouts,
        )

        metrics = trainer.train(
            train_dataset=ds,
            eval_dataset=ds,
            output_dir=str(out_dir),
        )

        all_results[ds] = {
            "steps": len(metrics),
            "final_eval_sr": metrics[-1].eval_sr if metrics else 0,
            "final_reward": metrics[-1].mean_reward if metrics else 0,
            "final_loss": metrics[-1].policy_loss if metrics else 0,
        }

        # Free GPU memory between datasets
        del trainer
        import torch
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    total_wall = time.perf_counter() - t0

    logger.info("=" * 72)
    logger.info("ALL TRAINING COMPLETE in %.1fs", total_wall)
    for ds, res in all_results.items():
        logger.info("  %s: SR=%.4f  reward=%.3f  loss=%.4f",
                     ds, res["final_eval_sr"], res["final_reward"], res["final_loss"])
    logger.info("=" * 72)

    # Save summary
    import json
    summary_path = Path(args.output_dir) / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({
        "datasets": all_results,
        "total_wall_seconds": round(total_wall, 1),
        "config": {
            "steps": args.steps,
            "rollouts_per_step": args.rollouts,
            "lr": args.lr,
            "lora_rank": args.lora_rank,
            "swarm_size": args.swarm_size,
        },
    }, indent=2), encoding="utf-8")
    logger.info("Summary → %s", summary_path)


if __name__ == "__main__":
    main()
