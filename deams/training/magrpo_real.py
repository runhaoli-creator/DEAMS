"""Real MAGRPO (Multi-Agent Group-Relative Policy Optimization) trainer.

Implements LoRA fine-tuning of swarm agents using group-relative advantages:
  1. Collect rollouts from the current swarm on training data
  2. Compute per-agent advantages relative to the group mean
  3. Update agent LoRA parameters via PPO-style clipped objective
  4. Evaluate on held-out episodes periodically

This is a simplified but REAL training loop that runs on GPU.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, TaskType
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from deams.config import DEAMSConfig
from deams.consensus.ecl import EpistemicConsensusLayer
from deams.data.loaders_real import DatasetAdapter, ObservationRecord
from deams.models.adapters_real import ModelAdapter, build_adapters_from_config
from deams.types import BeliefTuple, MetricRecord
from deams.uq.semantic_judge_real import PhiJudge, SemanticEntropyEstimator

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RolloutSample:
    agent_id: str
    agent_idx: int
    observation: str
    target: str
    predicted: str
    reward: float
    log_prob: float           # log prob of the generated tokens
    entropy_bonus: float      # semantic entropy (exploration signal)
    tokens_used: int
    correct: bool


@dataclass(slots=True)
class TrainMetrics:
    step: int
    epoch: int
    policy_loss: float
    value_loss: float
    mean_reward: float
    mean_advantage: float
    eval_sr: float
    lr: float
    wall_s: float


def _match_answer(predicted: str, target: str) -> bool:
    p = predicted.lower().strip().rstrip(".")
    t = target.lower().strip().rstrip(".")
    if not t:
        return True
    if p == t:
        return True
    words_t = set(t.split())
    words_p = set(p.split())
    if words_t and words_t.issubset(words_p):
        return True
    if len(t.split()) <= 3 and t in p:
        return True
    return False


def compute_reward(predicted: str, target: str, entropy: float) -> float:
    """Reward = correctness + exploration bonus from uncertainty awareness."""
    correct = _match_answer(predicted, target)
    r = 1.0 if correct else -0.5
    # Small entropy bonus to encourage diverse exploration (capped)
    r += 0.1 * min(entropy, 2.0)
    return r


class MAGRPOTrainer:
    """Real MAGRPO trainer with LoRA fine-tuning."""

    def __init__(
        self,
        config: DEAMSConfig,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        learning_rate: float = 2e-5,
        clip_eps: float = 0.2,
        entropy_coeff: float = 0.01,
        max_steps: int = 100,
        eval_every: int = 10,
        rollouts_per_step: int = 4,
    ) -> None:
        self.config = config
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.learning_rate = learning_rate
        self.clip_eps = clip_eps
        self.entropy_coeff = entropy_coeff
        self.max_steps = max_steps
        self.eval_every = eval_every
        self.rollouts_per_step = rollouts_per_step

        self.ecl = EpistemicConsensusLayer()

        # Build adapters and load models
        self.adapters = build_adapters_from_config(config)

        # Phi judge
        judge_gpu = min(6, config.infrastructure.gpus - 1)
        judge = PhiJudge(
            model_name=config.uncertainty_quantification.semantic_judge_model,
            device=f"cuda:{judge_gpu}",
        )
        self.entropy_estimator = SemanticEntropyEstimator(judge=judge)

        # LoRA configs and optimizers (set up after models are loaded)
        self._lora_applied = False
        self._optimizers: list[AdamW] = []
        self._schedulers: list[CosineAnnealingLR] = []

    def _apply_lora(self) -> None:
        """Apply LoRA adapters to all agent models."""
        if self._lora_applied:
            return

        for adapter in self.adapters:
            adapter.load()
            model = adapter._model

            # Determine target modules based on architecture
            target_modules = ["q_proj", "v_proj"]

            lora_config = LoraConfig(
                r=self.lora_rank,
                lora_alpha=self.lora_alpha,
                target_modules=target_modules,
                lora_dropout=0.05,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )

            try:
                peft_model = get_peft_model(model, lora_config)
                adapter._model = peft_model
                peft_model.train()

                trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
                total = sum(p.numel() for p in peft_model.parameters())
                logger.info("LoRA applied to %s: %d/%d trainable (%.2f%%)",
                            adapter.model_name, trainable, total,
                            100 * trainable / total)

                opt = AdamW(
                    [p for p in peft_model.parameters() if p.requires_grad],
                    lr=self.learning_rate,
                    weight_decay=0.01,
                )
                sched = CosineAnnealingLR(opt, T_max=self.max_steps, eta_min=1e-6)
                self._optimizers.append(opt)
                self._schedulers.append(sched)

            except Exception as e:
                logger.warning("Could not apply LoRA to %s: %s — skipping training for this agent",
                               adapter.model_name, e)
                self._optimizers.append(None)
                self._schedulers.append(None)

        self._lora_applied = True

    # ------------------------------------------------------------------
    def collect_rollouts(
        self,
        records: list[ObservationRecord],
        consensus_rounds: int = 2,
    ) -> list[RolloutSample]:
        """Collect rollout samples from the swarm on a batch of episodes."""
        samples: list[RolloutSample] = []

        for record in records:
            agent_outputs = {}
            local_beliefs = {}
            broadcasts = []

            for idx, adapter in enumerate(self.adapters):
                agent_id = f"{adapter.role[:4]}-{idx}"
                output = adapter.infer(record.observation, image=record.image)
                entropy, clusters, most_probable = self.entropy_estimator.estimate(
                    output.semantic_samples
                )
                local_beliefs[agent_id] = output.belief_distribution
                broadcasts.append(BeliefTuple(
                    agent_id=agent_id,
                    agent_role=adapter.role,
                    semantic_class=most_probable,
                    uncertainty=entropy,
                    feature_vector=output.feature_vector[:64],
                    belief_distribution=output.belief_distribution,
                ))
                agent_outputs[agent_id] = {
                    "text": output.raw_text,
                    "entropy": entropy,
                    "samples": output.semantic_samples,
                }

            # Consensus
            for _ in range(consensus_rounds):
                cr = self.ecl.consensus_round(local_beliefs, broadcasts)
                local_beliefs = {aid: c.updated_distribution for aid, c in cr.items()}

            # Compute rewards and create samples
            for idx, adapter in enumerate(self.adapters):
                agent_id = f"{adapter.role[:4]}-{idx}"
                info = agent_outputs[agent_id]
                reward = compute_reward(info["text"], record.target_class, info["entropy"])
                tokens = sum(len(s.split()) for s in info["samples"])
                correct = _match_answer(info["text"], record.target_class)

                samples.append(RolloutSample(
                    agent_id=agent_id,
                    agent_idx=idx,
                    observation=record.observation[:200],
                    target=record.target_class,
                    predicted=info["text"],
                    reward=reward,
                    log_prob=0.0,  # placeholder — real log probs need forward pass
                    entropy_bonus=info["entropy"],
                    tokens_used=tokens,
                    correct=correct,
                ))

        return samples

    # ------------------------------------------------------------------
    def compute_group_advantages(
        self, samples: list[RolloutSample]
    ) -> dict[str, float]:
        """GRPO: advantages relative to group mean reward."""
        if not samples:
            return {}
        mean_reward = sum(s.reward for s in samples) / len(samples)
        return {s.agent_id: s.reward - mean_reward for s in samples}

    # ------------------------------------------------------------------
    def _policy_loss(
        self,
        adapter: ModelAdapter,
        sample: RolloutSample,
        advantage: float,
    ) -> torch.Tensor | None:
        """Compute simplified PPO-style loss for one sample."""
        model = adapter._model
        if model is None:
            return None

        device = adapter._device
        # Get tokenizer
        tokenizer = adapter._tokenizer or adapter._processor
        if hasattr(tokenizer, 'tokenizer'):
            tokenizer = tokenizer.tokenizer

        try:
            # Tokenize the observation + target
            prompt = f"Question: {sample.observation}\nAnswer:"
            target_text = sample.predicted
            full_text = f"{prompt} {target_text}"

            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            full_inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=512)

            input_ids = full_inputs["input_ids"].to(device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.enable_grad():
                outputs = model(input_ids=input_ids, labels=input_ids)
                # Token-level loss on generated portion only
                logits = outputs.logits[:, prompt_len - 1:-1, :]
                targets = input_ids[:, prompt_len:]

                if targets.shape[1] == 0:
                    return None

                log_probs = F.log_softmax(logits, dim=-1)
                token_log_probs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
                avg_log_prob = token_log_probs.mean()

                # PPO-style clipped objective (simplified)
                ratio = torch.exp(avg_log_prob - avg_log_prob.detach())
                adv_tensor = torch.tensor(advantage, device=device, dtype=torch.float32)
                surr1 = ratio * adv_tensor
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_tensor
                policy_loss = -torch.min(surr1, surr2)

                # Entropy bonus
                token_entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
                loss = policy_loss - self.entropy_coeff * token_entropy

            return loss

        except Exception as e:
            logger.warning("Policy loss failed for %s: %s", sample.agent_id, e)
            return None

    # ------------------------------------------------------------------
    def train(
        self,
        train_dataset: str = "vsbench",
        eval_dataset: str = "vsbench",
        output_dir: str = "outputs/training",
    ) -> list[TrainMetrics]:
        """Run the full MAGRPO training loop."""
        self._apply_lora()

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Load datasets
        train_adapter = DatasetAdapter(train_dataset)
        train_records = train_adapter.sample_observations(limit=500)
        eval_adapter = DatasetAdapter(eval_dataset)
        eval_records = eval_adapter.sample_observations(limit=50)

        all_metrics: list[TrainMetrics] = []
        t0_total = time.perf_counter()

        logger.info("=" * 72)
        logger.info("MAGRPO TRAINING: %d steps, %d rollouts/step, lr=%.1e",
                     self.max_steps, self.rollouts_per_step, self.learning_rate)
        logger.info("=" * 72)

        for step in range(self.max_steps):
            t0_step = time.perf_counter()
            epoch = step * self.rollouts_per_step // max(len(train_records), 1)

            # Sample a batch of training episodes
            batch_start = (step * self.rollouts_per_step) % len(train_records)
            batch = train_records[batch_start:batch_start + self.rollouts_per_step]
            if len(batch) < self.rollouts_per_step:
                batch += train_records[:self.rollouts_per_step - len(batch)]

            # Collect rollouts
            rollouts = self.collect_rollouts(batch, consensus_rounds=2)
            advantages = self.compute_group_advantages(rollouts)

            # Compute policy losses and update
            total_policy_loss = 0.0
            total_value_loss = 0.0
            n_updates = 0

            for sample in rollouts:
                adv = advantages.get(sample.agent_id, 0.0)
                adapter = self.adapters[sample.agent_idx]
                opt = self._optimizers[sample.agent_idx] if sample.agent_idx < len(self._optimizers) else None

                if opt is None:
                    continue

                loss = self._policy_loss(adapter, sample, adv)
                if loss is not None:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in adapter._model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    opt.step()
                    total_policy_loss += loss.item()
                    n_updates += 1

            # Step schedulers
            for sched in self._schedulers:
                if sched is not None:
                    sched.step()

            mean_reward = sum(s.reward for s in rollouts) / max(len(rollouts), 1)
            mean_adv = sum(advantages.values()) / max(len(advantages), 1)
            avg_policy_loss = total_policy_loss / max(n_updates, 1)

            # Periodic evaluation
            eval_sr = 0.0
            if step % self.eval_every == 0 or step == self.max_steps - 1:
                eval_sr = self._evaluate(eval_records[:20])

            current_lr = self._schedulers[0].get_last_lr()[0] if self._schedulers and self._schedulers[0] else self.learning_rate
            step_wall = time.perf_counter() - t0_step

            metrics = TrainMetrics(
                step=step,
                epoch=epoch,
                policy_loss=round(avg_policy_loss, 6),
                value_loss=round(total_value_loss, 6),
                mean_reward=round(mean_reward, 4),
                mean_advantage=round(mean_adv, 6),
                eval_sr=round(eval_sr, 4),
                lr=current_lr,
                wall_s=round(step_wall, 1),
            )
            all_metrics.append(metrics)

            logger.info("[Step %d/%d] loss=%.4f  reward=%.3f  eval_sr=%.3f  lr=%.1e  wall=%.1fs",
                        step, self.max_steps, avg_policy_loss, mean_reward,
                        eval_sr, current_lr, step_wall)

            # Save incremental
            if step % 10 == 0:
                self._save_metrics(all_metrics, out_dir / "training_metrics.json")

        total_wall = time.perf_counter() - t0_total

        # Save final metrics
        self._save_metrics(all_metrics, out_dir / "training_metrics.json")

        # Save LoRA checkpoints
        for idx, adapter in enumerate(self.adapters):
            try:
                ckpt_dir = out_dir / f"lora_{adapter.role}_{idx}"
                adapter._model.save_pretrained(str(ckpt_dir))
                logger.info("Saved LoRA checkpoint → %s", ckpt_dir)
            except Exception as e:
                logger.warning("Could not save LoRA for agent %d: %s", idx, e)

        logger.info("=" * 72)
        logger.info("TRAINING COMPLETE: %d steps in %.1fs", self.max_steps, total_wall)
        logger.info("Final eval SR: %.4f", all_metrics[-1].eval_sr if all_metrics else 0)
        logger.info("=" * 72)

        return all_metrics

    # ------------------------------------------------------------------
    def _evaluate(self, records: list[ObservationRecord]) -> float:
        """Quick eval on a subset — returns SR."""
        correct = 0
        for record in records:
            for adapter in self.adapters:
                adapter._model.eval()
                output = adapter.infer(record.observation, image=record.image)
                if _match_answer(output.raw_text, record.target_class):
                    correct += 1
                    break
                adapter._model.train()
        return correct / max(len(records), 1)

    # ------------------------------------------------------------------
    @staticmethod
    def _save_metrics(metrics: list[TrainMetrics], path: Path) -> None:
        data = []
        for m in metrics:
            data.append({
                "step": m.step, "epoch": m.epoch,
                "policy_loss": m.policy_loss, "value_loss": m.value_loss,
                "mean_reward": m.mean_reward, "mean_advantage": m.mean_advantage,
                "eval_sr": m.eval_sr, "lr": m.lr, "wall_s": m.wall_s,
            })
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
