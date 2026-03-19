"""Publication-ready dataset loaders for real multimodal benchmarks.

Benchmarks:
  MMMU      — MMMU/MMMU (multi-discipline multiple-choice)
  MathVista — AI4Math/MathVista (math visual reasoning, free-form + MC)
  MMStar    — Lin-Chen/MMStar (comprehensive multimodal, MC)

All loaders return ObservationRecord with real images, questions, and
ground-truth answers suitable for automated accuracy evaluation.
"""

from __future__ import annotations

import ast
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

HF_TOKEN = os.environ.get("HF_TOKEN", "")


@dataclass(slots=True)
class ObservationRecord:
    dataset_name: str
    episode_id: str
    observation: str        # text prompt / question
    target_class: str       # ground-truth answer / label
    image: Image.Image | None
    metadata: dict


# ── MMMU ─────────────────────────────────────────────────────────────

MMMU_SUBJECTS = [
    "Accounting", "Art", "Biology", "Chemistry", "Computer_Science",
    "Economics", "Electronics", "Finance", "Geography", "History",
    "Math", "Mechanical_Engineering", "Physics", "Psychology",
]


class MMMULoader:
    """Load MMMU multi-discipline multimodal QA (validation split)."""

    HF_REPO = "MMMU/MMMU"

    def __init__(self, split: str = "validation", cache_dir: str | None = None) -> None:
        self.split = split
        self.cache_dir = cache_dir

    def load(self, limit: int = 500) -> list[ObservationRecord]:
        from datasets import load_dataset, concatenate_datasets

        logger.info("Loading MMMU from %s (%d subjects)…", self.HF_REPO, len(MMMU_SUBJECTS))
        parts = []
        for subj in MMMU_SUBJECTS:
            try:
                ds = load_dataset(
                    self.HF_REPO, subj, split=self.split,
                    cache_dir=self.cache_dir, token=HF_TOKEN,
                )
                parts.append(ds)
            except Exception as e:
                logger.warning("MMMU subject %s failed: %s", subj, e)
        if not parts:
            raise RuntimeError("Could not load any MMMU subjects")

        combined = concatenate_datasets(parts)
        combined = combined.shuffle(seed=42)

        records: list[ObservationRecord] = []
        option_letters = "ABCDEFGHIJ"

        for idx, row in enumerate(combined):
            if idx >= limit:
                break

            question = str(row.get("question", ""))
            options_raw = row.get("options", [])
            answer_letter = str(row.get("answer", "")).strip()

            # MMMU stores options as a stringified Python list, e.g. "['opt1', 'opt2']"
            # We must parse it properly.
            options: list[str] = []
            if isinstance(options_raw, str):
                try:
                    parsed = ast.literal_eval(options_raw)
                    if isinstance(parsed, list):
                        options = [str(o) for o in parsed]
                    else:
                        options = [str(options_raw)]
                except (ValueError, SyntaxError):
                    # Fall back: try splitting on common delimiters
                    options = [s.strip().strip("'\"") for s in options_raw.strip("[]").split(",") if s.strip()]
            elif isinstance(options_raw, list):
                options = [str(o) for o in options_raw]

            # Build MC prompt
            if options:
                option_lines = []
                for j, opt in enumerate(options):
                    if j < len(option_letters):
                        option_lines.append(f"{option_letters[j]}. {opt}")
                question = question + "\n\nOptions:\n" + "\n".join(option_lines)
                question += "\n\nAnswer with just the letter (A, B, C, D, etc.)."

            # Resolve answer text
            if answer_letter in option_letters and options:
                aidx = option_letters.index(answer_letter)
                answer_text = answer_letter  # We match on the letter
            else:
                answer_text = answer_letter

            # Get image
            image = None
            for img_key in ["image_1", "image_2", "image_3", "image_4"]:
                img = row.get(img_key)
                if img is not None and isinstance(img, Image.Image):
                    image = img
                    break

            records.append(ObservationRecord(
                dataset_name="MMMU",
                episode_id=f"mmmu-{idx}",
                observation=question,
                target_class=answer_text,
                image=image,
                metadata={
                    "subject": row.get("subfield", ""),
                    "difficulty": row.get("topic_difficulty", ""),
                    "question_type": row.get("question_type", ""),
                    "options": options,
                },
            ))

        logger.info("MMMU: loaded %d records from %d subjects", len(records), len(parts))
        return records


# ── MathVista ────────────────────────────────────────────────────────

class MathVistaLoader:
    """Load MathVista testmini split (math visual reasoning)."""

    HF_REPO = "AI4Math/MathVista"

    def __init__(self, split: str = "testmini", cache_dir: str | None = None) -> None:
        self.split = split
        self.cache_dir = cache_dir

    def load(self, limit: int = 500) -> list[ObservationRecord]:
        from datasets import load_dataset

        logger.info("Loading MathVista from %s (split=%s)…", self.HF_REPO, self.split)
        ds = load_dataset(
            self.HF_REPO, split=self.split,
            cache_dir=self.cache_dir, token=HF_TOKEN,
        )

        records: list[ObservationRecord] = []
        for idx, row in enumerate(ds):
            if idx >= limit:
                break

            # Use the 'query' field which includes hints, or fall back to 'question'
            question = str(row.get("query", row.get("question", "")))
            answer = str(row.get("answer", ""))
            choices = row.get("choices")

            # If MC, format options and convert target to letter
            # But only add options if the query doesn't already contain them
            if choices and isinstance(choices, list):
                option_letters = "ABCDEFGH"
                target_letter = None
                for j, ch in enumerate(choices):
                    if j < len(option_letters):
                        if str(ch).strip().lower() == answer.strip().lower():
                            target_letter = option_letters[j]

                # Only append formatted options if the query doesn't already have "Choices:" or "(A)"
                query_lower = question.lower()
                already_has_choices = "choices:" in query_lower or "(a)" in query_lower or "options:" in query_lower
                if not already_has_choices:
                    option_lines = []
                    for j, ch in enumerate(choices):
                        if j < len(option_letters):
                            option_lines.append(f"{option_letters[j]}. {ch}")
                    question += "\n\nOptions:\n" + "\n".join(option_lines)

                question += "\n\nAnswer with just the letter."
                # Use the letter as target if we found it
                if target_letter:
                    answer = target_letter

            # Image
            image = row.get("decoded_image")
            if image is not None and not isinstance(image, Image.Image):
                image = None

            records.append(ObservationRecord(
                dataset_name="MathVista",
                episode_id=f"mathvista-{idx}",
                observation=question,
                target_class=answer,
                image=image,
                metadata={
                    "question_type": row.get("question_type", ""),
                    "answer_type": row.get("answer_type", ""),
                    "category": row.get("metadata", {}).get("category", "") if isinstance(row.get("metadata"), dict) else "",
                    "precision": row.get("precision"),
                },
            ))

        logger.info("MathVista: loaded %d records", len(records))
        return records


# ── MMStar ───────────────────────────────────────────────────────────

class MMStarLoader:
    """Load MMStar multimodal benchmark (val split)."""

    HF_REPO = "Lin-Chen/MMStar"

    def __init__(self, split: str = "val", cache_dir: str | None = None) -> None:
        self.split = split
        self.cache_dir = cache_dir

    def load(self, limit: int = 500) -> list[ObservationRecord]:
        from datasets import load_dataset

        logger.info("Loading MMStar from %s (split=%s)…", self.HF_REPO, self.split)
        ds = load_dataset(
            self.HF_REPO, split=self.split,
            cache_dir=self.cache_dir, token=HF_TOKEN,
        )

        records: list[ObservationRecord] = []
        for idx, row in enumerate(ds):
            if idx >= limit:
                break

            # MMStar question already includes "Options: A: ... B: ..."
            question = str(row.get("question", ""))
            if "Options:" not in question and "A:" not in question:
                question += "\n\nAnswer with just the letter (A, B, C, D)."
            else:
                question += "\n\nAnswer with just the letter."

            answer = str(row.get("answer", "")).strip()

            image = row.get("image")
            if image is not None and not isinstance(image, Image.Image):
                image = None

            records.append(ObservationRecord(
                dataset_name="MMStar",
                episode_id=f"mmstar-{idx}",
                observation=question,
                target_class=answer,
                image=image,
                metadata={
                    "category": row.get("category", ""),
                    "l2_category": row.get("l2_category", ""),
                },
            ))

        logger.info("MMStar: loaded %d records", len(records))
        return records


# ── Unified registry ─────────────────────────────────────────────────

DATASET_LOADERS = {
    "MMMU": MMMULoader,
    "MathVista": MathVistaLoader,
    "MMStar": MMStarLoader,
}

DATASET_NAMES = list(DATASET_LOADERS.keys())


class DatasetAdapter:
    """Unified adapter for all benchmarks."""

    def __init__(self, dataset_name: str, cache_dir: str | None = None) -> None:
        if dataset_name not in DATASET_LOADERS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {DATASET_NAMES}")
        self.dataset_name = dataset_name
        self.loader = DATASET_LOADERS[dataset_name](cache_dir=cache_dir)

    def sample_observations(self, limit: int = 500) -> list[ObservationRecord]:
        return self.loader.load(limit=limit)
