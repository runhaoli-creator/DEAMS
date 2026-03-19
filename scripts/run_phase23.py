#!/usr/bin/env python3
"""DEAMS Phase 2+3: Multi-agent methods + ablations.

Assumes Phase 1 baselines are already on disk.
Loads all 3 VLMs (GPUs 0,2,4) + Phi judge (GPU 6) simultaneously.
Also runs CoT + Self-Consistency (on Qwen, GPU 1) in parallel using threads.

Methods:
  Phase 2a: Majority-Vote (3 agents)
  Phase 2b: DEAMS with semantic entropy + ECL consensus (2 rounds)
  Phase 3:  Ablations — R0, R1, R3, naive entropy, 2-agent swarm
  Bonus:    CoT + SC on Qwen (parallel thread, GPU 1)
"""
from __future__ import annotations

import argparse, gc, json, logging, math, os, re, sys, time, threading
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_TOKEN", os.environ.get("HF_TOKEN", ""))

Path("outputs/publication").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler("outputs/publication/phase23.log", mode="a")],
)
logger = logging.getLogger("deams.phase23")

# ── Config ───────────────────────────────────────────────────────────
MAX_NEW_TOKENS = 1024

MODELS = [
    {"name": "Qwen/Qwen2.5-VL-7B-Instruct",       "gpu": 0, "role": "perception"},
    {"name": "OpenGVLab/InternVL3-8B",              "gpu": 2, "role": "reasoning"},
    {"name": "HuggingFaceM4/Idefics3-8B-Llama3",   "gpu": 4, "role": "verification"},
]
JUDGE_GPU = 6
COT_SC_GPU = 1  # Separate GPU for CoT/SC baseline to run in parallel

DATASET_NAMES = ["MMMU", "MathVista", "MMStar"]

# ═════════════════════════════════════════════════════════════════════
#  Answer matching (same as run_pub_parallel.py)
# ═════════════════════════════════════════════════════════════════════
_RE_LETTER_ANSWER = re.compile(r"(?:(?:the\s+)?answer\s+is\s*[:.]?\s*)[\(\[]*([A-J])[\)\]]*", re.IGNORECASE)
_RE_PAREN_LETTER = re.compile(r"[\(\[]([A-J])[\)\]]", re.IGNORECASE)
_RE_LETTER_DOT = re.compile(r"\b([A-J])\s*\.", re.IGNORECASE)
_RE_STANDALONE_LETTER = re.compile(r"(?:^|\s)([A-J])(?:\s|$|[.,;:\)])", re.IGNORECASE)
_RE_BOLD_LETTER = re.compile(r"\*\*([A-J])\*\*", re.IGNORECASE)
_RE_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")

def _extract_mc_letter(text: str) -> str | None:
    m = _RE_LETTER_ANSWER.search(text)
    if m: return m.group(1).upper()
    m = _RE_BOLD_LETTER.search(text)
    if m: return m.group(1).upper()
    matches = _RE_PAREN_LETTER.findall(text)
    if matches: return matches[-1].upper()
    m = _RE_LETTER_DOT.search(text)
    if m: return m.group(1).upper()
    last_chunk = text[-100:] if len(text) > 100 else text
    m = _RE_STANDALONE_LETTER.search(last_chunk)
    if m: return m.group(1).upper()
    stripped = text.strip()
    if len(stripped) <= 5:
        for ch in stripped:
            if ch.upper() in "ABCDEFGHIJ": return ch.upper()
    return None

def _extract_number(text: str) -> float | None:
    t = text.replace(",", "").replace("$", "").replace("%", "")
    lower = t.lower()
    for marker in ["answer is", "answer:", "therefore", "= ", "equals "]:
        idx = lower.rfind(marker)
        if idx >= 0:
            nums = _RE_NUMBER.findall(t[idx + len(marker):])
            if nums: return float(nums[0])
    nums = _RE_NUMBER.findall(t)
    if nums: return float(nums[-1])
    return None

def match_answer(predicted: str, target: str, answer_type: str = "") -> bool:
    p = predicted.strip(); t = target.strip()
    if not t: return True
    p_lower, t_lower = p.lower(), t.lower()
    if len(t) == 1 and t.upper() in "ABCDEFGHIJ":
        extracted = _extract_mc_letter(p)
        if extracted and extracted == t.upper(): return True
        for ch in p_lower:
            if ch.isalpha():
                if ch == t_lower: return True
                break
        return False
    if answer_type in ("float", "integer"):
        p_num, t_num = _extract_number(p), _extract_number(t)
        if p_num is not None and t_num is not None:
            if t_num == 0: return abs(p_num) < 0.01
            abs_tol = 0.01 if answer_type == "float" else 0.5
            rel_diff = abs(p_num - t_num) / max(abs(t_num), 1e-9)
            if abs(p_num - t_num) <= abs_tol or rel_diff <= 0.05: return True
            if abs(p_num / 100.0 - t_num) <= 0.01 or abs(p_num - t_num * 100.0) <= 0.5: return True
        if t_lower in p_lower: return True
        return False
    clean_p = p_lower
    for prefix in ["the answer is", "answer:", "answer is", "the correct answer is", "therefore,", "so,", "thus,"]:
        idx = clean_p.rfind(prefix)
        if idx >= 0: clean_p = clean_p[idx + len(prefix):].strip()
    clean_p = clean_p.strip().rstrip(".,;:")
    t_clean = t_lower.strip().rstrip(".,;:")
    if clean_p == t_clean: return True
    if t_clean in clean_p: return True
    if len(t_clean.split()) == 1 and clean_p.startswith(t_clean): return True
    try:
        pn = float(clean_p.replace(",","").replace("%",""))
        tn = float(t_clean.replace(",","").replace("%",""))
        if abs(pn - tn) < max(abs(tn)*0.05, 0.5): return True
    except: pass
    return False

def _extract_final_answer(text: str) -> str:
    m = re.search(r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:.]?\s*(.+?)(?:\.|$)", text, re.IGNORECASE)
    if m: return m.group(1).strip()
    tl = text.lower()
    for marker in ["answer:", "final answer:", "therefore,", "so the answer is", "thus,"]:
        idx = tl.rfind(marker)
        if idx >= 0: return text[idx + len(marker):].strip().split("\n")[0].strip()
    sentences = text.strip().split(".")
    return sentences[-1].strip() if sentences else text.strip()

# ═════════════════════════════════════════════════════════════════════
#  Save / Load
# ═════════════════════════════════════════════════════════════════════
def save_results(results: list[dict], path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
    n = len(results)
    n_correct = sum(r["correct"] for r in results)
    sr = n_correct / max(n, 1)
    total_wall = sum(r.get("wall_s", 0) for r in results)
    summary = {
        "method": results[0]["method"] if results else "",
        "dataset": str(path.parent.name),
        "n_episodes": n, "n_correct": n_correct,
        "accuracy": round(sr, 4),
        "total_wall_s": round(total_wall, 1),
        "avg_wall_s": round(total_wall / max(n, 1), 2),
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    logger.info("Saved %s on %s: acc=%.4f (%d/%d)", summary["method"], summary["dataset"], sr, n_correct, n)
    return summary

def load_existing(path: Path) -> dict | None:
    sp = path.with_suffix(".json")
    if sp.exists():
        try:
            s = json.loads(sp.read_text())
            if s.get("n_episodes", 0) > 0:
                logger.info("SKIP (cached): %s/%s — acc=%.4f (%d eps)", s.get("dataset","?"), s.get("method","?"), s["accuracy"], s["n_episodes"])
                return s
        except Exception: pass
    return None


# ═════════════════════════════════════════════════════════════════════
#  Naive entropy baseline
# ═════════════════════════════════════════════════════════════════════
class NaiveEntropy:
    def estimate(self, samples):
        counts = Counter(s.strip().lower() for s in samples)
        total = sum(counts.values())
        ent = -sum((c/total) * math.log(c/total) for c in counts.values() if c > 0)
        most = counts.most_common(1)[0][0] if counts else ""
        clusters = [type('C', (), {"label": k, "count": v, "probability": v/total})() for k, v in counts.items()]
        return ent, clusters, most


# ═════════════════════════════════════════════════════════════════════
#  Multi-agent methods
# ═════════════════════════════════════════════════════════════════════

def _normalise_answer(text: str, is_mc: bool, answer_type: str = "") -> str:
    """Extract a clean, normalised answer from verbose model output."""
    if is_mc:
        letter = _extract_mc_letter(text)
        return letter.upper() if letter else text.strip()[:1].upper()
    if answer_type in ("float", "integer"):
        num = _extract_number(text)
        if num is not None and math.isfinite(num):
            # Round integers, keep 2 decimals for floats
            if answer_type == "integer":
                return str(int(round(num)))
            return f"{num:.4g}"
        # Fallback: try to extract final answer text
    ans = _extract_final_answer(text) if len(text) > 50 else text.strip()
    return ans.lower().strip().rstrip(".,;:")[:80]


def run_majority_vote(adapters, records):
    results = []
    for i, rec in enumerate(records):
        t0 = time.perf_counter()
        is_mc = len(rec.target_class.strip()) == 1 and rec.target_class.strip().upper() in "ABCDEFGHIJ"
        answer_type = rec.metadata.get("answer_type", "")
        votes = Counter()
        raw_answers = []
        for adapter in adapters:
            out = adapter.infer(rec.observation, image=rec.image)
            norm = _normalise_answer(out.raw_text, is_mc, answer_type)
            votes[norm] += 1
            raw_answers.append(norm)
        majority = votes.most_common(1)[0][0] if votes else ""
        wall = time.perf_counter() - t0
        correct = match_answer(majority, rec.target_class, answer_type)
        results.append({"episode_id": rec.episode_id, "method": "Majority-Vote",
                        "prediction": majority, "target": rec.target_class,
                        "correct": correct, "n_agents": len(adapters),
                        "agent_votes": raw_answers, "wall_s": round(wall, 2)})
        if (i+1) % 50 == 0:
            sr = sum(r["correct"] for r in results) / len(results)
            logger.info("  [MajVote] %d/%d  SR=%.3f", i+1, len(records), sr)
    return results


def run_deams(adapters, records, entropy_estimator, consensus_rounds=2, tag="DEAMS"):
    from deams.consensus.ecl import EpistemicConsensusLayer
    from deams.types import BeliefTuple
    ecl = EpistemicConsensusLayer()
    results = []
    for i, rec in enumerate(records):
        t0 = time.perf_counter()
        is_mc = len(rec.target_class.strip()) == 1 and rec.target_class.strip().upper() in "ABCDEFGHIJ"
        answer_type = rec.metadata.get("answer_type", "")
        agent_outputs = {}; local_beliefs = {}; broadcasts = []

        for idx, adapter in enumerate(adapters):
            agent_id = f"{adapter.role[:4]}-{idx}"
            output = adapter.infer(rec.observation, image=rec.image)

            # ── CRITICAL FIX: Normalise ALL samples BEFORE entropy/belief ──
            normalised_samples = [_normalise_answer(s, is_mc, answer_type) for s in output.semantic_samples]

            # Build belief distribution from normalised samples
            counts = Counter(normalised_samples)
            total_c = sum(counts.values())
            belief_dist = {k: v / total_c for k, v in counts.items()} if total_c > 0 else {"unknown": 1.0}

            # Compute entropy on normalised samples
            if is_mc:
                # For MC: direct entropy on letter counts — fast, accurate, no Phi judge needed
                ent = -sum(p * math.log(p) for p in belief_dist.values() if p > 0)
                most = max(belief_dist, key=belief_dist.get)
            else:
                # For free-form / numeric: use semantic entropy estimator on normalised samples
                ent, clusters, most = entropy_estimator.estimate(normalised_samples)
                # Re-derive belief from clusters if available
                if clusters:
                    total_cl = sum(c.count for c in clusters)
                    if total_cl > 0:
                        belief_dist = {c.label: c.count / total_cl for c in clusters}

            local_beliefs[agent_id] = belief_dist
            broadcasts.append(BeliefTuple(
                agent_id=agent_id, agent_role=adapter.role,
                semantic_class=most, uncertainty=ent,
                feature_vector=output.feature_vector[:64],
                belief_distribution=belief_dist,
            ))
            agent_outputs[agent_id] = {"text": output.raw_text, "entropy": ent, "most": most}

        # ECL consensus rounds
        for _ in range(consensus_rounds):
            cr = ecl.consensus_round(local_beliefs, broadcasts)
            local_beliefs = {aid: c.updated_distribution for aid, c in cr.items()}

        # Final answer: aggregate all post-consensus distributions (soft vote)
        agg_dist: dict[str, float] = {}
        for aid, dist in local_beliefs.items():
            for cls, prob in dist.items():
                agg_dist[cls] = agg_dist.get(cls, 0.0) + prob
        majority = max(agg_dist, key=agg_dist.get) if agg_dist else ""

        wall = time.perf_counter() - t0
        correct = match_answer(majority, rec.target_class, answer_type)
        results.append({
            "episode_id": rec.episode_id, "method": tag,
            "prediction": majority, "target": rec.target_class,
            "correct": correct, "n_agents": len(adapters),
            "consensus_rounds": consensus_rounds,
            "agent_answers": {a: o["most"] for a, o in agent_outputs.items()},
            "agent_entropies": {a: round(o["entropy"], 4) for a, o in agent_outputs.items()},
            "wall_s": round(wall, 2),
        })
        if (i+1) % 25 == 0:
            sr = sum(r["correct"] for r in results) / len(results)
            logger.info("  [%s] %d/%d  SR=%.3f", tag, i+1, len(records), sr)
    return results


# ═════════════════════════════════════════════════════════════════════
#  CoT + SC baseline (runs in separate thread on separate GPU)
# ═════════════════════════════════════════════════════════════════════

def run_cot_sc_thread(all_records: dict, out: Path, hf_token: str, gpu: int):
    """Run CoT + Self-Consistency on Qwen on a separate GPU. Called from a thread."""
    os.environ["HF_TOKEN"] = hf_token
    from deams.models.adapters_real import ModelAdapter

    cot_summaries = []
    sc_summaries = []

    # --- CoT (greedy, num_samples=1) ---
    logger.info("[CoT/SC thread] Loading Qwen on GPU %d for CoT…", gpu)
    adapter = ModelAdapter(
        model_name="Qwen/Qwen2.5-VL-7B-Instruct", role="perception",
        quantization="bf16", target_gpu=gpu, num_samples=1,
        temperature=0.7, top_p=0.9, max_new_tokens=MAX_NEW_TOKENS,
    )
    adapter.load()

    cot_prefix = ("Let's think step by step. First, carefully analyze the image and question. "
                   "Then reason through the problem systematically. "
                   "Finally, state your final answer clearly, e.g. 'The answer is X'.\n\n")

    for ds_name, records in all_records.items():
        # CoT
        existing = load_existing(out / ds_name / "CoT.results")
        if existing:
            cot_summaries.append(existing); continue

        logger.info("[CoT] Running on %s (%d eps)…", ds_name, len(records))
        results = []
        for i, rec in enumerate(records):
            t0 = time.perf_counter()
            raw_out = adapter.infer(cot_prefix + rec.observation, image=rec.image)
            wall = time.perf_counter() - t0
            raw = raw_out.raw_text
            answer_type = rec.metadata.get("answer_type", "")
            is_mc_cot = len(rec.target_class.strip()) == 1 and rec.target_class.strip().upper() in "ABCDEFGHIJ"
            answer = _normalise_answer(raw, is_mc_cot, answer_type)
            correct = match_answer(answer, rec.target_class, answer_type)
            results.append({"episode_id": rec.episode_id, "method": "CoT",
                            "prediction": answer, "full_response": raw[:500],
                            "target": rec.target_class, "correct": correct, "wall_s": round(wall, 2)})
            if (i+1) % 50 == 0:
                sr = sum(r["correct"] for r in results) / len(results)
                logger.info("  [CoT] %s %d/%d  SR=%.3f", ds_name, i+1, len(records), sr)
        cot_summaries.append(save_results(results, out / ds_name / "CoT.results"))

    # --- Self-Consistency (K=5) ---
    del adapter._model; adapter._model = None
    gc.collect(); torch.cuda.empty_cache()

    logger.info("[CoT/SC thread] Reloading Qwen on GPU %d for SC(K=5)…", gpu)
    adapter_sc = ModelAdapter(
        model_name="Qwen/Qwen2.5-VL-7B-Instruct", role="perception",
        quantization="bf16", target_gpu=gpu, num_samples=5,
        temperature=0.7, top_p=0.9, max_new_tokens=MAX_NEW_TOKENS,
    )
    adapter_sc.load()

    for ds_name, records in all_records.items():
        existing = load_existing(out / ds_name / "Self-Consistency.results")
        if existing:
            sc_summaries.append(existing); continue

        logger.info("[SC] Running on %s (%d eps)…", ds_name, len(records))
        results = []
        for i, rec in enumerate(records):
            t0 = time.perf_counter()
            out_sc = adapter_sc.infer(rec.observation, image=rec.image)
            samples = out_sc.semantic_samples[:5]
            is_mc = len(rec.target_class.strip()) == 1 and rec.target_class.strip().upper() in "ABCDEFGHIJ"
            answer_type = rec.metadata.get("answer_type", "")
            votes = Counter()
            for s in samples:
                norm = _normalise_answer(s, is_mc, answer_type)
                votes[norm] += 1
            majority = votes.most_common(1)[0][0] if votes else ""
            wall = time.perf_counter() - t0
            correct = match_answer(majority, rec.target_class, rec.metadata.get("answer_type", ""))
            results.append({"episode_id": rec.episode_id, "method": "Self-Consistency(K=5)",
                            "prediction": majority, "target": rec.target_class,
                            "correct": correct, "n_samples": len(samples), "wall_s": round(wall, 2)})
            if (i+1) % 50 == 0:
                sr = sum(r["correct"] for r in results) / len(results)
                logger.info("  [SC-K5] %s %d/%d  SR=%.3f", ds_name, i+1, len(records), sr)
        sc_summaries.append(save_results(results, out / ds_name / "Self-Consistency.results"))

    del adapter_sc._model; adapter_sc._model = None
    gc.collect(); torch.cuda.empty_cache()

    logger.info("[CoT/SC thread] DONE — %d CoT + %d SC summaries", len(cot_summaries), len(sc_summaries))
    return cot_summaries, sc_summaries


# ═════════════════════════════════════════════════════════════════════
#  LaTeX
# ═════════════════════════════════════════════════════════════════════

def generate_latex_table(all_summaries, output_path):
    datasets = sorted(set(s["dataset"] for s in all_summaries))
    methods = list(dict.fromkeys(s["method"] for s in all_summaries))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Main results on multimodal reasoning benchmarks. Accuracy (\%) is reported.}",
             r"\label{tab:main_results}",
             r"\begin{tabular}{l" + "c"*len(datasets) + "c}", r"\toprule"]
    lines.append(r"\textbf{Method} & " + " & ".join(r"\textbf{"+d+"}" for d in datasets) + r" & \textbf{Avg} \\")
    lines.append(r"\midrule")
    best = {}
    for ds in datasets:
        best[ds] = max((s["accuracy"] for s in all_summaries if s["dataset"] == ds), default=0)
    for method in methods:
        vals = []
        for ds in datasets:
            match = [s for s in all_summaries if s["method"] == method and s["dataset"] == ds]
            vals.append(match[0]["accuracy"]*100 if match else 0)
        avg = sum(vals)/len(vals) if vals else 0
        row = method.replace("_", r"\_")
        for ds, v in zip(datasets, vals):
            cell = f"{v:.1f}"
            if abs(v - best[ds]*100) < 0.05: cell = r"\textbf{" + cell + "}"
            row += f" & {cell}"
        row += f" & {avg:.1f}" + r" \\"
        lines.append(row)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    logger.info("LaTeX → %s", output_path)

def generate_ablation_latex(all_summaries, output_path):
    datasets = sorted(set(s["dataset"] for s in all_summaries))
    methods = list(dict.fromkeys(s["method"] for s in all_summaries))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Ablation study. Accuracy (\%) across benchmarks.}",
             r"\label{tab:ablation}",
             r"\begin{tabular}{l" + "c"*len(datasets) + "c}", r"\toprule"]
    lines.append(r"\textbf{Variant} & " + " & ".join(r"\textbf{"+d+"}" for d in datasets) + r" & \textbf{Avg} \\")
    lines.append(r"\midrule")
    for method in methods:
        vals = []
        for ds in datasets:
            match = [s for s in all_summaries if s["method"] == method and s["dataset"] == ds]
            vals.append(match[0]["accuracy"]*100 if match else 0)
        avg = sum(vals)/len(vals) if vals else 0
        row = method.replace("_", r"\_")
        for v in vals: row += f" & {v:.1f}"
        row += f" & {avg:.1f}" + r" \\"
        lines.append(row)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    logger.info("Ablation LaTeX → %s", output_path)


# ═════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--output-dir", default="outputs/publication")
    args = parser.parse_args()

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    logger.info("=" * 80)
    logger.info("DEAMS PHASE 2+3: MULTI-AGENT + ABLATIONS")
    logger.info("Episodes: %d | Output: %s", args.episodes, out)
    logger.info("=" * 80)

    # ── Load datasets ────────────────────────────────────────────────
    from deams.data.loaders_pub import DatasetAdapter
    all_records = {}
    for ds in DATASET_NAMES:
        adapter = DatasetAdapter(ds)
        all_records[ds] = adapter.sample_observations(limit=args.episodes)
        logger.info("  %s: %d records", ds, len(all_records[ds]))

    # ── Collect existing baselines ───────────────────────────────────
    all_summaries: list[dict] = []
    ablation_summaries: list[dict] = []

    models_short = [m["name"].split("/")[-1] for m in MODELS]
    for ds in DATASET_NAMES:
        for ms in models_short:
            sp = out / ds / f"Single-{ms}.results.json"
            if sp.exists():
                s = json.loads(sp.read_text())
                all_summaries.append(s)
                logger.info("  Loaded baseline: %s/%s = %.1f%%", ds, s["method"], s["accuracy"]*100)

    # ── Start CoT/SC in background thread (GPU 1) ───────────────────
    hf_token = os.environ.get("HF_TOKEN", "")
    cot_sc_results = {"cot": [], "sc": []}

    def _cot_sc_wrapper():
        try:
            c, s = run_cot_sc_thread(all_records, out, hf_token, COT_SC_GPU)
            cot_sc_results["cot"] = c
            cot_sc_results["sc"] = s
        except Exception as e:
            logger.error("CoT/SC thread failed: %s", e, exc_info=True)

    cot_sc_thread = threading.Thread(target=_cot_sc_wrapper, daemon=True)
    cot_sc_thread.start()
    logger.info("CoT/SC thread started on GPU %d", COT_SC_GPU)

    # ── Load swarm (GPUs 0,2,4) + Phi judge (GPU 6) ─────────────────
    from deams.models.adapters_real import ModelAdapter
    from deams.uq.semantic_judge_real import PhiJudge, SemanticEntropyEstimator

    logger.info("Loading swarm (3 VLMs) + Phi judge…")
    swarm = []
    for mdef in MODELS:
        a = ModelAdapter(
            model_name=mdef["name"], role=mdef["role"], quantization="bf16",
            target_gpu=mdef["gpu"], num_samples=5, temperature=0.7, top_p=0.9,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        a.load()
        swarm.append(a)

    phi_judge = PhiJudge(device=f"cuda:{JUDGE_GPU}")
    sem_est = SemanticEntropyEstimator(judge=phi_judge)
    naive_est = NaiveEntropy()

    logger.info("✓ All models loaded. Starting multi-agent experiments…")

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 2a: Majority-Vote
    # ══════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 80)
    logger.info("PHASE 2a: Majority-Vote (3 agents)")
    logger.info("=" * 80)

    for ds, records in all_records.items():
        existing = load_existing(out / ds / "Majority-Vote.results")
        if existing:
            all_summaries.append(existing); continue
        logger.info("Running Majority-Vote on %s (%d eps)…", ds, len(records))
        results = run_majority_vote(swarm, records)
        all_summaries.append(save_results(results, out / ds / "Majority-Vote.results"))

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 2b: DEAMS (semantic entropy + ECL, 2 consensus rounds)
    # ══════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 80)
    logger.info("PHASE 2b: DEAMS (semantic entropy + ECL consensus, R=2)")
    logger.info("=" * 80)

    for ds, records in all_records.items():
        existing = load_existing(out / ds / "DEAMS.results")
        if existing:
            all_summaries.append(existing); continue
        logger.info("Running DEAMS on %s (%d eps)…", ds, len(records))
        results = run_deams(swarm, records, sem_est, consensus_rounds=2, tag="DEAMS")
        all_summaries.append(save_results(results, out / ds / "DEAMS.results"))

    # ══════════════════════════════════════════════════════════════════
    #  PHASE 3: Ablations
    # ══════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 80)
    logger.info("PHASE 3: Ablation studies")
    logger.info("=" * 80)

    # A1: Consensus rounds sweep
    for rounds in [0, 1, 3]:
        tag = f"DEAMS-R{rounds}"
        for ds, records in all_records.items():
            existing = load_existing(out / ds / f"{tag}.results")
            if existing:
                ablation_summaries.append(existing); continue
            logger.info("Ablation %s on %s…", tag, ds)
            results = run_deams(swarm, records, sem_est, consensus_rounds=rounds, tag=tag)
            ablation_summaries.append(save_results(results, out / ds / f"{tag}.results"))

    # A2: Naive entropy (no Phi judge)
    tag = "DEAMS-NaiveEntropy"
    for ds, records in all_records.items():
        existing = load_existing(out / ds / f"{tag}.results")
        if existing:
            ablation_summaries.append(existing); continue
        logger.info("Ablation %s on %s…", tag, ds)
        results = run_deams(swarm, records, naive_est, consensus_rounds=2, tag=tag)
        ablation_summaries.append(save_results(results, out / ds / f"{tag}.results"))

    # A3: Swarm size 2 (drop weakest model)
    swarm_2 = swarm[:2]  # Qwen + InternVL (strongest pair)
    tag = "DEAMS-2agents"
    for ds, records in all_records.items():
        existing = load_existing(out / ds / f"{tag}.results")
        if existing:
            ablation_summaries.append(existing); continue
        logger.info("Ablation %s on %s…", tag, ds)
        results = run_deams(swarm_2, records, sem_est, consensus_rounds=2, tag=tag)
        ablation_summaries.append(save_results(results, out / ds / f"{tag}.results"))

    # ── Wait for CoT/SC thread ───────────────────────────────────────
    logger.info("Waiting for CoT/SC thread to finish…")
    cot_sc_thread.join(timeout=7200)  # 2h max
    all_summaries.extend(cot_sc_results.get("cot", []))
    all_summaries.extend(cot_sc_results.get("sc", []))

    # ── Cleanup ──────────────────────────────────────────────────────
    for a in swarm:
        if hasattr(a, '_model') and a._model:
            del a._model; a._model = None
    if hasattr(phi_judge, '_model') and phi_judge._model:
        del phi_judge._model
    gc.collect(); torch.cuda.empty_cache()

    # ══════════════════════════════════════════════════════════════════
    #  REPORTS
    # ══════════════════════════════════════════════════════════════════
    total_wall = time.perf_counter() - t0
    logger.info("\n" + "=" * 80)
    logger.info("GENERATING REPORTS — %.1fh elapsed", total_wall / 3600)
    logger.info("=" * 80)

    if all_summaries:
        generate_latex_table(all_summaries, out / "tables" / "main_results.tex")
    deams_main = [s for s in all_summaries if s["method"] == "DEAMS"]
    if ablation_summaries or deams_main:
        generate_ablation_latex(deams_main + ablation_summaries, out / "tables" / "ablation.tex")

    # Text report
    lines = ["=" * 80, "DEAMS Publication Results Report",
             f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"Total wall time: {total_wall:.0f}s ({total_wall/3600:.1f}h)",
             "=" * 80, "",
             "MAIN RESULTS", "-" * 60,
             f"{'Method':<35s} {'Dataset':<12s} {'Acc':>8s} {'N':>6s}",
             "-" * 60]
    for s in sorted(all_summaries, key=lambda x: (x["dataset"], x["method"])):
        lines.append(f"{s['method']:<35s} {s['dataset']:<12s} {s['accuracy']*100:>7.1f}% {s['n_episodes']:>6d}")
    if ablation_summaries:
        lines += ["", "ABLATION RESULTS", "-" * 60]
        for s in sorted(ablation_summaries, key=lambda x: (x["dataset"], x["method"])):
            lines.append(f"{s['method']:<35s} {s['dataset']:<12s} {s['accuracy']*100:>7.1f}% {s['n_episodes']:>6d}")
    lines += ["", "MODELS USED", "-" * 60]
    for m in MODELS:
        lines.append(f"  {m['name']} (GPU {m['gpu']}, role: {m['role']})")
    lines.append(f"  microsoft/Phi-3.5-mini-instruct (GPU {JUDGE_GPU}, semantic entropy judge)")
    lines += ["", "BENCHMARKS", "-" * 60]
    for ds, recs in all_records.items():
        lines.append(f"  {ds}: {len(recs)} episodes")
    (out / "RESULTS_REPORT.txt").write_text("\n".join(lines))
    logger.info("Report → %s", out / "RESULTS_REPORT.txt")

    master = {
        "wall_time_s": round(total_wall, 1),
        "wall_time_h": round(total_wall / 3600, 2),
        "main_results": all_summaries,
        "ablation_results": ablation_summaries,
        "models": MODELS,
        "benchmarks": {ds: len(recs) for ds, recs in all_records.items()},
    }
    (out / "master_summary.json").write_text(json.dumps(master, indent=2, default=str))

    logger.info("=" * 80)
    logger.info("ALL DONE in %.1fh (%.0f min)", total_wall / 3600, total_wall / 60)
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
