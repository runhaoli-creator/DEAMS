from __future__ import annotations

from deams.types import AgentSpec, SwarmSpec


def default_blackwell_swarm() -> SwarmSpec:
    agents: list[AgentSpec] = []
    for gpu_id in range(4):
        agents.append(
            AgentSpec(
                agent_id=f"qwen-{gpu_id}",
                model_name="Qwen/Qwen2.5-VL-7B-Instruct",
                role="perception",
                gpu_id=gpu_id,
            )
        )
    for gpu_id in range(4, 8):
        agents.append(
            AgentSpec(
                agent_id=f"llama-{gpu_id}",
                model_name="meta-llama/Llama-3.2-11B-Vision-Instruct",
                role="reasoning",
                gpu_id=gpu_id,
            )
        )
    return SwarmSpec(name="deams-blackwell-8", agents=agents, transport="nvlink")
