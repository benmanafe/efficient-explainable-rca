from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    name: str
    use_graph: bool
    use_ranking: bool
    token_budget: int
    top_k_for_context: int = 0
    use_shap: bool = True


EXPERIMENT_CONFIGS: list[ExperimentConfig] = [
    ExperimentConfig(
        name="exp1_raw_telemetry_llm",
        use_graph=False,
        use_ranking=False,
        token_budget=8000,
    ),
    ExperimentConfig(
        name="exp2_evidence_graph_llm",
        use_graph=True,
        use_ranking=False,
        token_budget=8000,
    ),
    ExperimentConfig(
        name="exp4_graph_no_rank_4k",
        use_graph=True,
        use_ranking=False,
        token_budget=4000,
    ),
    ExperimentConfig(
        name="exp5_ranked_no_shap",
        use_graph=True,
        use_ranking=True,
        token_budget=4000,
        top_k_for_context=5,
        use_shap=False,
    ),
    ExperimentConfig(
        name="exp3_ranked_evidence_llm",
        use_graph=True,
        use_ranking=True,
        token_budget=4000,
        top_k_for_context=5,
        use_shap=True,
    ),
]
