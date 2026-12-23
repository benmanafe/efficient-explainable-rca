from __future__ import annotations

import copy
from pathlib import Path

from src.config import Config, LLMConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "output"
CROSS_DIR = OUTPUT_ROOT / "cross_infra"
DATASET_PATH = OUTPUT_ROOT / "datasets" / "training_dataset.csv"
EXISTING_RESULTS_DIR = OUTPUT_ROOT / "results"
EXISTING_MODELS_DIR = OUTPUT_ROOT / "models"

SEED = 42
CV_FOLDS = 5
MODEL_TYPE = "random_forest"

FOLDS = {
    "A": {"train": "cloudbed-1", "rank": "cloudbed-2"},
    "B": {"train": "cloudbed-2", "rank": "cloudbed-1"},
}

LLM_MODEL = "llama3.1:8b-instruct-q4_K_M"
LLM_BASE = "http://localhost:11434/v1"
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 4096
LLM_TIMEOUT_S = 300
LLM_RETRIES = 3
LLM_TPM = 16000
LLM_NUM_CTX = 12288

EXPERIMENT_ORDER = [
    "Exp1_raw_telemetry",
    "Exp2_evidence_graph",
    "Exp3_graph_no_rank_4k",
    "Exp4_ranked_no_shap",
    "Exp5_ranked_shap",
]

EXISTING_FILES = {
    "Exp1_raw_telemetry": "per_incident_final_exp1_raw_telemetry_llm.csv",
    "Exp2_evidence_graph": "per_incident_final_exp2_evidence_graph_llm.csv",
    "Exp3_graph_no_rank_4k": "per_incident_final_exp4_graph_no_rank_4k.csv",
    "Exp4_ranked_no_shap": "per_incident_final_exp5_ranked_no_shap.csv",
    "Exp5_ranked_shap": "per_incident_final_exp3_ranked_evidence_llm.csv",
}

EXISTING_CONFIG_NAMES = {
    "Exp1_raw_telemetry": "exp1_raw_telemetry_llm",
    "Exp2_evidence_graph": "exp2_evidence_graph_llm",
    "Exp3_graph_no_rank_4k": "exp4_graph_no_rank_4k",
    "Exp4_ranked_no_shap": "exp5_ranked_no_shap",
    "Exp5_ranked_shap": "exp3_ranked_evidence_llm",
}


def load_project_config() -> Config:
    return Config.from_yaml(PROJECT_ROOT / "config.yaml")


def fold_config(base: Config, fold: str) -> Config:
    cfg = copy.deepcopy(base)
    cfg.paths.output_root = str(CROSS_DIR / f"fold_{fold}")
    cfg.ranking.test_cloudbed = FOLDS[fold]["rank"]
    cfg.ranking.random_seed = SEED
    cfg.ranking.cv_folds = CV_FOLDS
    return cfg


def build_llm_config() -> LLMConfig:
    return LLMConfig(
        api_base=LLM_BASE,
        api_key_env="OLLAMA_API_KEY",
        model_name=LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
        request_timeout_s=LLM_TIMEOUT_S,
        max_retries=LLM_RETRIES,
        ollama_model=LLM_MODEL,
        ollama_base=LLM_BASE,
        tokens_per_minute=LLM_TPM,
        num_ctx=LLM_NUM_CTX,
    )
