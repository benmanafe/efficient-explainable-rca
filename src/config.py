from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    dataset_root: str = "D:/BINUS/Thesis/OpenRCA"
    output_root: str = "./output"

    def resolve(self, base: Path) -> None:
        self.dataset_root = str(base / self.dataset_root) if not Path(self.dataset_root).is_absolute() else self.dataset_root
        self.output_root = str(base / self.output_root) if not Path(self.output_root).is_absolute() else self.output_root


@dataclass
class PreprocessingConfig:
    pre_window_minutes: int = 30
    incident_dates: list[str] = field(default_factory=lambda: ["2022-03-20", "2022-03-21"])
    cloudbeds: list[str] = field(default_factory=lambda: ["cloudbed-1", "cloudbed-2"])
    chunk_size: int = 100_000


@dataclass
class RankingConfig:
    model_type: str = "logistic_regression"
    cv_folds: int = 5
    test_cloudbed: str = "cloudbed-2"
    random_seed: int = 42


OLLAMA_BASE = "http://localhost:11434/v1"


def is_ollama_endpoint(api_base: str) -> bool:
    return "localhost" in api_base or "127.0.0.1" in api_base


@dataclass
class LLMConfig:
    api_base: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    model_name: str = "gpt-4o"
    max_tokens: int = 4096
    temperature: float = 0.0
    request_timeout_s: int = 120
    max_retries: int = 3
    ollama_model: str = ""
    ollama_base: str = OLLAMA_BASE
    tokens_per_minute: int = 0
    num_ctx: int = 8192


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> Config:
        paths_data = data.get("paths", {})
        paths = PathsConfig(
            dataset_root=paths_data.get("dataset_root", "D:/BINUS/Thesis/OpenRCA"),
            output_root=paths_data.get("output_root", "./output"),
        )
        prep_data = data.get("preprocessing", {})
        prep = PreprocessingConfig(
            pre_window_minutes=prep_data.get("pre_window_minutes", 30),
            incident_dates=prep_data.get("incident_dates", ["2022-03-20", "2022-03-21"]),
            cloudbeds=prep_data.get("cloudbeds", ["cloudbed-1", "cloudbed-2"]),
            chunk_size=prep_data.get("chunk_size", 100_000),
        )
        rank_data = data.get("ranking", {})
        rank = RankingConfig(
            model_type=rank_data.get("model_type", "logistic_regression"),
            cv_folds=rank_data.get("cv_folds", 5),
            test_cloudbed=rank_data.get("test_cloudbed", "cloudbed-2"),
            random_seed=rank_data.get("random_seed", 42),
        )
        llm_data = data.get("llm", {})
        llm = LLMConfig(
            api_base=llm_data.get("api_base", "https://api.openai.com/v1"),
            api_key_env=llm_data.get("api_key_env", "OPENAI_API_KEY"),
            model_name=llm_data.get("model_name", "gpt-4o"),
            max_tokens=llm_data.get("max_tokens", 4096),
            temperature=llm_data.get("temperature", 0.0),
            request_timeout_s=llm_data.get("request_timeout_s", 120),
            max_retries=llm_data.get("max_retries", 3),
            ollama_model=llm_data.get("ollama_model", ""),
            ollama_base=llm_data.get("ollama_base", OLLAMA_BASE),
            tokens_per_minute=llm_data.get("tokens_per_minute", 0),
            num_ctx=llm_data.get("num_ctx", 8192),
        )
        return cls(paths=paths, preprocessing=prep, ranking=rank, llm=llm)

    def to_dict(self) -> dict:
        return {
            "paths": {
                "dataset_root": self.paths.dataset_root,
                "output_root": self.paths.output_root,
            },
            "preprocessing": {
                "pre_window_minutes": self.preprocessing.pre_window_minutes,
                "incident_dates": self.preprocessing.incident_dates,
                "cloudbeds": self.preprocessing.cloudbeds,
                "chunk_size": self.preprocessing.chunk_size,
            },
            "ranking": {
                "model_type": self.ranking.model_type,
                "cv_folds": self.ranking.cv_folds,
                "test_cloudbed": self.ranking.test_cloudbed,
                "random_seed": self.ranking.random_seed,
            },
            "llm": {
                "api_base": self.llm.api_base,
                "api_key_env": self.llm.api_key_env,
                "model_name": self.llm.model_name,
                "max_tokens": self.llm.max_tokens,
                "temperature": self.llm.temperature,
                "request_timeout_s": self.llm.request_timeout_s,
                "max_retries": self.llm.max_retries,
                "ollama_model": self.llm.ollama_model,
                "ollama_base": self.llm.ollama_base,
                "tokens_per_minute": self.llm.tokens_per_minute,
                "num_ctx": self.llm.num_ctx,
            },
        }
