from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.experiments.metrics import (
    compute_accuracy,
    compute_context_stats,
    compute_latency_stats,
    compute_rcc,
    compute_sbert_similarity,
    compute_valid_rate,
)
from src.utils.io_utils import ensure_dir


class ResultReporter:
    @staticmethod
    def compute_summary(
        all_results: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        rows: list[dict] = []
        for exp_name, df in all_results.items():
            if df.empty:
                rows.append({
                    "Experiment": exp_name,
                    "Accuracy": 0.0, "SBERT": 0.0, "RCC": 0.0,
                    "Mean_Lat_ms": 0.0, "Median_Lat_ms": 0.0,
                    "Mean_Tokens": 0.0, "Valid_Rate": 0.0, "N": 0,
                })
                continue
            latency = compute_latency_stats(df)
            context = compute_context_stats(df)
            rows.append({
                "Experiment": exp_name,
                "Accuracy": compute_accuracy(df),
                "SBERT": compute_sbert_similarity(df),
                "RCC": compute_rcc(df),
                "Mean_Lat_ms": latency["mean_ms"],
                "Median_Lat_ms": latency["median_ms"],
                "Mean_Tokens": context["mean_tokens"],
                "Valid_Rate": compute_valid_rate(df),
                "N": len(df),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def to_latex(summary: pd.DataFrame) -> str:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Experiment Results}",
            r"\label{tab:experiments}",
            r"\begin{tabular}{lccccccr}",
            r"\toprule",
            r"Experiment & Accuracy & SBERT & RCC & Mean Lat (ms) & Median Lat (ms) & Tokens & Valid \\",
            r"\midrule",
        ]
        for _, row in summary.iterrows():
            exp_name = row.get("Experiment", "")
            parts = [
                exp_name,
                f"{row.get('Accuracy', 0):.3f}",
                f"{row.get('SBERT', 0):.3f}",
                f"{row.get('RCC', 0):.3f}",
                f"{row.get('Mean_Lat_ms', 0):.1f}",
                f"{row.get('Median_Lat_ms', 0):.1f}",
                f"{row.get('Mean_Tokens', 0):.0f}",
                f"{row.get('Valid_Rate', 0):.3f}",
            ]
            lines.append("  " + " & ".join(parts) + r" \\")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])
        return "\n".join(lines)

    @staticmethod
    def export(
        summary: pd.DataFrame,
        output_dir: str | Path,
    ) -> None:
        output = Path(output_dir)
        ensure_dir(output)
        csv_path = output / "summary.csv"
        tex_path = output / "summary.tex"
        summary.to_csv(csv_path, index=False)
        tex_content = ResultReporter.to_latex(summary)
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex_content)
