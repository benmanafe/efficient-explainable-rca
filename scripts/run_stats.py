#!/usr/bin/env python3
"""Run statistical significance tests on existing experiment results.

Loads per-incident CSVs saved by `run_experiments.py --tag <tag>`
and runs McNemar, Wilcoxon, Cochran's Q, and Friedman tests.

Usage:
    python -m scripts.run_stats --tag llama31
    python -m scripts.run_stats --tag llama31 --output-dir ./output/results
    python -m scripts.run_stats --exp1 file1.csv --exp2 file2.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.experiments.stats import run_statistical_tests
from src.utils.log_utils import setup_logger

logger = setup_logger("run_stats", level="INFO")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run statistical tests on experiment results",
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="Tag used during experiment run (loads per_incident_<tag>_*.csv)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/results"),
        help="Directory containing per-incident CSVs (default: output/results)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output path for statistical_tests.csv (default: <output-dir>/statistical_tests.csv)",
    )
    parser.add_argument(
        "--exp1", "--exp1", type=Path, default=None, dest="exp1",
        help="Path to per-incident CSV for experiment 1",
    )
    parser.add_argument(
        "--exp2", "--exp2", type=Path, default=None, dest="exp2",
        help="Path to per-incident CSV for experiment 2",
    )
    parser.add_argument(
        "--exp3", "--exp3", type=Path, default=None, dest="exp3",
        help="Path to per-incident CSV for experiment 3",
    )
    parser.add_argument(
        "--exp4", type=Path, default=None,
        help="Path to per-incident CSV for experiment 4",
    )
    return parser.parse_args(argv)


def _load_by_tag(tag: str, output_dir: Path) -> dict[str, pd.DataFrame]:
    pattern = f"per_incident_{tag}_*.csv"
    found = sorted(output_dir.glob(pattern))
    if not found:
        logger.error("No files matching '%s' in %s", pattern, output_dir)
        return {}

    results: dict[str, pd.DataFrame] = {}
    for path in found:
        exp_name = path.stem.replace(f"per_incident_{tag}_", "")
        df = pd.read_csv(path)
        results[exp_name] = df
        logger.info("Loaded: %s (%d rows)", path.name, len(df))

    return results


def _load_explicit(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for key in ("exp1", "exp2", "exp3", "exp4"):
        path: Path | None = getattr(args, key)
        if path is not None:
            if not path.exists():
                logger.error("File not found: %s", path)
                continue
            exp_name = path.stem.replace("per_incident_", "").split("_", 1)[-1] if "_" in path.stem else key
            df = pd.read_csv(path)
            results[exp_name] = df
            logger.info("Loaded: %s (%d rows)", path.name, len(df))
    return results


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        logger.error("Output directory not found: %s", output_dir)
        return 1

    # Load results
    if args.tag:
        all_results = _load_by_tag(args.tag, output_dir)
    elif any(getattr(args, k) for k in ("exp1", "exp2", "exp3", "exp4")):
        all_results = _load_explicit(args)
    else:
        logger.error("Provide --tag or at least one --expN argument")
        return 1

    if len(all_results) < 2:
        logger.error("Need at least 2 experiments for statistical tests (found %d)", len(all_results))
        return 1

    logger.info("Running statistical tests on %d experiments...", len(all_results))
    for name, df in all_results.items():
        logger.info("  %s: %d incidents", name, len(df))

    stats_df = run_statistical_tests(all_results)

    if stats_df.empty:
        logger.warning("Statistical tests produced no results.")
        return 0

    output_path = args.output or (output_dir / "statistical_tests.csv")
    stats_df.to_csv(output_path, index=False)

    n_sig = int(stats_df["significant"].sum()) if "significant" in stats_df.columns else 0
    logger.info("")
    logger.info("=" * 60)
    logger.info("STATISTICAL TEST RESULTS")
    logger.info("=" * 60)
    logger.info("  Tests run:     %d", len(stats_df))
    logger.info("  Significant:   %d (p<0.05 after Holm-Bonferroni)", n_sig)
    logger.info("  Saved to:      %s", output_path)
    logger.info("")
    for _, row in stats_df.iterrows():
        sig = "✅" if row.get("significant") else "❌"
        logger.info(
            "  %s %s | %s | %s | p=%.4f | effect=%.3f",
            sig, row.get("comparison", ""), row.get("metric", ""),
            row.get("test", ""), row.get("p_value", 0),
            row.get("effect_size", 0),
        )

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
