"""Regenerate the qualitative-analysis incident graphs (Fig. 3-6).

Uses the out-of-fold ranking (output/cross_infra/pooled_rankings.csv) and the R2
predictions (output/cross_infra/step2/R2_results.csv), so figures match Tables I-II.
Output: output/figures/paper/fig{3..6}_<incident>.{png,svg}

Run (deep_learning conda env), from the project root:
    python -m scripts.make_case_figures
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Config
from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.graph.builder import EvidenceGraphBuilder
from src.utils.io_utils import ensure_dir
from src.visualization.graph_viz import plot_evidence_graph

CASES = [
    ("fig3", "cloudbed-1_2022-03-20_0930"),  # ranker + R2 correct, grounded explanation
    ("fig4", "cloudbed-1_2022-03-20_0900"),  # correct answer, ungrounded explanation
    ("fig5", "cloudbed-1_2022-03-20_1000"),  # host-level label, no matching graph node
    ("fig6", "cloudbed-2_2022-03-21_0430"),  # ranker right, R2 selects wrong candidate
]


def main() -> None:
    config = Config.from_yaml(Path("config.yaml"))
    out_dir = Path(config.paths.output_root) / "figures" / "paper"
    ensure_dir(out_dir)

    rankings = pd.read_csv(Path(config.paths.output_root) / "cross_infra" / "pooled_rankings.csv")
    r2 = pd.read_csv(Path(config.paths.output_root) / "cross_infra" / "step2" / "R2_results.csv")

    canonicalizer = ComponentCanonicalizer(config.paths.dataset_root)
    loader = TelemetryLoader(config.paths.dataset_root)
    builder = EvidenceGraphBuilder(canonicalizer)

    for tag, incident_id in CASES:
        cloudbed, date, _ = incident_id.split("_")
        extractor = IncidentExtractor(
            dataset_root=config.paths.dataset_root,
            pre_window_minutes=config.preprocessing.pre_window_minutes,
            cloudbeds=[cloudbed],
            dates=[date],
            canonicalizer=canonicalizer,
        )
        incident = next(i for i in extractor.extract() if i.incident_id == incident_id)
        graph = builder.build(incident, loader.get_telemetry_window(incident))

        rk = rankings[rankings.incident_id == incident_id].sort_values("rank")
        ranked = list(zip(rk.node_id, rk.predicted_prob))
        pred = str(r2.loc[r2.incident_id == incident_id, "predicted_component"].iloc[0])

        focus = [lab.component for lab in incident.labels] + [n for n, _ in ranked[:3]] + [pred]
        for fmt in ("png", "svg"):
            plot_evidence_graph(
                graph,
                ranked_nodes=ranked,
                output_path=out_dir / f"{tag}_{incident_id}.{fmt}",
                fmt=fmt,
                focus_nodes=[f for f in focus if f in graph.nodes],
                predicted_component=pred,
            )
        print(f"{tag}: {incident_id} pred={pred} top3={[n for n, _ in ranked[:3]]}")


if __name__ == "__main__":
    main()
