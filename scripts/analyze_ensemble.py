"""Summarize the ten-decoration lattice-distortion ensemble.

Reads lattice_distortion.csv written by lattice_distortion.py and the DFT
comparison table. For each composition and pair class, reports the sample
mean, standard deviation, standard error, and 95% Student-t interval.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
DISTORTION = REPO / "data" / "tables" / "ensemble_lattice_distortion.csv"
COMPARISON = REPO / "data" / "tables" / "dft_vs_mlip.csv"
SUMMARY = REPO / "data" / "tables" / "ensemble_distortion_summary.csv"
FIGURE = REPO / "outputs" / "distortion_ensemble.png"

METRICS = (
    ("all", "mean_abs_pct"),
    ("ca", "mean_abs_pct_ca"),
    ("cc", "mean_abs_pct_cc"),
    ("aa", "mean_abs_pct_aa"),
)
COMPOSITIONS = (
    ("row474", "(Hf,Nb,Ta,Ti,Zr)C", "carbides"),
    ("row548", "(Hf,Nb,Ta,Ti,Zr)N", "nitrides"),
    ("row497", "(Co,Cu,Mg,Ni,Zn)O", "oxides"),
)
DFT_FIELDS = {
    "all": "dft_mean_abs_pct",
    "ca": "dft_mean_abs_pct_ca",
    "cc": "dft_mean_abs_pct_cc",
    "aa": "dft_mean_abs_pct_aa",
}
MLIP_FIELDS = {
    "all": "mlip_mean_abs_pct",
    "ca": "mlip_mean_abs_pct_ca",
    "cc": "mlip_mean_abs_pct_cc",
    "aa": "mlip_mean_abs_pct_aa",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt(value: float) -> str:
    if not np.isfinite(value):
        return ""
    return f"{value:.6f}"


def reference_values(
    comparison: list[dict[str, str]], row_id: str, field: str
) -> np.ndarray:
    values = []
    for row in comparison:
        if row["mlip_row"] != row_id or not row[field]:
            continue
        values.append(float(row[field]))
    return np.asarray(values, dtype=float)


def interval(values: np.ndarray) -> dict[str, float]:
    n = values.size
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    sem = std / np.sqrt(n)
    half = float(stats.t.ppf(0.975, n - 1) * sem)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summarize() -> list[dict[str, str]]:
    distortion = read_csv(DISTORTION)
    comparison = read_csv(COMPARISON)
    by_row: dict[str, list[dict[str, str]]] = {}
    for row in distortion:
        row_id = row["structure_key"].split("_", 1)[0]
        by_row.setdefault(row_id, []).append(row)

    records: list[dict[str, str]] = []
    for row_id, label, family in COMPOSITIONS:
        members = by_row[row_id]
        for metric, column in METRICS:
            values = np.array([float(row[column]) for row in members])
            stats_row = interval(values)
            published = reference_values(comparison, row_id, MLIP_FIELDS[metric])
            dft = reference_values(comparison, row_id, DFT_FIELDS[metric])
            published_value = float(published[0]) if published.size else np.nan
            dft_mean = float(dft.mean()) if dft.size else np.nan
            records.append(
                {
                    "mlip_row": row_id,
                    "composition": label,
                    "family": family,
                    "pair_class": metric,
                    "n": str(stats_row["n"]),
                    "mean": fmt(stats_row["mean"]),
                    "std": fmt(stats_row["std"]),
                    "sem": fmt(stats_row["sem"]),
                    "ci95_low": fmt(stats_row["ci95_low"]),
                    "ci95_high": fmt(stats_row["ci95_high"]),
                    "min": fmt(stats_row["min"]),
                    "max": fmt(stats_row["max"]),
                    "range": fmt(stats_row["max"] - stats_row["min"]),
                    "published_mlip": fmt(published_value),
                    "published_inside_range": (
                        ""
                        if not np.isfinite(published_value)
                        else str(
                            bool(stats_row["min"] <= published_value <= stats_row["max"])
                        )
                    ),
                    "n_dft": str(int(dft.size)),
                    "dft_mean": fmt(dft_mean),
                    "dft_min": fmt(float(dft.min()) if dft.size else np.nan),
                    "dft_max": fmt(float(dft.max()) if dft.size else np.nan),
                    "ensemble_minus_dft": fmt(stats_row["mean"] - dft_mean),
                    "dft_outside_ci95": (
                        ""
                        if not np.isfinite(dft_mean)
                        else str(
                            bool(
                                dft_mean < stats_row["ci95_low"]
                                or dft_mean > stats_row["ci95_high"]
                            )
                        )
                    ),
                }
            )
    return records


def write_summary(records: list[dict[str, str]]) -> None:
    with SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot(records: list[dict[str, str]]) -> None:
    distortion = read_csv(DISTORTION)
    comparison = read_csv(COMPARISON)
    overall = [row for row in records if row["pair_class"] == "all"]
    figure, axis = plt.subplots(figsize=(6.4, 4.4))
    rng = np.random.default_rng(0)

    for index, (row_id, label, _family) in enumerate(COMPOSITIONS):
        values = np.array(
            [
                float(row["mean_abs_pct"])
                for row in distortion
                if row["structure_key"].startswith(row_id + "_")
            ]
        )
        jitter = rng.uniform(-0.08, 0.08, size=values.size)
        axis.scatter(
            np.full(values.size, index) + jitter,
            values,
            s=28,
            color="#2f6f9f",
            alpha=0.85,
            zorder=3,
            label="ensemble" if index == 0 else None,
        )
        record = overall[index]
        mean = float(record["mean"])
        low = float(record["ci95_low"])
        high = float(record["ci95_high"])
        axis.errorbar(
            index,
            mean,
            yerr=[[mean - low], [high - mean]],
            fmt="o",
            color="black",
            markersize=5,
            capsize=4,
            zorder=4,
            label="mean ± 95% CI" if index == 0 else None,
        )
        published = float(record["published_mlip"])
        axis.scatter(
            index + 0.18,
            published,
            marker="D",
            s=36,
            color="#b85c38",
            zorder=4,
            label="published single cell" if index == 0 else None,
        )
        dft = reference_values(comparison, row_id, "dft_mean_abs_pct")
        axis.scatter(
            np.full(dft.size, index - 0.18),
            dft,
            marker="s",
            s=22,
            facecolors="none",
            edgecolors="#3d6b4f",
            linewidths=1.2,
            zorder=4,
            label="DFT" if index == 0 else None,
        )

    axis.set_xticks(range(len(COMPOSITIONS)), [item[1] for item in COMPOSITIONS])
    axis.set_ylabel("Mean absolute percent within 6 Å")
    axis.set_title("Lattice distortion across 10 random decorations")
    axis.legend(frameon=False, loc="upper left")
    axis.set_xlim(-0.45, len(COMPOSITIONS) - 0.55)
    figure.tight_layout()
    figure.savefig(FIGURE, dpi=160)
    plt.close(figure)


def main() -> None:
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    records = summarize()
    write_summary(records)
    plot(records)
    print(f"Wrote {SUMMARY}")
    print(f"Wrote {FIGURE}")
    for record in records:
        if record["pair_class"] != "all":
            continue
        print(
            f"{record['composition']}: mean={record['mean']} "
            f"std={record['std']} 95% CI [{record['ci95_low']}, {record['ci95_high']}] "
            f"range={record['range']} published={record['published_mlip']} "
            f"dft={record['dft_mean']}"
        )


if __name__ == "__main__":
    main()
