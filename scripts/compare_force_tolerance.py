"""Compare lattice distortion after the 0.1 and 0.05 eV/Å rock-salt relaxations.

Both relaxed cells are measured against the same ideal supercell. The metric
is the mean absolute percent change of every pair distance inside 6 Å.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
METRIC_PATH = REPO / "lattice_distortion.py"
SUPERCELLS = REPO / "data" / "structures" / "rock-salt" / "supercells"
RELAXED_01 = REPO / "data" / "structures" / "rock-salt" / "relaxed-0.1eV"
RELAXED_005 = REPO / "data" / "structures" / "rock-salt" / "relaxed-0.05eV"
CATALOG = REPO / "data" / "hec-dataset-v1.0-rock-salt.csv"
OUTPUT_DIR = REPO / "data" / "tables"
FIGURE_DIR = REPO / "outputs"

COMPARISON_FIELDS = [
    "structure_key",
    "formula",
    "n_atoms",
    "mean_abs_pct_0.1",
    "mean_abs_pct_ca_0.1",
    "mean_abs_pct_cc_0.1",
    "mean_abs_pct_aa_0.1",
    "n_pairs_0.1",
    "mean_abs_pct_0.05",
    "mean_abs_pct_ca_0.05",
    "mean_abs_pct_cc_0.05",
    "mean_abs_pct_aa_0.05",
    "n_pairs_0.05",
    "delta_0.05_minus_0.1",
    "delta_ca",
    "delta_cc",
    "delta_aa",
]


def load_metric():
    spec = importlib.util.spec_from_file_location("lattice_distortion", METRIC_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {METRIC_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def formula_label(formula: dict, anions: set[str]) -> str:
    fractions: dict[str, float] = {}
    for sublattice in formula.values():
        if isinstance(sublattice, dict):
            for element, fraction in sublattice.items():
                fractions[str(element)] = fractions.get(str(element), 0.0) + float(fraction)
    cations = sorted(element for element in fractions if element not in anions and element != "X")
    anions_present = sorted(element for element in fractions if element in anions)
    cation_values = [fractions[element] for element in cations]
    equiatomic = bool(cations) and max(cation_values) - min(cation_values) < 1e-6
    if equiatomic:
        cation_text = "(" + ",".join(cations) + ")" if len(cations) > 1 else cations[0]
    else:
        cation_text = "(" + ",".join(
            f"{element}{fractions[element]:.4g}" for element in cations
        ) + ")"
    if len(anions_present) == 1 and abs(fractions[anions_present[0]] - 1.0) < 1e-6:
        anion_text = anions_present[0]
    else:
        anion_text = "(" + ",".join(
            f"{element}{fractions[element]:.4g}" for element in anions_present
        ) + ")"
    return cation_text + anion_text


def load_formulas(anions: set[str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    with CATALOG.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            key = Path(record["supercell_file"]).stem
            labels[key] = formula_label(json.loads(record["Sorted Json formula"]), anions)
    return labels


def paired_keys() -> list[str]:
    def keys(folder: Path) -> set[str]:
        return {re.sub(r"_relaxed$", "", path.stem) for path in folder.glob("*.vasp")}

    common = keys(SUPERCELLS) & keys(RELAXED_01) & keys(RELAXED_005)
    return sorted(common, key=lambda key: int(re.search(r"\d+", key).group()))


def fmt(value: float) -> str:
    return f"{value:.6f}"


def metric_side(summary: dict[str, object], suffix: str) -> dict[str, str]:
    return {
        f"mean_abs_pct_{suffix}": fmt(float(summary["mean_abs_pct"])),
        f"mean_abs_pct_ca_{suffix}": fmt(float(summary["mean_abs_pct_ca"])),
        f"mean_abs_pct_cc_{suffix}": fmt(float(summary["mean_abs_pct_cc"])),
        f"mean_abs_pct_aa_{suffix}": fmt(float(summary["mean_abs_pct_aa"])),
        f"n_pairs_{suffix}": str(summary["n_pairs"]),
    }


def measure_all(metric) -> list[dict[str, str]]:
    formulas = load_formulas(set(metric.ANIONS))
    rows: list[dict[str, str]] = []
    keys = paired_keys()
    for index, key in enumerate(keys, start=1):
        supercell = SUPERCELLS / f"{key}.vasp"
        relaxed_01 = RELAXED_01 / f"{key}_relaxed.vasp"
        relaxed_005 = RELAXED_005 / f"{key}_relaxed.vasp"
        summary_01, _bins = metric.measure_pair(supercell, relaxed_01)
        summary_005, _bins = metric.measure_pair(supercell, relaxed_005)
        row = {
            "structure_key": key,
            "formula": formulas.get(key, ""),
            "n_atoms": str(summary_01["n_atoms"]),
        }
        row.update(metric_side(summary_01, "0.1"))
        row.update(metric_side(summary_005, "0.05"))
        for name, left, right in (
            ("delta_0.05_minus_0.1", "mean_abs_pct_0.05", "mean_abs_pct_0.1"),
            ("delta_ca", "mean_abs_pct_ca_0.05", "mean_abs_pct_ca_0.1"),
            ("delta_cc", "mean_abs_pct_cc_0.05", "mean_abs_pct_cc_0.1"),
            ("delta_aa", "mean_abs_pct_aa_0.05", "mean_abs_pct_aa_0.1"),
        ):
            row[name] = fmt(float(row[left]) - float(row[right]))
        rows.append(row)
        if index % 25 == 0 or index == len(keys):
            print(f"  {index}/{len(keys)} {key}: 0.1={row['mean_abs_pct_0.1']} 0.05={row['mean_abs_pct_0.05']}")
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary_row(rows: list[dict[str, str]]) -> dict[str, str]:
    values_01 = np.array([float(row["mean_abs_pct_0.1"]) for row in rows])
    values_005 = np.array([float(row["mean_abs_pct_0.05"]) for row in rows])
    delta = values_005 - values_01
    record = {
        "n_structures": str(len(rows)),
        "mean_0.1": fmt(float(values_01.mean())),
        "median_0.1": fmt(float(np.median(values_01))),
        "min_0.1": fmt(float(values_01.min())),
        "max_0.1": fmt(float(values_01.max())),
        "mean_0.05": fmt(float(values_005.mean())),
        "median_0.05": fmt(float(np.median(values_005))),
        "min_0.05": fmt(float(values_005.min())),
        "max_0.05": fmt(float(values_005.max())),
        "mean_delta_0.05_minus_0.1": fmt(float(delta.mean())),
        "median_delta": fmt(float(np.median(delta))),
        "min_delta": fmt(float(delta.min())),
        "max_delta": fmt(float(delta.max())),
        "n_0.05_higher": str(int(np.sum(delta > 1e-6))),
        "n_0.05_lower": str(int(np.sum(delta < -1e-6))),
        "n_unchanged": str(int(np.sum(np.abs(delta) <= 1e-6))),
    }
    for suffix, label in (("ca", "ca"), ("cc", "cc"), ("aa", "aa")):
        left = np.array([float(row[f"mean_abs_pct_{suffix}_0.05"]) for row in rows])
        right = np.array([float(row[f"mean_abs_pct_{suffix}_0.1"]) for row in rows])
        record[f"mean_{label}_0.1"] = fmt(float(right.mean()))
        record[f"mean_{label}_0.05"] = fmt(float(left.mean()))
        record[f"mean_delta_{label}"] = fmt(float((left - right).mean()))
    return record


MATERIAL_ORDER = ("oxide", "carbide", "nitride", "carbonitride", "chalcogenide")
MATERIAL_COLOR = {
    "oxide": "#c45c26",
    "carbide": "#2f6f9f",
    "nitride": "#3d7a4a",
    "carbonitride": "#6b4c9a",
    "chalcogenide": "#a33b5a",
}
CHALCOGENS = {"S", "Se", "Te"}


def material_type(anions: set[str]) -> str:
    """Classify a rock-salt cell by the anion sublattice."""
    present = {element for element in anions if element != "X"}
    if present & CHALCOGENS:
        return "chalcogenide"
    if "C" in present and "N" in present:
        return "carbonitride"
    if present == {"C"}:
        return "carbide"
    if present == {"N"}:
        return "nitride"
    if "O" in present and present <= {"O", "F"}:
        return "oxide"
    raise ValueError(f"unclassified anions: {sorted(present)}")


def anion_sets() -> dict[str, set[str]]:
    """Anion elements on the rock-salt B site, keyed by supercell stem."""
    sets: dict[str, set[str]] = {}
    with CATALOG.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            formula = json.loads(record["Sorted Json formula"])
            anion_sublattice = formula.get("B", {})
            sets[Path(record["supercell_file"]).stem] = set(anion_sublattice)
    return sets


def plot_comparison(rows: list[dict[str, str]], path: Path) -> None:
    x_values = np.array([float(row["mean_abs_pct_0.1"]) for row in rows])
    y_values = np.array([float(row["mean_abs_pct_0.05"]) for row in rows])
    figure, axis = plt.subplots(figsize=(5.6, 5.6))
    axis.scatter(x_values, y_values, s=18, color="#2f6f9f", alpha=0.75, zorder=3)
    low = float(min(x_values.min(), y_values.min()) - 0.15)
    high = float(max(x_values.max(), y_values.max()) + 0.15)
    axis.plot([low, high], [low, high], color="0.65", linewidth=1, zorder=1)
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("0.1 eV/Å mean absolute percent")
    axis.set_ylabel("0.05 eV/Å mean absolute percent")
    axis.set_title("Rock-salt lattice distortion within 6 Å")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_by_material(
    rows: list[dict[str, str]],
    path: Path,
    *,
    exclude: set[str] | None = None,
) -> None:
    """Same axes as the single-color scatter, with one series per anion family."""
    skipped = exclude or set()
    types = anion_sets()
    labels = [material_type(types[row["structure_key"]]) for row in rows]
    kept = [row for row, label in zip(rows, labels, strict=True) if label not in skipped]
    labels = [label for label in labels if label not in skipped]
    x_values = np.array([float(row["mean_abs_pct_0.1"]) for row in kept])
    y_values = np.array([float(row["mean_abs_pct_0.05"]) for row in kept])
    figure, axis = plt.subplots(figsize=(5.6, 5.6))
    low = float(min(x_values.min(), y_values.min()) - 0.15)
    high = float(max(x_values.max(), y_values.max()) + 0.15)
    axis.plot([low, high], [low, high], color="0.65", linewidth=1, zorder=1)
    for name in MATERIAL_ORDER:
        chosen = [label == name for label in labels]
        if not any(chosen):
            continue
        axis.scatter(
            x_values[chosen],
            y_values[chosen],
            s=18,
            color=MATERIAL_COLOR[name],
            alpha=0.85,
            label=name,
            zorder=3,
        )
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("0.1 eV/Å mean absolute percent")
    axis.set_ylabel("0.05 eV/Å mean absolute percent")
    axis.set_title("Rock-salt lattice distortion within 6 Å")
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    metric = load_metric()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Pairs: {len(paired_keys())}")
    rows = measure_all(metric)
    comparison_path = OUTPUT_DIR / "force_tolerance_0.1_vs_0.05.csv"
    summary_path = OUTPUT_DIR / "force_tolerance_0.1_vs_0.05_summary.csv"
    figure_path = FIGURE_DIR / "distortion_0.1_vs_0.05.png"
    typed_path = FIGURE_DIR / "distortion_0.1_vs_0.05_by_type.png"
    no_chalcogenide_path = FIGURE_DIR / "distortion_0.1_vs_0.05_by_type_no_chalcogenide.png"
    write_csv(comparison_path, COMPARISON_FIELDS, rows)
    summary = summary_row(rows)
    write_csv(summary_path, list(summary), [summary])
    plot_comparison(rows, figure_path)
    plot_by_material(rows, typed_path)
    plot_by_material(rows, no_chalcogenide_path, exclude={"chalcogenide"})
    print(f"Wrote {comparison_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {figure_path}")
    print(f"Wrote {typed_path}")
    print(f"Wrote {no_chalcogenide_path}")
    print(
        "Mean absolute percent: "
        f"0.1={summary['mean_0.1']}, 0.05={summary['mean_0.05']}, "
        f"delta={summary['mean_delta_0.05_minus_0.1']}"
    )


if __name__ == "__main__":
    main()
