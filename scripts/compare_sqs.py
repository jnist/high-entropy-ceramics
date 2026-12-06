"""Compare lattice distortion of SQS and simple-random rock-salt cells.

Both sides use measure_pair from lattice_distortion.py: the mean absolute
percent change of every pair distance inside 6 Å, with the ideal fractional
coordinates placed on the relaxed lattice. An SQS cell is measured against
its unrelaxed SQS supercell. The simple-random cell of the same database row
is measured against its unrelaxed rock-salt supercell, relaxed to 0.05 eV/Å.
Chalcogenides are left out of the written comparison.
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
TABLES = REPO / "data" / "tables"
OUTPUTS = REPO / "outputs"
METRIC_PATH = REPO / "lattice_distortion.py"
SQS_SUPERCELLS = REPO / "data" / "structures" / "sqs" / "supercells"
SQS_RELAXED = REPO / "data" / "structures" / "sqs" / "relaxed-0.05eV"
RANDOM_SUPERCELLS = REPO / "data" / "structures" / "rock-salt" / "supercells"
RANDOM_RELAXED = REPO / "data" / "structures" / "rock-salt" / "relaxed-0.05eV"
CATALOG = REPO / "data" / "hec-dataset-v1.0-rock-salt.csv"

COMPARISON_FIELDS = [
    "row",
    "formula",
    "material",
    "n_atoms",
    "mean_abs_pct_sqs",
    "mean_abs_pct_ca_sqs",
    "mean_abs_pct_cc_sqs",
    "mean_abs_pct_aa_sqs",
    "n_pairs_sqs",
    "mean_abs_pct_random",
    "mean_abs_pct_ca_random",
    "mean_abs_pct_cc_random",
    "mean_abs_pct_aa_random",
    "n_pairs_random",
    "delta_sqs_minus_random",
    "delta_ca",
    "delta_cc",
    "delta_aa",
]

MATERIAL_ORDER = ("oxide", "carbide", "nitride", "carbonitride", "chalcogenide")
MATERIAL_COLOR = {
    "oxide": "#c45c26",
    "carbide": "#2f6f9f",
    "nitride": "#3d7a4a",
    "carbonitride": "#6b4c9a",
    "chalcogenide": "#a33b5a",
}
CHALCOGENS = {"S", "Se", "Te"}
ROW_PATTERN = re.compile(r"row\d+")


def load_metric():
    spec = importlib.util.spec_from_file_location("lattice_distortion", METRIC_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {METRIC_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row_id(path: Path) -> str:
    match = ROW_PATTERN.search(path.name)
    if match is None:
        raise ValueError(f"no row id in {path.name}")
    return match.group(0)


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


def material_type(anions: set[str]) -> str:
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


def load_catalog(anions: set[str]) -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    with CATALOG.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            key = Path(record["supercell_file"]).stem
            row = row_id(Path(record["supercell_file"]))
            formula = json.loads(record["Sorted Json formula"])
            records[row] = {
                "structure_key": key,
                "formula": formula_label(formula, anions),
                "material": material_type(set(formula.get("B", {}))),
            }
    return records


def finished_sqs_rows() -> dict[str, tuple[Path, Path]]:
    """Rows whose SQS supercell and relaxed cell are both on disk."""
    supercells = {row_id(path): path for path in SQS_SUPERCELLS.glob("*.vasp")}
    relaxed = {row_id(path): path for path in SQS_RELAXED.glob("*.vasp")}
    return {
        row: (supercells[row], relaxed[row])
        for row in sorted(set(supercells) & set(relaxed), key=lambda name: int(name[3:]))
    }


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
    catalog = load_catalog(set(metric.ANIONS))
    pairs = finished_sqs_rows()
    rows: list[dict[str, str]] = []
    missing_random: list[str] = []
    for index, (row, (sqs_cell, sqs_relaxed)) in enumerate(pairs.items(), start=1):
        info = catalog[row]
        random_key = info["structure_key"]
        random_cell = RANDOM_SUPERCELLS / f"{random_key}.vasp"
        random_relaxed = RANDOM_RELAXED / f"{random_key}_relaxed.vasp"
        if not random_cell.is_file() or not random_relaxed.is_file():
            missing_random.append(row)
            continue
        summary_sqs, _bins = metric.measure_pair(sqs_cell, sqs_relaxed)
        summary_random, _bins = metric.measure_pair(random_cell, random_relaxed)
        record = {
            "row": row,
            "formula": info["formula"],
            "material": info["material"],
            "n_atoms": str(summary_sqs["n_atoms"]),
        }
        record.update(metric_side(summary_sqs, "sqs"))
        record.update(metric_side(summary_random, "random"))
        for name, left, right in (
            ("delta_sqs_minus_random", "mean_abs_pct_sqs", "mean_abs_pct_random"),
            ("delta_ca", "mean_abs_pct_ca_sqs", "mean_abs_pct_ca_random"),
            ("delta_cc", "mean_abs_pct_cc_sqs", "mean_abs_pct_cc_random"),
            ("delta_aa", "mean_abs_pct_aa_sqs", "mean_abs_pct_aa_random"),
        ):
            record[name] = fmt(float(record[left]) - float(record[right]))
        rows.append(record)
        print(
            f"  {index}/{len(pairs)} {row}: "
            f"sqs={record['mean_abs_pct_sqs']} random={record['mean_abs_pct_random']}"
        )
    if missing_random:
        print("Missing random cells: " + ", ".join(missing_random))
    pending = sorted(set(row_id(path) for path in SQS_SUPERCELLS.glob("*.vasp")) - set(pairs))
    if pending:
        print("SQS supercells without a relaxed cell: " + ", ".join(pending))
    return rows


def drop_chalcogenides(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    kept = [row for row in rows if row["material"] != "chalcogenide"]
    dropped = [row["row"] for row in rows if row["material"] == "chalcogenide"]
    if dropped:
        print(f"Excluded {len(dropped)} chalcogenides: {', '.join(dropped)}")
    return kept


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary_row(rows: list[dict[str, str]]) -> dict[str, str]:
    sqs = np.array([float(row["mean_abs_pct_sqs"]) for row in rows])
    random = np.array([float(row["mean_abs_pct_random"]) for row in rows])
    delta = sqs - random
    record = {
        "n_structures": str(len(rows)),
        "mean_sqs": fmt(float(sqs.mean())),
        "median_sqs": fmt(float(np.median(sqs))),
        "min_sqs": fmt(float(sqs.min())),
        "max_sqs": fmt(float(sqs.max())),
        "mean_random": fmt(float(random.mean())),
        "median_random": fmt(float(np.median(random))),
        "min_random": fmt(float(random.min())),
        "max_random": fmt(float(random.max())),
        "mean_delta_sqs_minus_random": fmt(float(delta.mean())),
        "median_delta": fmt(float(np.median(delta))),
        "min_delta": fmt(float(delta.min())),
        "max_delta": fmt(float(delta.max())),
        "n_sqs_higher": str(int(np.sum(delta > 1e-6))),
        "n_sqs_lower": str(int(np.sum(delta < -1e-6))),
        "n_unchanged": str(int(np.sum(np.abs(delta) <= 1e-6))),
    }
    for suffix in ("ca", "cc", "aa"):
        left = np.array([float(row[f"mean_abs_pct_{suffix}_sqs"]) for row in rows])
        right = np.array([float(row[f"mean_abs_pct_{suffix}_random"]) for row in rows])
        record[f"mean_{suffix}_sqs"] = fmt(float(left.mean()))
        record[f"mean_{suffix}_random"] = fmt(float(right.mean()))
        record[f"mean_delta_{suffix}"] = fmt(float((left - right).mean()))
    return record


def plot_comparison(rows: list[dict[str, str]], path: Path) -> None:
    x_values = np.array([float(row["mean_abs_pct_random"]) for row in rows])
    y_values = np.array([float(row["mean_abs_pct_sqs"]) for row in rows])
    labels = [row["material"] for row in rows]
    figure, axis = plt.subplots(figsize=(5.6, 5.6))
    low = float(min(x_values.min(), y_values.min()) - 0.15)
    high = float(max(x_values.max(), y_values.max()) + 0.15)
    axis.plot([low, high], [low, high], color="0.65", linewidth=1, zorder=1)
    for name in MATERIAL_ORDER:
        chosen = np.array([label == name for label in labels])
        if not np.any(chosen):
            continue
        axis.scatter(
            x_values[chosen],
            y_values[chosen],
            s=28,
            color=MATERIAL_COLOR[name],
            alpha=0.85,
            label=name,
            zorder=3,
        )
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Simple random, 0.05 eV/Å")
    axis.set_ylabel("SQS")
    axis.set_title("Mean absolute percent distortion within 6 Å")
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    metric = load_metric()
    print(f"Finished SQS rows: {len(finished_sqs_rows())}")
    rows = drop_chalcogenides(measure_all(metric))
    if not rows:
        raise SystemExit("No paired structures to compare")
    TABLES.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    comparison_path = TABLES / "sqs_vs_random.csv"
    summary_path = TABLES / "sqs_vs_random_summary.csv"
    figure_path = OUTPUTS / "sqs_vs_random_distortion.png"
    write_csv(comparison_path, COMPARISON_FIELDS, rows)
    summary = summary_row(rows)
    write_csv(summary_path, list(summary), [summary])
    plot_comparison(rows, figure_path)
    print(f"Wrote {comparison_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {figure_path}")
    print(
        "Mean absolute percent: "
        f"sqs={summary['mean_sqs']}, random={summary['mean_random']}, "
        f"delta={summary['mean_delta_sqs_minus_random']}"
    )


if __name__ == "__main__":
    main()
