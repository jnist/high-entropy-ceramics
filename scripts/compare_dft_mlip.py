"""Compare pairwise lattice distortion of DFT cells and MLIP rock-salt relaxations.

The metric is measure_pair from lattice_distortion.py: the mean absolute
percent change of every pair distance inside 6 Å, with the ideal fractional
coordinates placed on the relaxed lattice. DFT published cells have no
unrelaxed supercell, so ideal sites are rebuilt on the relaxed cell and each
atom is assigned to one site. MLIP rows already have an ideal supercell.

A DFT cell is paired with an MLIP row only when both have the same elements
and every sublattice fraction differs by at most 0.03. The cells are different
supercells, so the table compares the metric, not the same atoms.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
METRIC_PATH = REPO / "lattice_distortion.py"
DFT_ROOT = REPO / "data" / "dft"
SUPERCELLS = REPO / "data" / "structures" / "rock-salt" / "supercells"
RELAXED = REPO / "data" / "structures" / "rock-salt" / "relaxed-0.1eV"
CATALOG = REPO / "data" / "hec-dataset-v1.0-rock-salt.csv"
OUTPUT_DIR = REPO / "data" / "tables"
FIGURE_DIR = REPO / "outputs"

FRACTION_TOLERANCE = 0.03
SNAP_FLAG_A = 0.8
ORTHOGONAL_COSINE = 0.15
FAMILY_ORDER = ("oxides", "carbides", "nitrides", "carbonitrides", "chalcogenides")
FAMILY_COLOR = {
    "oxides": "#c45c26",
    "carbides": "#2f6f9f",
    "nitrides": "#3d7a4a",
}

COMPARISON_FIELDS = [
    "family",
    "dft_file",
    "element_counts",
    "n_atoms",
    "dft_mean_abs_pct",
    "dft_mean_abs_pct_ca",
    "dft_mean_abs_pct_cc",
    "dft_mean_abs_pct_aa",
    "dft_n_pairs",
    "dft_n_pairs_ca",
    "dft_n_pairs_cc",
    "dft_n_pairs_aa",
    "mlip_row",
    "mlip_file",
    "mlip_n_atoms",
    "mlip_mean_abs_pct",
    "mlip_mean_abs_pct_ca",
    "mlip_mean_abs_pct_cc",
    "mlip_mean_abs_pct_aa",
    "mlip_n_pairs",
    "mlip_n_pairs_ca",
    "mlip_n_pairs_cc",
    "mlip_n_pairs_aa",
    "mlip_minus_dft",
    "mlip_minus_dft_ca",
    "mlip_minus_dft_cc",
    "mlip_minus_dft_aa",
    "snap_max_A",
    "note",
]
FORMULA_FIELDS = [
    "formula",
    "mlip_row",
    "n_dft",
    "dft_mean_abs_pct",
    "dft_min_abs_pct",
    "dft_max_abs_pct",
    "mlip_mean_abs_pct",
    "mlip_minus_dft_mean",
    "dft_mean_abs_pct_ca",
    "dft_min_abs_pct_ca",
    "dft_max_abs_pct_ca",
    "mlip_mean_abs_pct_ca",
    "mlip_minus_dft_mean_ca",
    "dft_mean_abs_pct_cc",
    "dft_min_abs_pct_cc",
    "dft_max_abs_pct_cc",
    "mlip_mean_abs_pct_cc",
    "mlip_minus_dft_mean_cc",
    "dft_mean_abs_pct_aa",
    "dft_min_abs_pct_aa",
    "dft_max_abs_pct_aa",
    "mlip_mean_abs_pct_aa",
    "mlip_minus_dft_mean_aa",
]


def load_metric():
    spec = importlib.util.spec_from_file_location("lattice_distortion", METRIC_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {METRIC_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def consecutive_counts(symbols: np.ndarray) -> tuple[list[str], list[int]]:
    names: list[str] = []
    counts: list[int] = []
    for symbol in symbols:
        text = str(symbol)
        if names and names[-1] == text:
            counts[-1] += 1
        else:
            names.append(text)
            counts.append(1)
    return names, counts


def element_count_label(symbols: np.ndarray) -> str:
    names, counts = consecutive_counts(symbols)
    return " ".join(f"{name}{count}" for name, count in zip(names, counts, strict=True))


def site_fractions(symbols: np.ndarray, anions: set[str]) -> dict[str, float]:
    """Fraction of each element on its own rock-salt sublattice."""
    cation = [str(symbol) for symbol in symbols if str(symbol) not in anions]
    anion = [str(symbol) for symbol in symbols if str(symbol) in anions]
    if not cation or not anion:
        raise ValueError("structure is missing a cation or anion sublattice")
    fractions: dict[str, float] = {}
    for group in (cation, anion):
        for element in set(group):
            fractions[element] = group.count(element) / len(group)
    return fractions


def catalog_fractions(formula: dict, anions: set[str]) -> dict[str, float]:
    """Sublattice fractions from a database formula. Vacancies are kept."""
    fractions: dict[str, float] = {}
    for sublattice in formula.values():
        if not isinstance(sublattice, dict):
            continue
        for element, fraction in sublattice.items():
            fractions[str(element)] = fractions.get(str(element), 0.0) + float(fraction)
    if not any(element in anions for element in fractions):
        raise ValueError(f"formula has no anion: {formula}")
    return fractions


def formula_label(fractions: dict[str, float], anions: set[str]) -> str:
    cations = sorted(element for element in fractions if element not in anions and element != "X")
    anion_names = sorted(element for element in fractions if element in anions)
    cation_values = [fractions[element] for element in cations]
    equiatomic = len(cations) > 0 and max(cation_values) - min(cation_values) < 1e-6
    if equiatomic:
        cation_text = "(" + ",".join(cations) + ")" if len(cations) > 1 else cations[0]
    else:
        cation_text = "(" + ",".join(f"{element}{fractions[element]:.4g}" for element in cations) + ")"
    if len(anion_names) == 1 and abs(fractions[anion_names[0]] - 1.0) < 1e-6:
        anion_text = anion_names[0]
    else:
        anion_text = "(" + ",".join(f"{element}{fractions[element]:.4g}" for element in anion_names) + ")"
    return cation_text + anion_text


def load_catalog(anions: set[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with CATALOG.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            formula = json.loads(record["Sorted Json formula"])
            supercell_name = record["supercell_file"]
            stem = Path(supercell_name).stem
            rows.append(
                {
                    "row": stem.split("_", 1)[0],
                    "supercell": SUPERCELLS / supercell_name,
                    "relaxed": RELAXED / f"{stem}_relaxed.vasp",
                    "fractions": catalog_fractions(formula, anions),
                    "formula": formula_label(catalog_fractions(formula, anions), anions),
                }
            )
    return rows


def match_row(
    fractions: dict[str, float], catalog: list[dict[str, object]]
) -> dict[str, object] | None:
    best: dict[str, object] | None = None
    best_score: float | None = None
    for candidate in catalog:
        candidate_fractions = candidate["fractions"]
        assert isinstance(candidate_fractions, dict)
        if set(candidate_fractions) != set(fractions):
            continue
        diffs = [
            abs(float(candidate_fractions[element]) - fractions[element]) for element in fractions
        ]
        if max(diffs) > FRACTION_TOLERANCE + 1e-9:
            continue
        score = float(sum(diffs))
        if best_score is None or score < best_score:
            best = candidate
            best_score = score
    return best


def orthogonal_sites(repeats: np.ndarray) -> np.ndarray:
    axes = [np.arange(2 * int(repeat)) / (2 * int(repeat)) for repeat in repeats]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return grid.reshape(-1, 3)


# Primitive rock-salt directions, before normalization: (0,1,1), (1,0,1), (1,1,0).
PRIMITIVE_DIRS = np.array(
    [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=float
)
PRIMITIVE_DIRS /= np.linalg.norm(PRIMITIVE_DIRS, axis=1)[:, None]


def primitive_supercell_sites(lattice: np.ndarray, n_atoms: int, cube_edge: float) -> np.ndarray | None:
    """Sites for a supercell built on the two-atom primitive vectors.

    Lattice vector i is n_i times one primitive vector. Cations sit on
    (i/n1, j/n2, k/n3). Anions are shifted by half a primitive cell,
    (1/(2 n1), 1/(2 n2), 1/(2 n3)).
    """
    primitive_length = cube_edge / np.sqrt(2.0)
    lengths = np.linalg.norm(lattice, axis=1)
    units = lattice / lengths[:, None]
    repeats = np.maximum(np.rint(lengths / primitive_length).astype(int), 1)
    if int(np.prod(repeats)) * 2 != n_atoms:
        return None
    alignment = np.abs(units @ PRIMITIVE_DIRS.T)
    if float(alignment.max(axis=1).min()) < 0.95:
        return None
    if len(set(alignment.argmax(axis=1).tolist())) != 3:
        return None
    axes = [np.arange(int(repeat)) / int(repeat) for repeat in repeats]
    cations = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    anions = np.mod(cations + 0.5 / repeats.astype(float), 1.0)
    return np.vstack([cations, anions])


def ideal_sites(lattice: np.ndarray, n_atoms: int) -> np.ndarray:
    volume = abs(float(np.linalg.det(lattice)))
    cube_edge = (8.0 * volume / n_atoms) ** (1.0 / 3.0)
    lengths = np.linalg.norm(lattice, axis=1)
    units = lattice / lengths[:, None]
    cosines = [
        abs(float(np.dot(units[0], units[1]))),
        abs(float(np.dot(units[0], units[2]))),
        abs(float(np.dot(units[1], units[2]))),
    ]
    repeats = np.maximum(np.rint(lengths / cube_edge).astype(int), 1)
    if max(cosines) < ORTHOGONAL_COSINE and int(np.prod(repeats)) * 8 == n_atoms:
        return orthogonal_sites(repeats)
    primitive = primitive_supercell_sites(lattice, n_atoms, cube_edge)
    if primitive is not None:
        return primitive
    raise ValueError(
        f"no rock-salt site grid for {n_atoms} atoms "
        f"(repeats {repeats.tolist()}, max |cos| {max(cosines):.3f})"
    )


def family_of(path: Path) -> str:
    return path.relative_to(DFT_ROOT).parts[0]


def assign_sites(
    fracs: np.ndarray, sites: np.ndarray, lattice: np.ndarray
) -> tuple[np.ndarray, float]:
    if len(sites) != len(fracs):
        raise ValueError(f"site count {len(sites)} != atom count {len(fracs)}")
    delta = fracs[:, None, :] - sites[None, :, :]
    delta -= np.round(delta)
    distance = np.linalg.norm(delta @ lattice, axis=-1)
    atom_index, site_index = linear_sum_assignment(distance)
    order = np.argsort(atom_index)
    chosen = distance[atom_index[order], site_index[order]]
    nearest = sites[site_index[order]]
    # Keep the site on the same periodic image as the relaxed atom. Wrapping
    # both into [0, 1) independently moves a boundary atom by a lattice vector.
    delta = nearest - fracs
    delta -= np.round(delta)
    return fracs + delta, float(chosen.max())


def write_poscar(
    path: Path, lattice: np.ndarray, symbols: np.ndarray, fracs: np.ndarray
) -> None:
    names, counts = consecutive_counts(symbols)
    lines = ["ideal rock-salt sites on the relaxed lattice", "1.0"]
    for row in lattice:
        lines.append("  " + "  ".join(f"{value:.16f}" for value in row))
    lines.append("  ".join(names))
    lines.append("  ".join(str(count) for count in counts))
    lines.append("Direct")
    for frac in fracs:
        lines.append("  " + "  ".join(f"{value:.16f}" for value in frac))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value: float) -> str:
    return f"{value:.6f}"


def metric_fields(summary: dict[str, object], prefix: str) -> dict[str, str]:
    return {
        f"{prefix}_mean_abs_pct": fmt(float(summary["mean_abs_pct"])),
        f"{prefix}_mean_abs_pct_ca": fmt(float(summary["mean_abs_pct_ca"])),
        f"{prefix}_mean_abs_pct_cc": fmt(float(summary["mean_abs_pct_cc"])),
        f"{prefix}_mean_abs_pct_aa": fmt(float(summary["mean_abs_pct_aa"])),
        f"{prefix}_n_pairs": str(summary["n_pairs"]),
        f"{prefix}_n_pairs_ca": str(summary["n_pairs_ca"]),
        f"{prefix}_n_pairs_cc": str(summary["n_pairs_cc"]),
        f"{prefix}_n_pairs_aa": str(summary["n_pairs_aa"]),
        f"{prefix}_n_atoms": str(summary["n_atoms"]),
    }


def difference_fields(row: dict[str, str]) -> dict[str, str]:
    if row["mlip_mean_abs_pct"] == "":
        return {
            "mlip_minus_dft": "",
            "mlip_minus_dft_ca": "",
            "mlip_minus_dft_cc": "",
            "mlip_minus_dft_aa": "",
        }
    pairs = {
        "mlip_minus_dft": ("mlip_mean_abs_pct", "dft_mean_abs_pct"),
        "mlip_minus_dft_ca": ("mlip_mean_abs_pct_ca", "dft_mean_abs_pct_ca"),
        "mlip_minus_dft_cc": ("mlip_mean_abs_pct_cc", "dft_mean_abs_pct_cc"),
        "mlip_minus_dft_aa": ("mlip_mean_abs_pct_aa", "dft_mean_abs_pct_aa"),
    }
    return {
        name: fmt(float(row[mlip_key]) - float(row[dft_key]))
        for name, (mlip_key, dft_key) in pairs.items()
    }


def dft_paths() -> list[Path]:
    paths = [path for path in DFT_ROOT.rglob("*.vasp") if path.is_file()]

    def sort_key(path: Path) -> tuple[int, str]:
        family = family_of(path)
        order = FAMILY_ORDER.index(family) if family in FAMILY_ORDER else len(FAMILY_ORDER)
        return order, path.relative_to(DFT_ROOT).as_posix()

    return sorted(paths, key=sort_key)


def measure_dft(metric, path: Path, ideal_dir: Path) -> tuple[dict[str, object], float]:
    lattice, symbols, fracs = metric.read_poscar(path)
    sites = ideal_sites(lattice, len(symbols))
    ideal_fracs, snap_max = assign_sites(fracs, sites, lattice)
    ideal_path = ideal_dir / f"{path.parent.name}__{path.stem}_ideal.vasp"
    write_poscar(ideal_path, lattice, symbols, ideal_fracs)
    summary, _bins = metric.measure_pair(ideal_path, path)
    return summary, snap_max


def measure_mlip(metric, matched: dict[str, object]) -> dict[str, object]:
    supercell = matched["supercell"]
    relaxed = matched["relaxed"]
    assert isinstance(supercell, Path) and isinstance(relaxed, Path)
    if not supercell.is_file() or not relaxed.is_file():
        raise FileNotFoundError(f"missing MLIP pair for {matched['row']}")
    summary, _bins = metric.measure_pair(supercell, relaxed)
    return summary


def blank_mlip() -> dict[str, str]:
    return {
        "mlip_row": "",
        "mlip_file": "",
        "mlip_n_atoms": "",
        "mlip_mean_abs_pct": "",
        "mlip_mean_abs_pct_ca": "",
        "mlip_mean_abs_pct_cc": "",
        "mlip_mean_abs_pct_aa": "",
        "mlip_n_pairs": "",
        "mlip_n_pairs_ca": "",
        "mlip_n_pairs_cc": "",
        "mlip_n_pairs_aa": "",
    }


def build_rows(metric) -> list[dict[str, str]]:
    anions = set(metric.ANIONS)
    catalog = load_catalog(anions)
    mlip_cache: dict[str, dict[str, object]] = {}
    rows: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="dft_ideal_") as temporary:
        ideal_dir = Path(temporary)
        for path in dft_paths():
            lattice, symbols, _fracs = metric.read_poscar(path)
            del lattice
            fractions = site_fractions(symbols, anions)
            matched = match_row(fractions, catalog)
            summary, snap_max = measure_dft(metric, path, ideal_dir)
            row = {
                "family": family_of(path),
                "dft_file": path.relative_to(DFT_ROOT).as_posix(),
                "element_counts": element_count_label(symbols),
                "snap_max_A": f"{snap_max:.4f}",
                "note": "",
            }
            row.update(metric_fields(summary, "dft"))
            row["n_atoms"] = row.pop("dft_n_atoms")
            if matched is None:
                row.update(blank_mlip())
                row["note"] = "no MLIP row within 0.03 site fraction"
            else:
                row_id = str(matched["row"])
                if row_id not in mlip_cache:
                    mlip_cache[row_id] = measure_mlip(metric, matched)
                mlip_summary = mlip_cache[row_id]
                row["mlip_row"] = row_id
                row["mlip_file"] = Path(str(matched["relaxed"])).name
                row.update(metric_fields(mlip_summary, "mlip"))
                row["formula"] = str(matched["formula"])
            if snap_max > SNAP_FLAG_A:
                flag = f"ideal-site snap exceeds {SNAP_FLAG_A:.1f} A"
                row["note"] = f"{row['note']}; {flag}" if row["note"] else flag
            row.update(difference_fields(row))
            rows.append(row)
            print(
                f"{row['dft_file']}: dft={row['dft_mean_abs_pct']} "
                f"mlip={row['mlip_mean_abs_pct'] or '-'} snap={row['snap_max_A']} A"
            )
    shared = defaultdict(int)
    for row in rows:
        if row["mlip_row"]:
            shared[row["mlip_row"]] += 1
    for row in rows:
        if row["mlip_row"] and shared[row["mlip_row"]] > 1:
            shared_note = "several DFT cells share this MLIP row"
            row["note"] = f"{row['note']}; {shared_note}" if row["note"] else shared_note
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def formula_summary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["mlip_row"]:
            grouped[row["mlip_row"]].append(row)
    summary_rows: list[dict[str, str]] = []
    for group in grouped.values():
        record: dict[str, str] = {
            "formula": group[0]["formula"],
            "mlip_row": group[0]["mlip_row"],
            "n_dft": str(len(group)),
        }
        for suffix, mlip_key in (
            ("", "mlip_mean_abs_pct"),
            ("_ca", "mlip_mean_abs_pct_ca"),
            ("_cc", "mlip_mean_abs_pct_cc"),
            ("_aa", "mlip_mean_abs_pct_aa"),
        ):
            values = np.array([float(item[f"dft_mean_abs_pct{suffix}"]) for item in group])
            mlip_value = float(group[0][mlip_key])
            record[f"dft_mean_abs_pct{suffix}"] = fmt(float(values.mean()))
            record[f"dft_min_abs_pct{suffix}"] = fmt(float(values.min()))
            record[f"dft_max_abs_pct{suffix}"] = fmt(float(values.max()))
            record[mlip_key] = fmt(mlip_value)
            record[f"mlip_minus_dft_mean{suffix}"] = fmt(mlip_value - float(values.mean()))
        summary_rows.append(record)
    return sorted(summary_rows, key=lambda item: item["formula"])


def plot_comparison(rows: list[dict[str, str]], path: Path) -> None:
    matched = [row for row in rows if row["mlip_mean_abs_pct"]]
    figure, axis = plt.subplots(figsize=(5.6, 5.6))
    for family in FAMILY_ORDER:
        group = [row for row in matched if row["family"] == family]
        if not group:
            continue
        axis.scatter(
            [float(row["dft_mean_abs_pct"]) for row in group],
            [float(row["mlip_mean_abs_pct"]) for row in group],
            s=46,
            color=FAMILY_COLOR[family],
            label=family,
            zorder=3,
        )
    values = [
        float(row[key])
        for row in matched
        for key in ("dft_mean_abs_pct", "mlip_mean_abs_pct")
    ]
    margin = 0.2
    low = min(values) - margin
    high = max(values) + margin
    axis.plot([low, high], [low, high], color="0.65", linewidth=1, zorder=1)
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.xaxis.set_major_locator(plt.MultipleLocator(0.5))
    axis.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("DFT mean absolute percent")
    axis.set_ylabel("MLIP mean absolute percent")
    axis.set_title("Lattice distortion within 6 Å")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    metric = load_metric()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_rows(metric)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = OUTPUT_DIR / "dft_vs_mlip.csv"
    formula_path = OUTPUT_DIR / "dft_vs_mlip_by_formula.csv"
    figure_path = FIGURE_DIR / "dft_vs_mlip.png"
    write_csv(comparison_path, COMPARISON_FIELDS, rows)
    write_csv(formula_path, FORMULA_FIELDS, formula_summary(rows))
    plot_comparison(rows, figure_path)
    matched = sum(1 for row in rows if row["mlip_row"])
    flagged = sum(1 for row in rows if float(row["snap_max_A"]) > SNAP_FLAG_A)
    print(f"Wrote {comparison_path}")
    print(f"Wrote {formula_path}")
    print(f"Wrote {figure_path}")
    print(f"{len(rows)} DFT cells, {matched} matched, {flagged} snap flags")


if __name__ == "__main__":
    main()
