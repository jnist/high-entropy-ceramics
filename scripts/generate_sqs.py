"""Generate rock-salt SQS supercells with icet.

Reads ``data/hec-dataset-v1.0-rock-salt.csv`` and, for each
composition, builds the same conventional supercell used by the random cells in
``data/structures/rock-salt/supercells`` (about 400 atoms; 3x4x4 of the
8-atom Fm-3m cell when the sublattices are full). Site counts follow the same
largest-remainder rule as ``scripts/build_supercells.py``. icet then
anneals the occupation so the pair correlations match a fully random alloy.
Explicit vacancies (``X``) are part of that anneal and are removed before the
POSCAR is written. A sublattice that sums to less than one and has no ``X`` is
renormalised onto the full site count, as in the random cells.

The objective uses cation–cation and, where the anion sublattice is also
mixed, anion–anion and cation–anion pairs. ``--pair-shells`` (default 4) sets
how many fcc shells are included. Triplets are left out.

Requires ``icet`` and ``ase`` (``pip install icet ase``). One 384-atom cell
takes about a minute, so the full table is a few hours. ``sqs_score`` is the
van de Walle objective: a negative value means every pair shell out to some
radius matches the random alloy exactly, and a smaller value is a closer SQS.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO / "data" / "hec-dataset-v1.0-rock-salt.csv"
DEFAULT_OUTPUT_DIR = REPO / "data" / "structures" / "sqs" / "supercells"

# Matches MLIP relax/build_supercells.py. The conventional Fm-3m cell has
# four cation (4a) sites and four anion (4b) sites.
TARGET_ATOMS = 400
ATOM_COUNT_TOLERANCE = 50
SITES_PER_SUBLATTICE = 4
VACANCY = "X"
SEED = 42

# TiC (mp-631). Carbides, nitrides, and oxides use this lattice. Chalcogenides
# start from the larger cell used for the random supercells.
CARBIDE_A = 4.328
CHALCOGENIDE_A = 5.2
CHALCOGENS = frozenset({"S", "Se", "Te"})

CATION_BASIS = (
    (0.0, 0.0, 0.0),
    (0.5, 0.5, 0.0),
    (0.5, 0.0, 0.5),
    (0.0, 0.5, 0.5),
)
ANION_BASIS = (
    (0.5, 0.0, 0.0),
    (0.0, 0.5, 0.0),
    (0.0, 0.0, 0.5),
    (0.5, 0.5, 0.5),
)


def normalize_fractions(fracs: dict[str, float]) -> dict[str, float]:
    """Renormalise fractions, after rounding to 4 d.p., so they sum to 1."""
    rounded = {el: round(float(v), 4) for el, v in fracs.items()}
    total = sum(rounded.values())
    if total <= 0:
        raise ValueError(f"Composition has no positive fractions: {fracs}")
    return {el: v / total for el, v in rounded.items()}


def fractions_to_counts(fracs: dict[str, float], n_sites: int) -> dict[str, int]:
    """Largest-remainder counts that sum to ``n_sites``.

    Same rule as ``MLIP relax/build_supercells.py``, including the
    insertion-order tie break, so an SQS and the random cell of the same row
    carry the same number of atoms of each element.
    """
    fracs = normalize_fractions(fracs)
    raw = {el: v * n_sites for el, v in fracs.items()}
    floored = {el: int(math.floor(v)) for el, v in raw.items()}
    remainder = n_sites - sum(floored.values())
    by_frac = sorted(
        raw.items(),
        key=lambda kv: kv[1] - math.floor(kv[1]),
        reverse=True,
    )
    for i in range(remainder):
        floored[by_frac[i % len(by_frac)][0]] += 1
    return {el: n for el, n in floored.items() if n > 0}


def concentrations_from_counts(counts: dict[str, int]) -> dict[str, float]:
    """Per-sublattice fractions that icet's integer round-trip reproduces."""
    n_sites = sum(counts.values())
    conc = {el: n / n_sites for el, n in counts.items()}
    if abs(sum(conc.values()) - 1.0) > 1e-8:
        raise RuntimeError(f"Concentrations do not sum to 1: {conc}")
    recovered = {el: int(round(n_sites * c)) for el, c in conc.items()}
    for el, c in conc.items():
        exact = n_sites * c
        if abs(exact - round(exact)) > 1e-6:
            raise RuntimeError(
                f"{el} fraction {c} is not an integer count on {n_sites} sites"
            )
    if recovered != counts:
        raise RuntimeError(
            f"Count round-trip failed: requested {counts}, got {recovered}"
        )
    return conc


def is_chalcogenide(composition: dict[str, dict[str, float]]) -> bool:
    for fracs in composition.values():
        if CHALCOGENS & fracs.keys():
            return True
    return False


def lattice_constant(composition: dict[str, dict[str, float]]) -> float:
    if is_chalcogenide(composition):
        return CHALCOGENIDE_A
    return CARBIDE_A


def occupied_sites_per_cell(composition: dict[str, dict[str, float]]) -> float:
    """Occupied sites in one conventional cell after explicit vacancies go."""
    total = 0.0
    for label in ("A", "B"):
        vac = composition.get(label, {}).get(VACANCY, 0.0)
        total += SITES_PER_SUBLATTICE * (1.0 - vac)
    return total


def find_replication(
    target_atoms: int,
    sites_per_cell: float,
    a: float,
) -> tuple[int, int, int]:
    """``(nx, ny, nz)`` for the conventional cell, copied from the random builder.

    Within 50 atoms of ``target_atoms``, the more cubic real-space box wins.
    Equal scores keep the first triple in ``nx, ny, nz`` order, which is why a
    filled rock-salt cell is 3x4x4 rather than 4x4x3.
    """
    lengths = (a, a, a)
    volume = float(a**3)
    ideal_cells = max(1.0, target_atoms / sites_per_cell)
    target_side = (ideal_cells * volume) ** (1 / 3)
    seed = tuple(max(1, round(target_side / length)) for length in lengths)

    max_dim = max(seed) + 4
    max_dim = max(max_dim, int(round(ideal_cells ** (1 / 3))) + 6)

    best: tuple[int, int, int] | None = None
    best_score: tuple[float, float, float, int] | None = None
    for nx in range(1, max_dim + 1):
        for ny in range(1, max_dim + 1):
            for nz in range(1, max_dim + 1):
                n_cells = nx * ny * nz
                n_atoms = n_cells * sites_per_cell
                atom_err = abs(n_atoms - target_atoms)
                extents = (lengths[0] * nx, lengths[1] * ny, lengths[2] * nz)
                aspect = max(extents) / min(extents)
                score = (
                    max(0.0, atom_err - ATOM_COUNT_TOLERANCE),
                    aspect,
                    atom_err,
                    n_cells,
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best = (nx, ny, nz)
    if best is None:
        raise RuntimeError("Could not determine replication factors")
    return best


def pair_cutoff(a: float, n_shells: int) -> float:
    """Distance just past the n-th cation–cation shell.

    On the fcc sublattice shell ``n`` lies at ``a * sqrt(n / 2)``. The pad of
    ``0.02 a`` includes that shell and stops short of the next one.
    """
    if n_shells < 1:
        raise ValueError(f"pair shells must be positive, got {n_shells}")
    return a * (math.sqrt(n_shells / 2.0) + 0.02)


def plan_row(
    composition: dict[str, dict[str, float]],
    *,
    repeat: tuple[int, int, int] | None,
    target_atoms: int,
) -> dict:
    """Cell, site counts, and active-sublattice concentrations for one row."""
    if "A" not in composition or "B" not in composition:
        raise ValueError("Rock-salt formula must have A and B sublattices")
    a = lattice_constant(composition)
    if repeat is None:
        repeat = find_replication(
            target_atoms, occupied_sites_per_cell(composition), a
        )
    n_sites = SITES_PER_SUBLATTICE * repeat[0] * repeat[1] * repeat[2]
    counts = {
        "A": fractions_to_counts(composition["A"], n_sites),
        "B": fractions_to_counts(composition["B"], n_sites),
    }
    active = {}
    for label, sub_counts in counts.items():
        if len(sub_counts) > 1:
            active[label] = concentrations_from_counts(sub_counts)
    return {
        "a": a,
        "repeat": repeat,
        "n_sites": n_sites,
        "counts": counts,
        "active": active,
    }


def conventional_cell(a: float, cation: str, anion: str):
    """8-atom Fm-3m cell with the same basis as the random-cell builder."""
    from ase import Atoms

    symbols = [cation] * len(CATION_BASIS) + [anion] * len(ANION_BASIS)
    scaled = list(CATION_BASIS) + list(ANION_BASIS)
    return Atoms(
        symbols,
        scaled_positions=scaled,
        cell=[a, a, a],
        pbc=True,
    )


def sublattice_letters(cluster_space, primitive, counts: dict[str, dict[str, int]]) -> dict[str, str]:
    """Map our A/B labels onto the letters icet prints for the cluster space."""
    remaining = {label: set(sub_counts) for label, sub_counts in counts.items()}
    mapping: dict[str, str] = {}
    for sublattice in cluster_space.get_sublattices(primitive):
        symbols = set(sublattice.chemical_symbols)
        matched = [label for label, wanted in remaining.items() if symbols == wanted]
        if len(matched) != 1:
            raise RuntimeError(
                f"Could not match icet sublattice {sublattice.symbol} {sorted(symbols)} "
                f"to {remaining}"
            )
        mapping[matched[0]] = sublattice.symbol
        del remaining[matched[0]]
    if remaining:
        raise RuntimeError(f"Unmatched sublattices: {remaining}")
    return mapping


def sqs_score(
    cluster_space,
    structure,
    target_concentrations: dict,
    optimality_weight: float,
) -> tuple[float, float]:
    """Van de Walle objective and the largest cluster-vector mismatch."""
    import numpy as np
    from icet.tools.structure_generation import _get_sqs_cluster_vector
    from mchammer.calculators import compare_cluster_vectors

    actual = np.asarray(cluster_space.get_cluster_vector(structure), dtype=float)
    target = np.asarray(
        _get_sqs_cluster_vector(cluster_space, target_concentrations),
        dtype=float,
    )
    score = float(
        compare_cluster_vectors(
            cv_1=actual,
            cv_2=target,
            as_list=cluster_space.as_list,
            optimality_weight=optimality_weight,
            tol=1e-5,
        )
    )
    max_abs = max(abs(a - b) for a, b in zip(actual, target))
    return score, max_abs


def generate_row(
    row_number: int,
    composition: dict[str, dict[str, float]],
    output_path: Path,
    *,
    repeat: tuple[int, int, int] | None,
    target_atoms: int,
    pair_shells: int,
    n_steps: int | None,
    seed: int,
    t_start: float,
    t_stop: float,
    optimality_weight: float,
) -> dict:
    from ase.io import write
    from icet import ClusterSpace
    from icet.tools.structure_generation import generate_sqs_from_supercells

    spec = plan_row(composition, repeat=repeat, target_atoms=target_atoms)
    cutoff = pair_cutoff(spec["a"], pair_shells)
    counts = spec["counts"]
    cation = next(iter(counts["A"]))
    anion = next(iter(counts["B"]))

    conventional = conventional_cell(spec["a"], cation, anion)
    chemical_symbols = [list(counts["A"]) for _ in CATION_BASIS] + [
        list(counts["B"]) for _ in ANION_BASIS
    ]
    cluster_space = ClusterSpace(
        conventional,
        [cutoff],
        chemical_symbols,
    )
    letters = sublattice_letters(cluster_space, conventional, counts)
    target_concentrations = {
        letters[label]: spec["active"][label]
        for label in spec["active"]
    }

    nx, ny, nz = spec["repeat"]
    supercell = conventional.repeat((nx, ny, nz))
    n_atoms_cell = len(supercell)
    if n_atoms_cell != 2 * spec["n_sites"]:
        raise RuntimeError(
            f"Supercell has {n_atoms_cell} sites, expected {2 * spec['n_sites']}"
        )
    mapped = sum(
        len(sublattice.indices)
        for sublattice in cluster_space.get_sublattices(supercell)
    )
    if mapped != n_atoms_cell:
        raise RuntimeError(
            f"icet mapped {mapped} of {n_atoms_cell} supercell sites onto the primitive cell"
        )

    steps = n_steps if n_steps is not None else 500 * n_atoms_cell
    row_seed = seed + row_number
    started = time.perf_counter()
    if target_concentrations:
        sqs = generate_sqs_from_supercells(
            cluster_space=cluster_space,
            supercells=[supercell],
            target_concentrations=target_concentrations,
            n_steps=steps,
            T_start=t_start,
            T_stop=t_stop,
            optimality_weight=optimality_weight,
            random_seed=row_seed,
        )
        score, max_abs = sqs_score(
            cluster_space, sqs, target_concentrations, optimality_weight
        )
    else:
        # Both sublattices are a single species. There is nothing to anneal.
        sqs = supercell
        score, max_abs = 0.0, 0.0
    elapsed = time.perf_counter() - started

    # Score the cell while vacancies are still explicit sites, then drop them
    # so the POSCAR is a structure an MLIP can relax.
    keep = [i for i, atom in enumerate(sqs) if atom.symbol != VACANCY]
    written = sqs[keep]
    order = sorted(range(len(written)), key=lambda i: written[i].symbol)
    written = written[order]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write(output_path, written, format="vasp", direct=True, vasp5=True)

    symbol_counts = Counter(atom.symbol for atom in written)
    formula = "".join(f"{el}{symbol_counts[el]}" for el in sorted(symbol_counts))

    summary = {
        "row": row_number,
        "output": str(output_path),
        "lattice_a_A": spec["a"],
        "repeat_conventional": list(spec["repeat"]),
        "pair_shells": pair_shells,
        "pair_cutoff_A": cutoff,
        "n_crystallographic_sites": n_atoms_cell,
        "n_atoms": len(written),
        "counts": counts,
        "formula": formula,
        "n_steps": steps if target_concentrations else 0,
        "seed": row_seed,
        "T_start": t_start,
        "T_stop": t_stop,
        "optimality_weight": optimality_weight,
        "sqs_score": score,
        "max_abs_cluster_vector_error": max_abs,
        "n_cluster_vector_components": len(cluster_space),
        "seconds": round(elapsed, 3),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_rows(spec: str) -> set[int]:
    """Parse ``473,482,560-570`` into a set of row numbers."""
    selected: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            selected.update(range(int(start_s), int(end_s) + 1))
        else:
            selected.add(int(part))
    return selected


def parse_repeat(values: list[int] | None) -> tuple[int, int, int] | None:
    if values is None:
        return None
    if len(values) != 3 or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError("--repeat needs three positive integers")
    return (values[0], values[1], values[2])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate icet SQS supercells for the rock-salt dataset."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--rows",
        type=str,
        default=None,
        help="Row numbers to build, e.g. 473,482,560-570. Default: every row.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        nargs=3,
        default=None,
        metavar=("NX", "NY", "NZ"),
        help="Conventional-cell repeats. Default: the ~400-atom cell of the random supercells.",
    )
    parser.add_argument(
        "--target-atoms",
        type=int,
        default=TARGET_ATOMS,
        help="Atom target used to pick the supercell when --repeat is not set.",
    )
    parser.add_argument(
        "--pair-shells",
        type=int,
        default=4,
        help="Cation–cation fcc shells included in the SQS objective (default: 4).",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Monte Carlo trial steps. Default: 500 per crystallographic site.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--t-start", type=float, default=5.0)
    parser.add_argument("--t-stop", type=float, default=0.001)
    parser.add_argument("--optimality-weight", type=float, default=1.0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild a row even if its POSCAR is already in the output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the cell and site counts without running the anneal.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print the Monte Carlo progress from icet.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    repeat = parse_repeat(args.repeat)
    rows = load_rows(args.csv)
    if args.rows is not None:
        selected = parse_rows(args.rows)
        rows = [row for row in rows if int(row["row"]) in selected]
        missing = selected - {int(row["row"]) for row in rows}
        if missing:
            raise SystemExit(f"Rows not in {args.csv.name}: {sorted(missing)}")
    if not rows:
        raise SystemExit(f"No rows to build in {args.csv}")

    if not args.dry_run:
        from icet.input_output.logging_tools import set_log_config

        set_log_config(level="INFO" if args.verbose else "WARNING")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict] = []
    n_ok = n_skip = n_err = 0

    for row in rows:
        row_number = int(row["row"])
        composition = json.loads(row["Sorted Json formula"])
        output_path = args.output_dir / f"row{row_number}_rock-salt_sqs.vasp"
        if output_path.is_file() and not args.overwrite and not args.dry_run:
            n_skip += 1
            print(f"row {row_number}: skip, {output_path.name} exists")
            log_rows.append({"row": row_number, "status": "skip", "output": str(output_path)})
            continue
        try:
            spec = plan_row(
                composition,
                repeat=repeat,
                target_atoms=args.target_atoms,
            )
            spec["cutoff"] = pair_cutoff(spec["a"], args.pair_shells)
            if args.dry_run:
                n_vacancy = spec["counts"]["A"].get(VACANCY, 0) + spec["counts"]["B"].get(VACANCY, 0)
                n_atoms = 2 * spec["n_sites"] - n_vacancy
                print(
                    f"row {row_number}: a={spec['a']}  repeat={spec['repeat']}  "
                    f"atoms={n_atoms}  counts={spec['counts']}"
                )
                n_ok += 1
                continue

            print(
                f"row {row_number}: anneal {spec['repeat']} conventional cells, "
                f"a={spec['a']} A, cutoff={spec['cutoff']:.3f} A",
                flush=True,
            )
            summary = generate_row(
                row_number,
                composition,
                output_path,
                repeat=repeat,
                target_atoms=args.target_atoms,
                pair_shells=args.pair_shells,
                n_steps=args.n_steps,
                seed=args.seed,
                t_start=args.t_start,
                t_stop=args.t_stop,
                optimality_weight=args.optimality_weight,
            )
            n_ok += 1
            print(
                f"row {row_number}: {summary['n_atoms']} atoms  "
                f"score={summary['sqs_score']:.4f}  "
                f"max|dGamma|={summary['max_abs_cluster_vector_error']:.4f}  "
                f"{summary['seconds']:.1f}s  {output_path.name}",
                flush=True,
            )
            log_rows.append({"status": "ok", **summary})
        except Exception as exc:
            n_err += 1
            print(f"row {row_number}: ERROR {exc}")
            log_rows.append({"row": row_number, "status": "error", "message": str(exc)})

    if not args.dry_run:
        log_path = args.output_dir / "sqs_log.csv"
        fieldnames: list[str] = []
        for entry in log_rows:
            for key in entry:
                if key not in fieldnames:
                    fieldnames.append(key)
        with log_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for entry in log_rows:
                flat = {}
                for key, value in entry.items():
                    if isinstance(value, (dict, list)):
                        flat[key] = json.dumps(value)
                    else:
                        flat[key] = value
                writer.writerow(flat)
        print(f"\n{n_ok} written, {n_skip} skipped, {n_err} failed. Log: {log_path}")
    else:
        print(f"\n{n_ok} rows planned, {n_err} failed")


if __name__ == "__main__":
    main()
