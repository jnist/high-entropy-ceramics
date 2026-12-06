"""Ten random decorations for each MLIP row in the DFT comparison table.

Uses the same prototype, replication, and site counts as
``scripts/build_supercells.py``. Only the random seed changes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
from ase.io import write
from pymatgen.io.ase import AseAtomsAdaptor

REPO = Path(__file__).resolve().parents[1]
BUILDER = REPO / "scripts" / "build_supercells.py"
COMPARISON = REPO / "data" / "tables" / "dft_vs_mlip.csv"
OUT_DIR = REPO / "data" / "structures" / "ensemble" / "supercells"
N_CONFIGS = 10


def load_builder():
    spec = importlib.util.spec_from_file_location("build_supercells", BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BUILDER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_supercells"] = module
    spec.loader.exec_module(module)
    return module


def mlip_row_indices(comparison: pd.DataFrame) -> list[int]:
    labels = comparison["mlip_row"].dropna().astype(str).str.strip()
    labels = labels[labels.ne("") & labels.str.lower().ne("nan")]
    indices = sorted({int(label.removeprefix("row")) for label in labels})
    return indices


def main() -> None:
    builder = load_builder()
    comparison = pd.read_csv(COMPARISON)
    indices = mlip_row_indices(comparison)
    dataset = pd.read_csv(builder.CSV_PATH, encoding=builder.CSV_ENCODING)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict] = []

    for row_index in indices:
        row = dataset.loc[row_index]
        composition = builder.json.loads(row["Sorted Json formula"])
        prototype_name = builder._clean_name(row["prototype_name"])
        raw_formula = row["prototype_formula"]
        prototype_formula = (
            builder.ast.literal_eval(raw_formula)
            if isinstance(raw_formula, str)
            else None
        )
        spec = builder.find_spec(prototype_name, prototype_formula, composition)
        if spec is None:
            raise NotImplementedError(
                f"row {row_index}: prototype '{prototype_name}' is not registered"
            )

        prototype, sub_map = builder.build_prototype(spec)
        n_sublattice = builder.sublattice_sizes(prototype, sub_map)
        sites_per_cell = builder.occupied_sites_per_cell(n_sublattice, composition)
        replication = builder.find_replication(
            builder.TARGET_ATOMS, sites_per_cell, prototype.lattice
        )
        safe_name = (
            prototype_name.replace(" ", "-").replace("/", "-").replace("\\", "-")
        )

        for config in range(N_CONFIGS):
            seed = builder.SEED + 1000 * row_index + config
            structure = builder.build_supercell(
                spec, composition, replication, seed=seed
            )
            out_name = f"row{row_index:03d}_{safe_name}_cfg{config:02d}.vasp"
            out_path = OUT_DIR / out_name
            atoms = AseAtomsAdaptor.get_atoms(structure)
            write(out_path, atoms, format="vasp", sort=True, direct=True)
            log_rows.append(
                {
                    "mlip_row": f"row{row_index:03d}",
                    "config": config,
                    "seed": seed,
                    "prototype": prototype_name,
                    "replication": "x".join(str(n) for n in replication),
                    "n_atoms": len(structure),
                    "composition": structure.composition.formula,
                    "output": out_name,
                }
            )
            print(
                f"row{row_index:03d}  cfg{config:02d}  seed={seed}  "
                f"atoms={len(structure)}  {structure.composition.formula}"
            )

    log_path = OUT_DIR / "ensemble_log.csv"
    pd.DataFrame(log_rows).to_csv(log_path, index=False)
    print(f"\nWrote {len(log_rows)} structures to {OUT_DIR}")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
