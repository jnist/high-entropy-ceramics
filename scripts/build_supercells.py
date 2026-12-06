"""Build disordered supercells from data/hec-dataset-v1.0.csv for MLIP relax.

The released rock-salt POSCARs follow ``data/hec-dataset-v1.0-rock-salt.csv``.
Ten of those formulas are not at the same index in the 717-row table
(rows 573, 595, 611, 612, 614, 615, 617, 619, 620, and 621).

Reads each row in the CSV, looks up the prototype crystal structure, replicates
it to ~TARGET_ATOMS atoms, then randomly distributes the row's composition as
closely as the supercell size allows (vacancies marked ``X`` are realised by
removing sites) and writes a POSCAR file.
"""

from __future__ import annotations

import ast
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import write
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

REPO = Path(__file__).resolve().parents[1]
BASE_DIR = REPO
CSV_PATH = REPO / "data" / "hec-dataset-v1.0.csv"
CSV_ENCODING = "utf-8-sig"
OUTPUT_DIR = REPO / "data" / "structures" / "rock-salt" / "supercells"
LOG_PATH = REPO / "data" / "tables" / "supercells_log.csv"
PROTOTYPE_STRUCTURES_DIR = REPO / "data" / "prototype-structures"

TARGET_ATOMS = 400
ATOM_COUNT_TOLERANCE = 50  # prefer cubic shape when within this of TARGET_ATOMS
SEED = 42
VACANCY_SYMBOL = "X"
CHALCOGEN_ANIONS = frozenset({"S", "Se", "Te"})

# Noble-gas placeholders. Distinct symbols are needed for every Wyckoff
# position so that we can recover which prototype sublattice each generated
# site belongs to. Noble gases never appear in the CSV compositions.
PLACEHOLDERS = [
    "He", "Ne", "Ar", "Kr", "Xe", "Rn",
    "Og", "At", "Fr", "Ra", "Np", "Pu",
]


@dataclass
class PrototypeSpec:
    """Crystallographic description of one prototype variant.

    Each entry in ``sites`` is ``(sublattice_label, frac_coord)`` for one
    representative atom of a Wyckoff orbit. ``formula_match`` (optional)
    disambiguates prototypes that share a name but use different formula
    unit conventions in the CSV (e.g. Spinel A B2 C4 vs A3 B4).

    When ``mp_structure_id`` is set, the unit cell is built from the exported
    Materials Project conventional cell in ``prototype_structures/``; see the
    per-prototype comment and ``notes`` field for the MP id and stability.
    """

    spacegroup: str
    lattice: Lattice
    sites: list[tuple[str, list[float]]]
    formula_match: dict[str, int] | None = None
    notes: str = ""
    mp_structure_id: str | None = None
    # When set, ``find_spec`` picks this entry only if ``composition_matches``
    # returns True for the row composition (e.g. chalcogenide rock-salts).
    selector: str | None = None

    def n_wyckoff(self) -> int:
        return len(self.sites)


# Crystallographic data for every prototype that appears in the CSV.
# Each entry is tied to a Materials Project conventional cell (E_above_hull=0
# when available) exported under prototype_structures/.
# When a sublattice spans more than one Wyckoff orbit, give the same
# sublattice label multiple times.
PROTOTYPES: dict[str, list[PrototypeSpec]] = {
    "rock-salt": [
        # TiC (mp-631), Fm-3m. Use the carbide lattice constant (~4.33 A)
        # rather than NaCl (~5.59 A) so HE carbides/nitrides/oxides start
        # near a realistic equilibrium volume for MLIP relaxation.
        PrototypeSpec(
            spacegroup="Fm-3m",
            lattice=Lattice.cubic(4.328),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0, 0, 0.5]),
                   ],
            notes="TiC (mp-631), Fm-3m, a=4.328 A",
            # Built from spacegroup + lattice above (not NaCl mp-22862).
            mp_structure_id=None,
        ),
        # HE rock-salt chalcogenides (S/Se/Te). The carbide lattice is far too
        # small (~47% volume expansion during failed relaxations). Start near
        # the median post-relax lattice (~4.91 A) with headroom (a=5.2 A).
        PrototypeSpec(
            spacegroup="Fm-3m",
            lattice=Lattice.cubic(5.2),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0, 0, 0.5]),
                   ],
            notes=(
                "Rock-salt chalcogenide prototype, Fm-3m, a=5.2 A "
                "(~1.20x TiC; tuned from failed MLIP relax median final a)"
            ),
            mp_structure_id=None,
            selector="chalcogenide",
        ),
    ],
    "fluorite": [
        # MP reference: CeO2 (mp-20194), Fm-3m, E_hull=0.
        PrototypeSpec(
            spacegroup="Fm-3m",
            lattice=Lattice.cubic(5.4675),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0.25, 0.75, 0.75]),
                   ],
            notes="CeO2 (mp-20194), Fm-3m, E_hull=0",
            mp_structure_id="mp-20194",
        )
    ],
    "Perovskite - Cubic": [
        # MP reference: SrTiO3 (mp-5229), Pm-3m, E_hull=0.
        PrototypeSpec(
            spacegroup="Pm-3m",
            lattice=Lattice.cubic(3.9127),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0.5, 0.5, 0.5]),
                   ("C", [0.5, 0, 0.5]),
                   ],
            formula_match={"A": 1, "B": 1, "C": 3},
            notes="SrTiO3 (mp-5229), Pm-3m, E_hull=0",
            mp_structure_id="mp-5229",
        )
    ],
    "Perovskite -Orthorhombic": [
        # MP reference: LaMnO3 (mp-aaacpepo), Pnma, E_hull=0.1682 eV/atom (lowest-Pnma polymorph).
        PrototypeSpec(
            spacegroup="Pnma",
            lattice=Lattice.orthorhombic(5.5635, 5.5652, 8.0317),
            sites=[
                   ("A", [0.502584, 0.006511, 0.25]),
                   ("B", [0.5, 0.5, 0]),
                   ("C", [0.501362, 0.495571, 0.25]),
                   ("C", [0.696708, 0.803468, 0.000712]),
                   ],
            formula_match={"A": 1, "B": 1, "C": 3},
            notes="LaMnO3 (mp-aaacpepo), Pnma, E_hull=0.1682 eV/atom (lowest-Pnma polymorph)",
            mp_structure_id="mp-aaacpepo",
        )
    ],
    "Spinel - Ternary": [
        # MP reference: MgAl2O4 (mp-3536), Fd-3m, E_hull=0.
        PrototypeSpec(
            spacegroup="Fd-3m",
            lattice=Lattice.cubic(8.0804),
            sites=[
                   ("A", [0.25, 0.75, 0.75]),
                   ("B", [0.625, 0.375, 0.375]),
                   ("C", [0.861279, 0.361279, 0.361279]),
                   ],
            formula_match={"A": 1, "B": 2, "C": 4},
            notes="MgAl2O4 (mp-3536), Fd-3m, E_hull=0",
            mp_structure_id="mp-3536",
        )
    ],
    "Spinel -Binary": [
        # MP reference: Co3O4 (mp-18748), Fd-3m, E_hull=0.0105 eV/atom (lowest-Fd-3m polymorph).
        PrototypeSpec(
            spacegroup="Fd-3m",
            lattice=Lattice.cubic(8.0459),
            sites=[
                   ("A", [0.25, 0.75, 0.25]),
                   ("A", [0.375, 0.375, 0.125]),
                   ("B", [0.861946, 0.361946, 0.861946]),
                   ],
            formula_match={"A": 3, "B": 4},
            notes="Co3O4 (mp-18748), Fd-3m, E_hull=0.0105 eV/atom (lowest-Fd-3m polymorph)",
            mp_structure_id="mp-18748",
        )
    ],
    "pyrochlore": [
        # MP reference: Y2Ti2O7 (mp-5373), Fd-3m, E_hull=0.0109 eV/atom (lowest-Fd-3m polymorph).
        PrototypeSpec(
            spacegroup="Fd-3m",
            lattice=Lattice.cubic(10.1018),
            sites=[
                   ("A", [0.375, 0.875, 0.125]),
                   ("B", [0.875, 0.875, 0.125]),
                   ("C", [0.25, 0.045075, 0.25]),
                   ("C", [0.25, 0.75, 0.25]),
                   ],
            notes="Y2Ti2O7 (mp-5373), Fd-3m, E_hull=0.0109 eV/atom (lowest-Fd-3m polymorph)",
            mp_structure_id="mp-5373",
        )
    ],
    "AlB2": [
        # MP reference: AlB2 (mp-944), P6/mmm, E_hull=0.0168 eV/atom (lowest-P6/mmm polymorph).
        PrototypeSpec(
            spacegroup="P6/mmm",
            lattice=Lattice.hexagonal(2.9914, 3.2625),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0.666667, 0.333333, 0.5]),
                   ],
            notes="AlB2 (mp-944), P6/mmm, E_hull=0.0168 eV/atom (lowest-P6/mmm polymorph)",
            mp_structure_id="mp-944",
        )
    ],
    "LaB6": [
        # MP reference: LaB6 (mp-2680), Pm-3m, E_hull=0.
        PrototypeSpec(
            spacegroup="Pm-3m",
            lattice=Lattice.cubic(4.1526),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0.800122, 0.5, 0.5]),
                   ],
            notes="LaB6 (mp-2680), Pm-3m, E_hull=0",
            mp_structure_id="mp-2680",
        )
    ],
    "LaB4": [
        # MP reference: LaB4 (mp-7283), P4/mbm, E_hull=0.
        PrototypeSpec(
            spacegroup="P4/mbm",
            lattice=Lattice.tetragonal(7.3197, 4.1876),
            sites=[
                   ("A", [0.183774, 0.683774, 0]),
                   ("B", [0.327116, 0.461216, 0.5]),
                   ("B", [0, 0, 0.206399]),
                   ("B", [0.588813, 0.088813, 0.5]),
                   ],
            notes="LaB4 (mp-7283), P4/mbm, E_hull=0",
            mp_structure_id="mp-7283",
        )
    ],
    "TiS2": [
        # MP reference: TiS2 1T (mp-2156), P-3m1, E_hull=0.
        PrototypeSpec(
            spacegroup="P-3m1",
            lattice=Lattice.hexagonal(3.4257, 18.0518),
            sites=[
                   ("A", [0, 0, 0]),
                   ("A", [0, 0, 0.337294]),
                   ("B", [0.333333, 0.666667, 0.077667]),
                   ("B", [0.333333, 0.666667, 0.414895]),
                   ("B", [0.333333, 0.666667, 0.741092]),
                   ],
            notes="TiS2 1T (mp-2156), P-3m1, E_hull=0",
            mp_structure_id="mp-2156",
        )
    ],
    "NbSi2": [
        # MP reference: NbSi2 (mp-2478), P6_222, E_hull=0.
        PrototypeSpec(
            spacegroup="P6_222",
            lattice=Lattice.hexagonal(4.8062, 6.5864),
            sites=[
                   ("A", [0, 0.5, 0.166667]),
                   ("B", [0.841843, 0.683686, 0.5]),
                   ],
            notes="NbSi2 (mp-2478), P6_222, E_hull=0",
            mp_structure_id="mp-2478",
        )
    ],
    "NaCoO2": [
        # MP reference: NaCoO2 (mp-867515), P6_3/mmc, E_hull=0.0139 eV/atom (lowest-P6_3/mmc polymorph).
        PrototypeSpec(
            spacegroup="P6_3/mmc",
            lattice=Lattice.hexagonal(2.8772, 10.3899),
            sites=[
                   ("A", [0.666667, 0.333333, 0.25]),
                   ("B", [0, 0, 0.5]),
                   ("C", [0.333333, 0.666667, 0.404821]),
                   ],
            notes="NaCoO2 (mp-867515), P6_3/mmc, E_hull=0.0139 eV/atom (lowest-P6_3/mmc polymorph)",
            mp_structure_id="mp-867515",
        )
    ],
    "KCoO2": [
        # MP reference: KCoO2 (mp-867515), P6_3/mmc, E_hull=0.0139 eV/atom (lowest-P6_3/mmc polymorph); no KCoO2 on MP; isostructural P6_3/mmc framework from NaCoO2.
        PrototypeSpec(
            spacegroup="P6_3/mmc",
            lattice=Lattice.hexagonal(2.8772, 10.3899),
            sites=[
                   ("A", [0.666667, 0.333333, 0.25]),
                   ("B", [0, 0, 0.5]),
                   ("C", [0.333333, 0.666667, 0.404821]),
                   ],
            notes="KCoO2 (mp-867515), P6_3/mmc, E_hull=0.0139 eV/atom (lowest-P6_3/mmc polymorph); no KCoO2 on MP; isostructural P6_3/mmc framework from NaCoO2",
            mp_structure_id="mp-867515",
        )
    ],
    "CoCl2": [
        # MP reference: CoCl2 (mp-23240), R-3m, E_hull=0.
        PrototypeSpec(
            spacegroup="R-3m",
            lattice=Lattice.hexagonal(3.5479, 17.7753),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0.666667, 0.333333, 0.074151]),
                   ],
            notes="CoCl2 (mp-23240), R-3m, E_hull=0",
            mp_structure_id="mp-23240",
        )
    ],
    "Half-Heusler": [
        # MP reference: MgNiSb (mp-15778), F-43m, E_hull=0.
        PrototypeSpec(
            spacegroup="F-43m",
            lattice=Lattice.cubic(6.034),
            sites=[
                   ("A", [0.5, 0, 0]),
                   ("B", [0.75, 0.25, 0.75]),
                   ("C", [0, 0, 0]),
                   ],
            notes="MgNiSb (mp-15778), F-43m, E_hull=0",
            mp_structure_id="mp-15778",
        )
    ],
    "rutile": [
        # MP reference: TiO2 rutile (mp-2657), P4_2/mnm, E_hull=0.0436 eV/atom (lowest-P4_2/mnm polymorph).
        PrototypeSpec(
            spacegroup="P4_2/mnm",
            lattice=Lattice.tetragonal(4.5998, 2.9592),
            sites=[
                   ("A", [0.5, 0.5, 0]),
                   ("B", [0.695679, 0.695679, 0.5]),
                   ],
            notes="TiO2 rutile (mp-2657), P4_2/mnm, E_hull=0.0436 eV/atom (lowest-P4_2/mnm polymorph)",
            mp_structure_id="mp-2657",
        )
    ],
    "Wurtzite": [
        # MP reference: ZnO (mp-2133), P6_3mc, E_hull=0.
        PrototypeSpec(
            spacegroup="P6_3mc",
            lattice=Lattice.hexagonal(3.2374, 5.2221),
            sites=[
                   ("A", [0.666667, 0.333333, 0.500592]),
                   ("B", [0.666667, 0.333333, 0.879718]),
                   ],
            notes="ZnO (mp-2133), P6_3mc, E_hull=0",
            mp_structure_id="mp-2133",
        )
    ],
    "Pyrite": [
        # MP reference: FeS2 (mp-226), Pa-3, E_hull=0.0101 eV/atom (lowest-Pa-3 polymorph).
        PrototypeSpec(
            spacegroup="Pa-3",
            lattice=Lattice.cubic(5.3968),
            sites=[
                   ("A", [0, 0.5, 0.5]),
                   ("B", [0.385380, 0.114620, 0.885380]),
                   ],
            notes="FeS2 (mp-226), Pa-3, E_hull=0.0101 eV/atom (lowest-Pa-3 polymorph)",
            mp_structure_id="mp-226",
        )
    ],
    "pa-3": [
        # MP reference: FeS2 (pa-3 alias) (mp-226), Pa-3, E_hull=0.0101 eV/atom (lowest-Pa-3 polymorph).
        PrototypeSpec(
            spacegroup="Pa-3",
            lattice=Lattice.cubic(5.3968),
            sites=[
                   ("A", [0, 0.5, 0.5]),
                   ("B", [0.385380, 0.114620, 0.885380]),
                   ],
            notes="FeS2 (pa-3 alias) (mp-226), Pa-3, E_hull=0.0101 eV/atom (lowest-Pa-3 polymorph)",
            mp_structure_id="mp-226",
        )
    ],
    "roquesite": [
        # MP reference: CuInS2 (mp-22736), I-42d, E_hull=0.
        PrototypeSpec(
            spacegroup="I-42d",
            lattice=Lattice.tetragonal(5.5204, 11.1262),
            sites=[
                   ("B", [0.5, 0.5, 0]),
                   ("A", [0.5, 0, 0.75]),
                   ("C", [0.278803, 0.25, 0.625]),
                   ],
            notes="CuInS2 (mp-22736), I-42d, E_hull=0",
            mp_structure_id="mp-22736",
        )
    ],
    "Cu2S": [
        # MP reference: Cu2S high-T (mp-12087), Fm-3m, E_hull=0.0943 eV/atom (lowest-Fm-3m polymorph); anti-fluorite high-T polymorph.
        PrototypeSpec(
            spacegroup="Fm-3m",
            lattice=Lattice.cubic(5.553),
            sites=[
                   ("A", [0.25, 0.25, 0.75]),
                   ("B", [0, 0, 0]),
                   ],
            notes="Cu2S high-T (mp-12087), Fm-3m, E_hull=0.0943 eV/atom (lowest-Fm-3m polymorph); anti-fluorite high-T polymorph",
            mp_structure_id="mp-12087",
        )
    ],
    "Nb5Si3": [
        # MP reference: Nb5Si3 (mp-13686), I4/mcm, E_hull=0.
        PrototypeSpec(
            spacegroup="I4/mcm",
            lattice=Lattice.tetragonal(6.6012, 11.9271),
            sites=[
                   ("A", [0.833633, 0.666367, 0.351185]),
                   ("A", [0.5, 0.5, 0]),
                   ("B", [0.128461, 0.628461, 0.5]),
                   ("B", [0.5, 0.5, 0.25]),
                   ],
            notes="Nb5Si3 (mp-13686), I4/mcm, E_hull=0",
            mp_structure_id="mp-13686",
        )
    ],
    "MAX": [
        # MP reference: Ti3AlC2 (mp-3747), P6_3/mmc, E_hull=0; 211 MAX phase; CSV M4AC3 stoichiometry mapped to A/B/C sublattices.
        PrototypeSpec(
            spacegroup="P6_3/mmc",
            lattice=Lattice.hexagonal(3.0716, 18.624),
            sites=[
                   ("A", [0.666667, 0.333333, 0.372603]),
                   ("A", [0, 0, 0.5]),
                   ("B", [0, 0, 0.75]),
                   ("C", [0.333333, 0.666667, 0.430539]),
                   ],
            notes="Ti3AlC2 (mp-3747), P6_3/mmc, E_hull=0; 211 MAX phase; CSV M4AC3 stoichiometry mapped to A/B/C sublattices",
            mp_structure_id="mp-3747",
        )
    ],
    "MnPS3": [
        # MP reference: MnPS3 (mp-8613), C2/m, E_hull=0.
        PrototypeSpec(
            spacegroup="C2/m",
            lattice=Lattice.from_parameters(6.0762, 10.5146, 7.0529, 90.0, 106.479, 90.0),
            sites=[
                   ("A", [0.5, 0.833229, 0]),
                   ("B", [0.946228, 0, 0.837795]),
                   ("C", [0.759460, 0.161318, 0.760898]),
                   ("C", [0.756421, 0, 0.239072]),
                   ],
            notes="MnPS3 (mp-8613), C2/m, E_hull=0",
            mp_structure_id="mp-8613",
        )
    ],
    "Gd2SiO5": [
        # MP reference: Gd2SiO5 (mp-542831), P2_1/c, E_hull=0.
        PrototypeSpec(
            spacegroup="P2_1/c",
            lattice=Lattice.from_parameters(6.7448, 7.0465, 9.1392, 90.0, 107.449, 90.0),
            sites=[
                   ("A", [0.415833, 0.853530, 0.113738]),
                   ("A", [0.234168, 0.375667, 0.525842]),
                   ("B", [0.459826, 0.412855, 0.202291]),
                   ("C", [0.642882, 0.568927, 0.204683]),
                   ("C", [0.253299, 0.542348, 0.134559]),
                   ("C", [0.5075, 0.362173, 0.384989]),
                   ("C", [0.447802, 0.231202, 0.095255]),
                   ("C", [0.051474, 0.620225, 0.383168]),
                   ],
            notes="Gd2SiO5 (mp-542831), P2_1/c, E_hull=0",
            mp_structure_id="mp-542831",
        )
    ],
    "Gd2Si2O7": [
        # MP reference: Gd2Si2O7 (mp-16461), P2_1/c, E_hull=0.0302 eV/atom (lowest-P2_1/c polymorph).
        PrototypeSpec(
            spacegroup="P2_1/c",
            lattice=Lattice.from_parameters(6.623, 6.7485, 12.7287, 90.0, 108.156, 90.0),
            sites=[
                   ("A", [0.157557, 0.670081, 0.348684]),
                   ("A", [0.472057, 0.888849, 0.637060]),
                   ("B", [0.711497, 0.581691, 0.388599]),
                   ("B", [0.896533, 0.828658, 0.585467]),
                   ("C", [0.663629, 0.394971, 0.457352]),
                   ("C", [0.783365, 0.6693, 0.645975]),
                   ("C", [0.128209, 0.905122, 0.661331]),
                   ("C", [0.801449, 0.518689, 0.287615]),
                   ("C", [0.907597, 0.777755, 0.968496]),
                   ("C", [0.724790, 0.484904, 0.049707]),
                   ("C", [0.502140, 0.776342, 0.831767]),
                   ],
            notes="Gd2Si2O7 (mp-16461), P2_1/c, E_hull=0.0302 eV/atom (lowest-P2_1/c polymorph)",
            mp_structure_id="mp-16461",
        )
    ],
    "garnet": [
        # MP reference: Y3Fe5O12 (mp-4704), Ia-3d, E_hull=0.0235 eV/atom (lowest-Ia-3d polymorph); both Fe Wyckoff orbits (16a + 24d) mapped to B sublattice.
        PrototypeSpec(
            spacegroup="Ia-3d",
            lattice=Lattice.cubic(12.56),
            sites=[
                   ("A", [0, 0.25, 0.125]),
                   ("B", [0, 0, 0.5]),
                   ("B", [0.375, 0.5, 0.75]),
                   ("C", [0.151141, 0.473963, 0.942986]),
                   ],
            formula_match={"A": 3, "B": 2, "C": 12},
            notes="Y3Fe5O12 (mp-4704), Ia-3d, E_hull=0.0235 eV/atom (lowest-Ia-3d polymorph); both Fe Wyckoff orbits (16a + 24d) mapped to B sublattice",
            mp_structure_id="mp-4704",
        )
    ],
    "LaTaO4": [
        # MP reference: LaTaO4 (mp-1202027), Pbca, E_hull=0.0221 eV/atom (lowest-Pbca polymorph).
        PrototypeSpec(
            spacegroup="Pbca",
            lattice=Lattice.orthorhombic(7.5693, 8.0035, 11.2164),
            sites=[
                   ("A", [0.746255, 0.374083, 0.025226]),
                   ("B", [0.996098, 0.120541, 0.251278]),
                   ("C", [0.746434, 0.132914, 0.308514]),
                   ("C", [0.066335, 0.125850, 0.4211]),
                   ("C", [0.000396, 0.377762, 0.251483]),
                   ("C", [0.575182, 0.874221, 0.580268]),
                   ],
            notes="LaTaO4 (mp-1202027), Pbca, E_hull=0.0221 eV/atom (lowest-Pbca polymorph)",
            mp_structure_id="mp-1202027",
        )
    ],
    "Perovskite - RP Layered": [
        # MP reference: La2CuO4 (mp-1077929), I4/mmm, E_hull=0.
        PrototypeSpec(
            spacegroup="I4/mmm",
            lattice=Lattice.tetragonal(3.9887, 12.5888),
            sites=[
                   ("A", [0.5, 0.5, 0.148424]),
                   ("B", [0, 0, 0]),
                   ("C", [0.5, 0, 0]),
                   ("C", [0, 0.5, 0.25]),
                   ],
            notes="La2CuO4 (mp-1077929), I4/mmm, E_hull=0",
            mp_structure_id="mp-1077929",
        )
    ],
    "Tungsten Bronze": [
        # MP reference: BaNb2O6 (mp-2032699), Pbam, E_hull=0.
        PrototypeSpec(
            spacegroup="Pbam",
            lattice=Lattice.orthorhombic(3.9375, 6.1841, 10.51),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0.5, 0.452864, 0.847981]),
                   ("C", [0, 0.405683, 0.846842]),
                   ("C", [0.5, 0.111601, 0.806621]),
                   ("C", [0.5, 0.195569, 0.540087]),
                   ],
            notes="BaNb2O6 (mp-2032699), Pbam, E_hull=0",
            mp_structure_id="mp-2032699",
        )
    ],
    "NASICON": [
        # MP reference: LiZr2(PO4)3 (mp-541661), R-3c, E_hull=0.0178 eV/atom (lowest-R-3c polymorph).
        PrototypeSpec(
            spacegroup="R-3c",
            lattice=Lattice.hexagonal(8.826, 21.8195),
            sites=[
                   ("A", [0, 0, 0]),
                   ("B", [0.294143, 0, 0.25]),
                   ("B", [0, 0, 0.142281]),
                   ("C", [0.195107, 0.001873, 0.193023]),
                   ("C", [0.190791, 0.170274, 0.079907]),
                   ],
            notes="LiZr2(PO4)3 (mp-541661), R-3c, E_hull=0.0178 eV/atom (lowest-R-3c polymorph)",
            mp_structure_id="mp-541661",
        )
    ],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_fractions(frac_dict: dict[str, float]) -> dict[str, float]:
    """Renormalise input fractions (rounded to 4 d.p.) to sum to 1."""
    rounded = {el: round(v, 4) for el, v in frac_dict.items()}
    total = sum(rounded.values())
    if total <= 0:
        raise ValueError(f"Composition has no positive fractions: {frac_dict}")
    return {el: v / total for el, v in rounded.items()}


def fractions_to_counts(frac_dict: dict[str, float], n_sites: int) -> dict[str, int]:
    """Convert fractions to integer counts that sum to exactly n_sites.

    Uses the largest-remainder (Hamilton) method on the renormalised input
    fractions. Exact rational denominators are not required — counts are
    chosen to match the target composition as closely as possible for the
    available number of sites.
    """
    fracs = _normalize_fractions(frac_dict)
    raw = {el: v * n_sites for el, v in fracs.items()}
    floored = {el: int(math.floor(v)) for el, v in raw.items()}
    remainder = n_sites - sum(floored.values())
    by_frac = sorted(raw.items(), key=lambda kv: kv[1] - math.floor(kv[1]),
                     reverse=True)
    for i in range(remainder):
        floored[by_frac[i % len(by_frac)][0]] += 1
    return floored


# ---------------------------------------------------------------------------
# Prototype construction
# ---------------------------------------------------------------------------

def _clean_name(s: str) -> str:
    """Normalise whitespace in prototype names (the CSV uses a U+00A0
    non-breaking space inside ``Orthorhombic Perovskite``)."""
    return " ".join(str(s).split())


def is_rock_salt_chalcogenide(
    composition: dict[str, dict[str, float]] | None,
) -> bool:
    """True when the row places S, Se, or Te on any sublattice."""
    if not composition:
        return False
    for fracs in composition.values():
        if CHALCOGEN_ANIONS & fracs.keys():
            return True
    return False


def find_spec(
    prototype_name: str,
    prototype_formula: dict[str, int] | None,
    composition: dict[str, dict[str, float]] | None = None,
) -> PrototypeSpec | None:
    key = _clean_name(prototype_name)
    candidates = PROTOTYPES.get(key)
    if not candidates:
        return None

    if key == "rock-salt" and is_rock_salt_chalcogenide(composition):
        for spec in candidates:
            if spec.selector == "chalcogenide":
                return spec

    formula_matches = [
        spec
        for spec in candidates
        if spec.formula_match is None or spec.formula_match == prototype_formula
    ]
    if not formula_matches:
        formula_matches = candidates

    default_specs = [spec for spec in formula_matches if spec.selector is None]
    if default_specs:
        return default_specs[0]
    return formula_matches[0]


def _frac_dist(a: list[float], b: list[float]) -> float:
    da = np.abs(np.array(a) - np.array(b))
    da = np.minimum(da, 1 - da)
    return float(np.linalg.norm(da))


def _load_mp_structure(mp_id: str) -> Structure:
    path = PROTOTYPE_STRUCTURES_DIR / f"{mp_id}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Exported MP structure {mp_id} not found at {path}")
    return Structure.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _build_prototype_from_mp(spec: PrototypeSpec) -> tuple[Structure, dict[str, list[str]]]:
    """Label sublattices on a pre-exported MP conventional cell."""
    struct = _load_mp_structure(spec.mp_structure_id)
    sym = SpacegroupAnalyzer(struct, symprec=0.1).get_symmetrized_structure()
    orbits = sym.equivalent_sites
    if len(orbits) != spec.n_wyckoff():
        raise RuntimeError(
            f"MP structure {spec.mp_structure_id} has {len(orbits)} Wyckoff "
            f"orbits but spec defines {spec.n_wyckoff()}")

    placeholders = PLACEHOLDERS[: spec.n_wyckoff()]
    used: list[int] = []
    orbit_for_spec: list[int] = []
    for _, ref in spec.sites:
        best_i, best_d = None, 1e9
        for i, sites in enumerate(orbits):
            if i in used:
                continue
            c = sites[0].frac_coords
            d = _frac_dist(ref, list(c))
            if d < best_d:
                best_d, best_i = d, i
        if best_i is None or best_d > 0.05:
            raise RuntimeError(
                f"Could not match spec site {ref} to MP orbits "
                f"({spec.mp_structure_id})")
        used.append(best_i)
        orbit_for_spec.append(best_i)

    species: list[str] = []
    coords: list[list[float]] = []
    sub_map: dict[str, list[str]] = {}
    for (label, _), ph, oi in zip(spec.sites, placeholders, orbit_for_spec):
        sub_map.setdefault(label, []).append(ph)
        for site in orbits[oi]:
            species.append(ph)
            coords.append(list(site.frac_coords))
    return Structure(sym.lattice, species, coords), sub_map


def build_prototype(spec: PrototypeSpec) -> tuple[Structure, dict[str, list[str]]]:
    """Generate the base unit cell.

    Returns the structure and a mapping ``{sublattice_label -> [placeholder
    element symbols]}`` so that, after a supercell is made, we can locate all
    sites belonging to a given sublattice.
    """
    if spec.n_wyckoff() > len(PLACEHOLDERS):
        raise RuntimeError(
            f"Prototype needs {spec.n_wyckoff()} placeholders but only "
            f"{len(PLACEHOLDERS)} are defined")

    if spec.mp_structure_id is not None:
        return _build_prototype_from_mp(spec)

    placeholders = PLACEHOLDERS[: spec.n_wyckoff()]
    coords = [list(c) for _, c in spec.sites]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        struct = Structure.from_spacegroup(
            spec.spacegroup, spec.lattice, placeholders, coords)

    sub_map: dict[str, list[str]] = {}
    for (label, _), ph in zip(spec.sites, placeholders):
        sub_map.setdefault(label, []).append(ph)
    return struct, sub_map


def sublattice_sizes(structure: Structure,
                     sub_map: dict[str, list[str]]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for label, placeholders in sub_map.items():
        ph_set = set(placeholders)
        sizes[label] = sum(1 for site in structure if site.specie.symbol in ph_set)
    return sizes


# ---------------------------------------------------------------------------
# Replication
# ---------------------------------------------------------------------------

def occupied_sites_per_cell(n_sublattice: dict[str, int],
                            composition: dict[str, dict[str, float]]) -> float:
    """Expected occupied sites per unit cell after vacancy removal."""
    total = 0.0
    for label, n_sites in n_sublattice.items():
        vac_frac = composition.get(label, {}).get(VACANCY_SYMBOL, 0.0)
        total += n_sites * (1.0 - vac_frac)
    return total


def _cell_vector_lengths(lattice: Lattice) -> np.ndarray:
    """Length of each lattice vector (Å)."""
    return np.linalg.norm(lattice.matrix, axis=1)


def _physical_extents(lengths: np.ndarray,
                      replication: tuple[int, int, int]) -> np.ndarray:
    return lengths * np.asarray(replication, dtype=float)


def _replication_aspect_ratio(lengths: np.ndarray,
                            replication: tuple[int, int, int]) -> float:
    extents = _physical_extents(lengths, replication)
    return float(extents.max() / extents.min())


def find_replication(target_atoms: int,
                     sites_per_cell: float,
                     lattice: Lattice) -> tuple[int, int, int]:
    """Pick ``(nx, ny, nz)`` so total atoms are ~``target_atoms`` and the
    resulting supercell is as close to a cubic box as possible in real space.

    Replication factors alone are not enough: e.g. AlB2 needs ~133 cells for
    400 atoms, but ``1×7×19`` leaves one axis at ~3 Å while another is ~63 Å.
    We therefore search over integer triples and score by atom count plus the
    physical aspect ratio ``max(n_i * |a_i|) / min(n_i * |a_i|)``.
    """
    lengths = _cell_vector_lengths(lattice)
    ideal_cells = max(1.0, target_atoms / sites_per_cell)
    target_side = (ideal_cells * lattice.volume) ** (1 / 3)
    seed = tuple(max(1, round(target_side / L)) for L in lengths)

    max_dim = max(seed) + 4
    max_dim = max(max_dim, int(round(ideal_cells ** (1 / 3))) + 6)

    best: tuple[int, int, int] | None = None
    best_score: tuple[float, float, float] | None = None

    for nx in range(1, max_dim + 1):
        for ny in range(1, max_dim + 1):
            for nz in range(1, max_dim + 1):
                n_cells = nx * ny * nz
                n_atoms = n_cells * sites_per_cell
                atom_err = abs(n_atoms - target_atoms)
                aspect = _replication_aspect_ratio(lengths, (nx, ny, nz))
                # Within ~50 atoms of the target, favour a cubic real-space box.
                score = (max(0.0, atom_err - ATOM_COUNT_TOLERANCE),
                         aspect,
                         atom_err,
                         n_cells)
                if best_score is None or score < best_score:
                    best_score = score
                    best = (nx, ny, nz)

    if best is None:
        raise RuntimeError("Could not determine replication factors")
    return best


# ---------------------------------------------------------------------------
# Site assignment
# ---------------------------------------------------------------------------

def assign_sublattice(structure: Structure,
                      placeholders: list[str],
                      frac_dict: dict[str, float],
                      rng: np.random.Generator) -> list[int]:
    """Replace placeholder sites with real species (or mark vacancies).

    Returns the list of indices to drop from the structure (these get the
    vacancy symbol ``X`` and represent empty crystallographic sites).
    """
    ph_set = set(placeholders)
    indices = np.array([i for i, site in enumerate(structure)
                        if site.specie.symbol in ph_set])
    n_sites = len(indices)
    if n_sites == 0:
        raise RuntimeError(
            f"No sites found for placeholders {placeholders} in supercell")

    counts = fractions_to_counts(frac_dict, n_sites)

    pieces = [np.full(count, element, dtype=object)
              for element, count in counts.items() if count > 0]
    symbols = np.concatenate(pieces) if pieces else np.empty(0, dtype=object)
    if len(symbols) != n_sites:
        raise RuntimeError(
            f"Generated {len(symbols)} symbols for {n_sites} sites "
            f"(counts={counts})")

    rng.shuffle(symbols)
    site_order = rng.permutation(n_sites)

    to_remove: list[int] = []
    for site_idx, symbol in zip(indices[site_order], symbols):
        site_idx = int(site_idx)
        if str(symbol) == VACANCY_SYMBOL:
            to_remove.append(site_idx)
        else:
            structure[site_idx] = str(symbol)
    return to_remove


def build_supercell(spec: PrototypeSpec,
                    composition: dict[str, dict[str, float]],
                    replication: tuple[int, int, int],
                    seed: int) -> Structure:
    prototype, sub_map = build_prototype(spec)
    structure = prototype.copy()
    structure.make_supercell(list(replication))
    rng = np.random.default_rng(seed)

    to_remove: list[int] = []
    for label, placeholders in sub_map.items():
        if label not in composition:
            raise ValueError(
                f"Composition is missing sublattice '{label}' (prototype "
                f"requires {list(sub_map)})")
        to_remove.extend(
            assign_sublattice(structure, placeholders,
                              composition[label], rng))

    # Drop vacancy sites (they still hold their placeholder symbol).
    if to_remove:
        structure.remove_sites(sorted(set(to_remove)))

    # Sanity check: every remaining site must hold a real element.
    leftover_ph = {s.specie.symbol for s in structure} & set(PLACEHOLDERS)
    if leftover_ph:
        raise RuntimeError(
            f"Placeholders remain in supercell: {leftover_ph}")
    return structure


# ---------------------------------------------------------------------------
# Top-level row processing
# ---------------------------------------------------------------------------

def process_row(row: pd.Series,
                target_atoms: int = TARGET_ATOMS) -> dict:
    composition: dict[str, dict[str, float]] = json.loads(row["Sorted Json formula"])
    prototype_name = _clean_name(row["prototype_name"])

    raw_formula = row["prototype_formula"]
    prototype_formula = (ast.literal_eval(raw_formula)
                         if isinstance(raw_formula, str) else None)

    spec = find_spec(prototype_name, prototype_formula, composition)
    if spec is None:
        raise NotImplementedError(
            f"prototype '{prototype_name}' is not in the registry")

    prototype, sub_map = build_prototype(spec)
    n_sublattice = sublattice_sizes(prototype, sub_map)
    sites_per_cell = occupied_sites_per_cell(n_sublattice, composition)

    missing = [label for label in sub_map if label not in composition]
    if missing:
        raise ValueError(
            f"Composition is missing sublattice(s) {missing} for "
            f"prototype '{prototype_name}'")

    rep = find_replication(target_atoms, sites_per_cell, prototype.lattice)

    structure = build_supercell(spec, composition, rep,
                                seed=SEED + int(row.name))

    safe_name = (prototype_name.replace(" ", "-")
                                .replace("/", "-")
                                .replace("\\", "-"))
    out_name = f"row{int(row.name):03d}_{safe_name}.vasp"
    out_path = OUTPUT_DIR / out_name
    atoms = AseAtomsAdaptor.get_atoms(structure)
    write(out_path, atoms, format="vasp", sort=True, direct=True)

    return {
        "row": int(row.name),
        "formula": row["Original_formulas"],
        "prototype": prototype_name,
        "replication": rep,
        "n_atoms": len(structure),
        "composition": structure.composition.formula,
        "output": str(out_path),
        "status": "ok",
    }


def _parse_row_filter(spec: str) -> set[int]:
    """Parse ``571-604,610`` into a set of row indices."""
    rows: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            rows.update(range(int(start_s), int(end_s) + 1))
        else:
            rows.add(int(part))
    return rows


def main(
    prototype_filter: str | None = None,
    *,
    rock_salt_chalcogenide: bool = False,
    row_filter: str | None = None,
) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(CSV_PATH, encoding=CSV_ENCODING)

    filter_name = (_clean_name(prototype_filter)
                   if prototype_filter is not None else None)
    if filter_name is not None:
        mask = df["prototype_name"].map(
            lambda x: _clean_name(x) == filter_name if pd.notna(x) else False)
        df = df.loc[mask]
        print(f"Building supercells for {len(df)} '{filter_name}' rows "
              f"(target ~{TARGET_ATOMS} atoms each)\n")
    elif rock_salt_chalcogenide:
        mask = df["prototype_name"].map(
            lambda x: _clean_name(x) == "rock-salt" if pd.notna(x) else False)
        df = df.loc[mask]
        chal_rows: list[int] = []
        keep = []
        for idx, row in df.iterrows():
            comp = json.loads(row["Sorted Json formula"])
            if is_rock_salt_chalcogenide(comp):
                keep.append(idx)
                chal_rows.append(int(idx))
        df = df.loc[keep]
        print(
            f"Building supercells for {len(df)} rock-salt chalcogenide rows "
            f"(rows {min(chal_rows)}-{max(chal_rows)}, target ~{TARGET_ATOMS} atoms each)\n"
        )
    elif row_filter is not None:
        wanted = _parse_row_filter(row_filter)
        df = df.loc[df.index.isin(wanted)]
        print(f"Building supercells for {len(df)} filtered rows "
              f"(target ~{TARGET_ATOMS} atoms each)\n")
    else:
        print(f"Building supercells for {len(df)} rows "
              f"(target ~{TARGET_ATOMS} atoms each)\n")

    header = (f"{'Row':>4}  {'Prototype':<24}  {'Replication':>13}  "
              f"{'Atoms':>6}  {'Status':<8}  Composition / message")
    print(header)
    print("-" * len(header))

    log_rows: list[dict] = []
    n_ok = n_skip = n_err = 0
    for _, row in df.iterrows():
        proto_raw = row.get("prototype_name", "?")
        if pd.isna(proto_raw):
            n_skip += 1
            msg = "missing prototype_name"
            print(f"{int(row.name):4d}  {'?':<24}  {'-':>13}  {'-':>6}  "
                  f"{'skip':<8}  {msg}")
            log_rows.append({"row": int(row.name), "prototype": None,
                             "status": "skip", "message": msg})
            continue
        proto = _clean_name(proto_raw)
        try:
            result = process_row(row)
            n_ok += 1
            rep_str = "x".join(str(x) for x in result["replication"])
            print(f"{result['row']:4d}  {result['prototype']:<24}  "
                  f"{rep_str:>13}  {result['n_atoms']:6d}  {'ok':<8}  "
                  f"{result['composition']}")
            log_rows.append({"row": result["row"],
                             "prototype": result["prototype"],
                             "status": "ok",
                             "replication": rep_str,
                             "n_atoms": result["n_atoms"],
                             "composition": result["composition"],
                             "output": Path(result["output"]).name})
        except NotImplementedError as exc:
            n_skip += 1
            print(f"{int(row.name):4d}  {str(proto):<24}  {'-':>13}  "
                  f"{'-':>6}  {'skip':<8}  {exc}")
            log_rows.append({"row": int(row.name),
                             "prototype": proto,
                             "status": "skip",
                             "message": str(exc)})
        except Exception as exc:  # noqa: BLE001 - report and continue
            n_err += 1
            print(f"{int(row.name):4d}  {str(proto):<24}  {'-':>13}  "
                  f"{'-':>6}  {'error':<8}  {type(exc).__name__}: {exc}")
            log_rows.append({"row": int(row.name),
                             "prototype": proto,
                             "status": "error",
                             "message": f"{type(exc).__name__}: {exc}"})

    if LOG_PATH.is_file() and (
        filter_name is not None or rock_salt_chalcogenide or row_filter is not None
    ):
        # Merge: replace only the rebuilt rows in the existing log.
        old = pd.read_csv(LOG_PATH)
        rebuilt_rows = {entry["row"] for entry in log_rows}
        keep = ~old["row"].isin(rebuilt_rows)
        merged = pd.concat([old.loc[keep], pd.DataFrame(log_rows)],
                           ignore_index=True)
        merged = merged.sort_values("row").reset_index(drop=True)
        merged.to_csv(LOG_PATH, index=False)
    else:
        pd.DataFrame(log_rows).to_csv(LOG_PATH, index=False)

    print()
    print(f"Done. {n_ok} ok, {n_skip} skipped, {n_err} errors.")
    print(f"POSCAR files written to: {OUTPUT_DIR}")
    print(f"Per-row log written to:  {LOG_PATH}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build disordered supercells for MLIP relaxation")
    parser.add_argument(
        "--prototype",
        default=None,
        help="Only build this prototype (e.g. rock-salt); merge into log",
    )
    parser.add_argument(
        "--rock-salt-chalcogenide",
        action="store_true",
        help="Only rebuild rock-salt rows whose composition contains S/Se/Te",
    )
    parser.add_argument(
        "--rows",
        default=None,
        help="Only build these CSV row indices (e.g. 571-604 or 571,572,573)",
    )
    args = parser.parse_args()
    if args.prototype and args.rock_salt_chalcogenide:
        parser.error("Use either --prototype or --rock-salt-chalcogenide, not both")
    main(
        prototype_filter=args.prototype,
        rock_salt_chalcogenide=args.rock_salt_chalcogenide,
        row_filter=args.rows,
    )
