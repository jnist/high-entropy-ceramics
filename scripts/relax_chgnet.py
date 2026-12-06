"""Batch-relax structures with CHGNet on a multi-GPU node (e.g. DGX A100 x8).

One structure is relaxed on one GPU at a time. Throughput comes from running
one worker process per GPU, each pinned with CUDA_VISIBLE_DEVICES.

Example (on the DGX, from the repository root):

    python scripts/relax_chgnet.py \\
        --input-dir data/structures/rock-salt/supercells \\
        --output-dir data/structures/rock-salt/relaxed-0.05eV \\
        --gpus 4

Resume-safe: structures that already have ``*_relaxed.vasp`` are skipped.
Logs match ``analyze_convergence.py`` (``*_relaxed_log.json``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


STRUCTURE_SUFFIXES = (".vasp", ".poscar", ".cif", ".xyz")


def discover_inputs(input_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(input_dir.iterdir()):
        if not p.is_file():
            continue
        name = p.name.lower()
        if name.endswith(STRUCTURE_SUFFIXES) or name == "poscar":
            files.append(p)
    return files


def output_paths(input_path: Path, output_dir: Path) -> tuple[Path, Path, Path]:
    stem = input_path.stem
    if stem.lower() == "poscar":
        stem = input_path.parent.name
    out_vasp = output_dir / f"{stem}_relaxed.vasp"
    out_json = output_dir / f"{stem}_relaxed_log.json"
    out_stdout = output_dir / f"{stem}_relaxed_stdout.log"
    return out_vasp, out_json, out_stdout


def is_done(input_path: Path, output_dir: Path) -> bool:
    out_vasp, out_json, _ = output_paths(input_path, output_dir)
    return out_vasp.is_file() and out_json.is_file()


def _max_force(forces) -> float:
    import numpy as np

    forces = np.asarray(forces)
    return float(np.linalg.norm(forces, axis=1).max())


def _require_cuda(gpu_id: int) -> tuple[str, str]:
    """Return (device, gpu_name) or raise with a clear install hint."""
    import torch

    if not torch.cuda.is_available():
        cuda_built = getattr(torch.version, "cuda", None)
        raise RuntimeError(
            f"CUDA not available in this process (physical GPU {gpu_id}). "
            f"PyTorch reports cuda={cuda_built!r}, "
            f"torch={torch.__version__}. "
            "Your NVIDIA driver is older than the CUDA toolkit this PyTorch "
            "build needs. Reinstall a matching wheel, e.g.:\n"
            "  pip install --force-reinstall torch --index-url "
            "https://download.pytorch.org/whl/cu128\n"
            "or cu126 / cu124. Check with: nvidia-smi && "
            "python -c \"import torch; print(torch.__version__, "
            "torch.version.cuda, torch.cuda.is_available())\""
        )
    return "cuda", torch.cuda.get_device_name(0)


def relax_one(
    input_path: Path,
    output_dir: Path,
    *,
    fmax: float,
    steps: int,
    relax_cell: bool,
    gpu_id: int,
) -> dict:
    # Imports happen inside the worker so each process binds to one GPU.
    import torch
    from chgnet import __version__ as chgnet_version
    from chgnet.model import CHGNet
    from chgnet.model.dynamics import StructOptimizer
    from pymatgen.core import Structure

    out_vasp, out_json, out_stdout = output_paths(input_path, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

    log_fh = out_stdout.open("w", encoding="utf-8")
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(old_stdout, log_fh)
    sys.stderr = Tee(old_stderr, log_fh)

    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    device, gpu_name = _require_cuda(gpu_id)

    try:
        print(f"Loading structure: {input_path}")
        structure = Structure.from_file(input_path)
        n_atoms = len(structure)
        formula = str(structure.composition)
        print(f"Atoms: {n_atoms}")
        print(f"Formula: {formula}")
        print(f"GPU worker: physical GPU {gpu_id} -> {gpu_name} ({device})")

        print("Loading CHGNet model...")
        chgnet = CHGNet.load()
        optimizer = StructOptimizer(model=chgnet, use_device=device)

        print(f"Starting relaxation (fmax={fmax} eV/A, max {steps} steps)...")
        result = optimizer.relax(
            structure,
            fmax=fmax,
            steps=steps,
            relax_cell=relax_cell,
            verbose=True,
        )

        relaxed = result["final_structure"]
        trajectory = result["trajectory"]
        relaxed.to(fmt="poscar", filename=str(out_vasp))

        energies = [float(e) for e in trajectory.energies]
        force_traj = [_max_force(f) for f in trajectory.forces]
        initial_energy = energies[0]
        final_energy = energies[-1]
        initial_fmax = force_traj[0]
        final_fmax = force_traj[-1]
        total_steps = max(len(energies) - 1, 0)
        converged = final_fmax <= fmax and total_steps < steps

        elapsed = time.perf_counter() - t0
        summary = {
            "input": str(input_path.resolve()),
            "output_structure": str(out_vasp.resolve()),
            "stdout_log": str(out_stdout.resolve()),
            "started_at_utc": started.isoformat(),
            "running_time_s": round(elapsed, 2),
            "running_time_min": round(elapsed / 60.0, 2),
            "chgnet_version": chgnet_version,
            "device": device,
            "gpu_name": gpu_name,
            "gpu_id": gpu_id,
            "optimizer": "FIRE",
            "relax_cell": relax_cell,
            "fmax_target_eV_per_A": fmax,
            "max_steps": steps,
            "formula": formula,
            "num_atoms": n_atoms,
            "initial_energy_eV": initial_energy,
            "final_energy_eV": final_energy,
            "energy_change_eV": final_energy - initial_energy,
            "initial_energy_per_atom_eV": initial_energy / n_atoms,
            "final_energy_per_atom_eV": final_energy / n_atoms,
            "initial_max_force_eV_per_A": initial_fmax,
            "final_max_force_eV_per_A": final_fmax,
            "converged": converged,
            "total_steps": total_steps,
            "initial_lattice": structure.lattice.as_dict(),
            "final_lattice": relaxed.lattice.as_dict(),
            "energy_trajectory_eV": energies,
            "max_force_trajectory_eV_per_A": force_traj,
        }
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Relaxed structure saved to: {out_vasp}")
        print(
            f"Energy: {final_energy:.4f} eV "
            f"({final_energy / n_atoms:.4f} eV/atom), "
            f"max force: {final_fmax:.4f} eV/A, "
            f"converged={converged}, steps={total_steps}"
        )
        print(f"Stdout log saved to: {out_stdout}")
        print(f"JSON log saved to: {out_json}")
        return summary
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_fh.close()


def worker_main(
    gpu_id: int,
    jobs: list[str],
    output_dir: str,
    fmax: float,
    steps: int,
    relax_cell: bool,
) -> None:
    # Pin this process to one physical GPU before any CUDA init.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    out = Path(output_dir)
    print(f"[GPU {gpu_id}] starting with {len(jobs)} structures", flush=True)

    for i, job in enumerate(jobs, 1):
        input_path = Path(job)
        if is_done(input_path, out):
            print(f"[GPU {gpu_id}] skip done ({i}/{len(jobs)}): {input_path.name}", flush=True)
            continue
        print(f"[GPU {gpu_id}] ({i}/{len(jobs)}) {input_path.name}", flush=True)
        try:
            relax_one(
                input_path,
                out,
                fmax=fmax,
                steps=steps,
                relax_cell=relax_cell,
                gpu_id=gpu_id,
            )
        except Exception:
            err_path = out / f"{input_path.stem}_relaxed_ERROR.txt"
            err_path.write_text(traceback.format_exc(), encoding="utf-8")
            print(f"[GPU {gpu_id}] FAILED {input_path.name} -> {err_path}", flush=True)

    print(f"[GPU {gpu_id}] finished", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Relax all structures in a folder with CHGNet on multiple GPUs"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("Supercells"),
        help="Folder of input structures (.vasp/.poscar/.cif)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("relaxed"),
        help="Folder for relaxed structures and logs",
    )
    parser.add_argument("--gpus", type=int, default=8, help="Number of GPUs to use")
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help="Comma-separated physical GPU ids (default: 0..gpus-1)",
    )
    parser.add_argument("--fmax", type=float, default=0.02, help="Force convergence (eV/A)")
    parser.add_argument("--steps", type=int, default=1000, help="Max optimization steps")
    parser.add_argument(
        "--no-relax-cell",
        action="store_true",
        help="Fix lattice; relax atomic positions only",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-relax even if output already exists",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")

    inputs = discover_inputs(input_dir)
    if not inputs:
        raise SystemExit(f"No structure files found in {input_dir}")

    if args.force:
        pending = inputs
    else:
        pending = [p for p in inputs if not is_done(p, output_dir)]

    print(f"Found {len(inputs)} structures in {input_dir}")
    print(f"Pending: {len(pending)} (skipping {len(inputs) - len(pending)} already done)")
    print(f"Output: {output_dir}")

    if not pending:
        print("Nothing to do.")
        return

    if args.gpu_ids:
        gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip()]
    else:
        gpu_ids = list(range(args.gpus))

    # Fail fast in the parent before spawning workers (driver/PyTorch mismatch).
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
    try:
        _require_cuda(gpu_ids[0])
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    # Round-robin shard pending jobs across GPUs.
    shards: dict[int, list[str]] = {gid: [] for gid in gpu_ids}
    for i, path in enumerate(pending):
        shards[gpu_ids[i % len(gpu_ids)]].append(str(path))

    for gid in gpu_ids:
        print(f"  GPU {gid}: {len(shards[gid])} structures")

    # Spawn one process per GPU. Use spawn so CUDA state is not inherited.
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    procs = []
    for gid in gpu_ids:
        jobs = shards[gid]
        if not jobs:
            continue
        p = ctx.Process(
            target=worker_main,
            args=(
                gid,
                jobs,
                str(output_dir),
                args.fmax,
                args.steps,
                not args.no_relax_cell,
            ),
        )
        p.start()
        procs.append(p)

    failed = 0
    for p in procs:
        p.join()
        if p.exitcode != 0:
            failed += 1

    if failed:
        raise SystemExit(f"{failed} worker process(es) exited with errors")
    print("All workers finished.")


if __name__ == "__main__":
    main()
