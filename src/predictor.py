"""Sequence encoding and structure prediction pipeline."""

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig
from huggingface_hub import login

from structure_io import read_fasta, write_pdb

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY") + ["X", "PAD"]
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
MAX_LENGTH = 1024
BATCH_SIZE = 16
TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
MMSEQS_LOCAL = TOOLS_DIR / "mmseqs" / "bin" / "mmseqs"
COLABFOLD_LOCAL = TOOLS_DIR / "localcolabfold" / ".pixi" / "envs" / "default" / "bin" / "colabfold_batch"


def decode_sequences(tokens: torch.Tensor, mask: torch.Tensor) -> list[str]:
    """Turn one-hot tokens back into amino-acid strings (inverse of encode_batch)."""
    sequences = []
    for i in range(tokens.shape[0]):
        idx = tokens[i][mask[i]].argmax(-1).tolist()
        sequences.append("".join(AMINO_ACIDS[j] for j in idx))
    return sequences


def read_ca(pdb_path: str | Path) -> np.ndarray:
    """Read CA coordinates from a PDB file as an (L, 3) array."""
    lines = Path(pdb_path).read_text().splitlines()
    return np.array(
        [[float(l[30:38]), float(l[38:46]), float(l[46:54])]
         for l in lines if l.startswith("ATOM") and l[12:16].strip() == "CA"]
    )


def encode_batch(
    records: list[tuple[str, str]],
    max_length: int | None = MAX_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """One-hot encode a batch of (seq_id, sequence) pairs."""
    standard = set("ACDEFGHIKLMNPQRSTVWY")
    n_aa = len(AMINO_ACIDS)

    if max_length is None:
        target_len = max(len(seq) for _, seq in records)
    else:
        target_len = max_length

    tokens = torch.zeros(len(records), target_len, n_aa)
    mask = torch.zeros(len(records), target_len, dtype=torch.bool)
    sequences = []

    for i, (_, sequence) in enumerate(records):
        letters = [aa if aa in standard else "X" for aa in sequence.upper()]
        letters = letters[:target_len]
        sequences.append("".join(letters))

        for j, aa in enumerate(letters):
            tokens[i, j, AA_TO_IDX[aa]] = 1
            mask[i, j] = True
        for j in range(len(letters), target_len):
            tokens[i, j, AA_TO_IDX["PAD"]] = 1

    return tokens, mask, sequences


def dummy_model(tokens: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
    """Baseline random predictor returning (L, 3) CA coordinates per protein."""
    batch_size, length, _ = tokens.shape
    coords = torch.randn(batch_size, length, 3) * 10

    return [coords[i][mask[i]] for i in range(batch_size)]


def constant_model(tokens: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
    """Baseline predictor placing CA atoms on a straight line, 3.8 A apart."""
    step = torch.tensor([3.8, 0.0, 0.0])
    return [torch.arange(int(m.sum()))[:, None] * step for m in mask]


def make_homology_model(
    train_fasta_dir: str | Path,
    train_pdb_dir: str | Path,
    work_dir: str | Path = "/tmp/homology_mmseqs",
) -> Callable[[torch.Tensor, torch.Tensor], list[torch.Tensor]]:
    """Build a model_fn doing MMseqs2 template lookup."""
    mmseqs = str(MMSEQS_LOCAL) if MMSEQS_LOCAL.exists() else shutil.which("mmseqs")
    if mmseqs is None:
        raise FileNotFoundError("mmseqs not found, run scripts/install_mmseqs.sh")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    train_pdb_dir = Path(train_pdb_dir)

    target_fa = work_dir / "targets.fasta"
    with open(target_fa, "w") as f:
        for fp in sorted(Path(train_fasta_dir).glob("*.fasta")):
            for seq_id, seq in read_fasta(fp):
                f.write(f">{seq_id}\n{seq}\n")

    def model_fn(tokens: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        queries = decode_sequences(tokens, mask)
        query_fa = work_dir / "queries.fasta"
        query_fa.write_text("".join(f">q{i}\n{s}\n" for i, s in enumerate(queries)))

        hits_tsv = work_dir / "hits.tsv"
        subprocess.run(
            [mmseqs, "easy-search", str(query_fa), str(target_fa), str(hits_tsv),
             str(work_dir / "tmp"), "-s", "7.5",
             "--format-output", "query,target,fident,bits,qstart,tstart,qaln,taln"],
            check=True, capture_output=True,
        )

        best = {}
        for line in hits_tsv.read_text().splitlines():
            q, t, ident, bits, qstart, tstart, qaln, taln = line.split("\t")
            key = (float(ident), float(bits))
            if q not in best or key > best[q]["key"]:
                best[q] = dict(target=t, key=key, qstart=int(qstart) - 1,
                               tstart=int(tstart) - 1, qaln=qaln, taln=taln)

        out = []
        for i, seq in enumerate(queries):
            L = len(seq)
            ca = np.full((L, 3), np.nan)
            hit = best.get(f"q{i}")
            if hit is not None:
                t_ca = read_ca(train_pdb_dir / f"{hit['target']}.pdb")
                qi, ti = hit["qstart"], hit["tstart"]
                for qa, ta in zip(hit["qaln"], hit["taln"]):
                    if qa != "-" and ta != "-" and qi < L and ti < len(t_ca):
                        ca[qi] = t_ca[ti]
                    qi += qa != "-"
                    ti += ta != "-"
            known = ~np.isnan(ca[:, 0])
            if not known.any():
                ca = np.arange(L)[:, None] * np.array([3.8, 0.0, 0.0])
            else:
                for d in range(3):
                    ca[:, d] = np.interp(np.arange(L), np.flatnonzero(known), ca[known, d])
            out.append(torch.tensor(ca, dtype=torch.float32))
        return out

    return model_fn


def make_esm3_model(
    num_steps: int = 8,
    device: str | None = None,
    hf_token: str | None = None,
) -> Callable[[torch.Tensor, torch.Tensor], list[torch.Tensor]]:
    """Build a model_fn using ESM-3 open."""
    if hf_token:
        login(token=hf_token)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = ESM3.from_pretrained("esm3-open").to(device).to(dtype).eval()
    CA = 1

    def model_fn(tokens: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for seq in decode_sequences(tokens, mask):
            seq = seq.replace("X", "_")
            protein = model.generate(
                ESMProtein(sequence=seq),
                GenerationConfig(track="structure", num_steps=num_steps),
            )
            ca = protein.coordinates[:, CA, :].detach().float().cpu()
            out.append(torch.nan_to_num(ca))
        return out

    return model_fn


def make_colabfold_model(
    work_dir: str | Path = "/tmp/colabfold",
    num_models: int = 1,
    num_recycle: int = 3,
    msa_mode: str = "mmseqs2_uniref_env",
) -> Callable[[torch.Tensor, torch.Tensor], list[torch.Tensor]]:
    """Build a model_fn running LocalColabFold (AlphaFold2) and keeping the top-ranked model.

    msa_mode="mmseqs2_uniref_env" sends sequences to the public ColabFold MSA server;
    use "single_sequence" to stay offline (faster, less accurate).
    """
    colabfold = str(COLABFOLD_LOCAL) if COLABFOLD_LOCAL.exists() else shutil.which("colabfold_batch")
    if colabfold is None:
        raise FileNotFoundError("colabfold_batch not found, run scripts/install_colabfold.sh")
    work_dir = Path(work_dir)

    def model_fn(tokens: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        queries = decode_sequences(tokens, mask)
        out_dir = work_dir / "out"
        # colabfold skips jobs it has already finished, and job names repeat between batches
        shutil.rmtree(out_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        query_fa = work_dir / "queries.fasta"
        query_fa.write_text("".join(f">q{i}\n{s}\n" for i, s in enumerate(queries)))
        subprocess.run(
            [colabfold, str(query_fa), str(out_dir),
             "--num-models", str(num_models), "--num-recycle", str(num_recycle),
             "--msa-mode", msa_mode],
            check=True,
            # Jupyter sets MPLBACKEND to its inline backend, which ColabFold's own env doesn't have
            env={**os.environ, "MPLBACKEND": "Agg"},
        )

        out = []
        for i in range(len(queries)):
            best_pdb = next(out_dir.glob(f"q{i}_unrelaxed_rank_001*.pdb"))
            out.append(torch.tensor(read_ca(best_pdb), dtype=torch.float32))
        return out

    return model_fn


def predict_directory(
    fasta_dir: str | Path,
    out_dir: str | Path,
    model_fn: Callable[[torch.Tensor, torch.Tensor], list[torch.Tensor]] = dummy_model,
    batch_size: int = BATCH_SIZE,
    max_length: int | None = None,
    limit: int | None = None,
    seed: int | None = 0,
) -> list[Path]:
    """Run batch structure prediction for all FASTA files in `fasta_dir`."""
    fasta_dir = Path(fasta_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fasta_files = sorted(fasta_dir.glob("*.fasta"))[:limit]
    if not fasta_files:
        raise FileNotFoundError(f"No .fasta files in {fasta_dir}")

    records = []
    for fp in fasta_files:
        records.extend(read_fasta(fp))

    # Resume an interrupted run: skip proteins that already have a prediction
    done = {seq_id for seq_id, _ in records if (out_dir / f"{seq_id}.pdb").exists()}
    if done:
        print(f"Skipping {len(done)} existing predictions in {out_dir}")
    records = [r for r in records if r[0] not in done]

    if seed is not None:
        torch.manual_seed(seed)

    written = []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        tokens, mask, sequences = encode_batch(batch, max_length=max_length)

        with torch.no_grad():
            predictions = model_fn(tokens, mask)

        for (seq_id, _), sequence, coords in zip(batch, sequences, predictions):
            pred_path = out_dir / f"{seq_id}.pdb"
            ca_coords = coords[: len(sequence)].detach().cpu().numpy()
            written.append(write_pdb(sequence, ca_coords, pred_path))

    print(f"Generated {len(written)} predictions in {out_dir}")
    return written
