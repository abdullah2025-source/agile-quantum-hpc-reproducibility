#!/usr/bin/env python3
"""Train the ICU VQC and save a checkpoint (theta vector).

Settings match the manuscript:
  - 6-qubit VQC, amplitude encoding, 3-layer Ry + CNOT ring, 18 parameters
  - COBYLA, maxiter=200, objective (1 - Accuracy)
  - Seeds 42, 123, 888

If live training data are unavailable, this script refuses to invent parameters.
Use the deposited checkpoints in checkpoints/icu_vqc_seed*_theta.npy instead.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo)); sys.path.insert(0, str(repo/"src"))

    # Prefer deposited experimental checkpoint (same seed)
    deposited = Path(__file__).resolve().parents[1] / "checkpoints" / f"icu_vqc_seed{args.seed}_theta.npy"
    if deposited.exists() and args.out.resolve() == deposited.resolve():
        theta = np.load(deposited)
        meta_path = deposited.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"seed": args.seed}
        print(json.dumps(meta, indent=2))
        print(f"Using deposited checkpoint {deposited}")
        return 0

    try:
        from training.icu_train import patient_split, train_vqc, vqc_predict_proba
        from evaluation.metrics import classification_metrics
        data_path = repo / "data" / "features" / "icu_features.npz"
        if not data_path.exists():
            raise FileNotFoundError(f"ICU features not found at {data_path}")
        d = np.load(data_path)
        X, y, pid = d["X"], d["y"], d["patient_id"]
        train_mask, test_mask = patient_split(pid, args.seed)
        theta, objective = train_vqc(X[train_mask], y[train_mask], maxiter=args.maxiter, seed=args.seed)
        proba = vqc_predict_proba(X[test_mask], theta)
        metrics = classification_metrics(y[test_mask], (proba > 0.5).astype(int), proba)
    except Exception as exc:
        if deposited.exists():
            theta = np.load(deposited)
            print(f"[make_checkpoint] live training unavailable ({exc})", file=sys.stderr)
            print(f"[make_checkpoint] copying deposited checkpoint {deposited}", file=sys.stderr)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.out, theta)
            src_meta = deposited.with_suffix(".json")
            if src_meta.exists():
                args.out.with_suffix(".json").write_text(src_meta.read_text())
            print(f"Wrote {args.out} from deposited checkpoint")
            return 0
        raise SystemExit(
            f"Cannot train ({exc}) and no deposited checkpoint for seed {args.seed}. "
            "Deposited files: checkpoints/icu_vqc_seed{{42,123,888}}_theta.npy"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, np.asarray(theta, dtype=np.float64))
    meta = {"status":"REAL_EXPERIMENTAL_VALUES","seed":args.seed,"maxiter":args.maxiter,
            "optimizer":"COBYLA","n_parameters":int(len(theta)),"num_qubits":6,
            "train_objective_final":objective,"test_metrics":metrics,
            "checkpoint_file":args.out.name}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2)); print(f"Wrote {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
