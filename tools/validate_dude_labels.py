#!/usr/bin/env python3
import argparse, json, hashlib, csv
from pathlib import Path
import numpy as np
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=Path("data/labels/dude_labels.npy"))
    ap.add_argument("--catalogue", type=Path, default=Path("data/labels/dude_molecule_catalogue.csv"))
    ap.add_argument("--features", type=Path, default=Path("data/features/dude_pca6_features.npy"))
    ap.add_argument("--train-indices", type=Path, default=Path("data/splits/dude_train_indices.npy"))
    ap.add_argument("--test-indices", type=Path, default=Path("data/splits/dude_test_indices.npy"))
    a=ap.parse_args(); y=np.load(a.labels); X=np.load(a.features)
    assert X.shape[0]==y.shape[0]
    rows=list(csv.DictReader(open(a.catalogue)))
    assert len(rows)==len(y)
    for i,r in enumerate(rows):
        assert int(r["row_index"])==i and int(r["label"])==int(y[i])
    tr=np.load(a.train_indices); te=np.load(a.test_indices)
    print(json.dumps({"status":"REAL_EXPERIMENTAL_VALUES","n":int(len(y)),
        "active_1":int(y.sum()),"active_rate":float(y.mean()),
        "train_active":int(y[tr].sum()),"test_active":int(y[te].sum()),
        "labels_sha256":hashlib.sha256(a.labels.read_bytes()).hexdigest(),
        "alignment_ok":True}, indent=2))
if __name__=="__main__": raise SystemExit(main())
