# DUD-E label provenance

- Official source: http://dude.docking.org
- Citation: Mysinger et al., J. Med. Chem. 2012, 55, 6582–6594. doi:10.1021/jm300687e
- Experimental subset: 100 targets, 20,000 molecules, ~2% actives
- Row i of `dude_labels.npy` corresponds to row i of `dude_pca6_features.npy`
- Molecule IDs: ZINC-style 12-digit identifiers (`ZINC` + 12 digits)
- Rebuild: `python tools/build_dude_labels.py`
