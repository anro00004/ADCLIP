"""
Motif-level provenance: does an A-domain's 16-residue anchor motif already occur
in the training data, and with which substrates?

The motif (`code`) is the entire input the model sees for an A-domain --
`features.build_adomain_onehot` reads only the 16 anchor positions of
`config.POSITIONS` -- so an exact motif match means an identical model input,
and the retrieval row is a memorised training point rather than a novel one.
Matching on the motif instead of on the full A-domain sequence also makes the
check insensitive to how a domain was cut out of its parent protein, which is
what makes it usable on an externally curated pool.

Every label a motif carries in training is reported, with the number of training
domains behind each one; nothing is filtered or collapsed. A motif with
`serine:276|phenylalanine:2` is serine plus two likely-miscurated rows, and the
counts are what let a reader see that.

The training snapshot is written next to a checkpoint as
`<checkpoint>.motifs.csv` (`config.sidecar_motifs_path`) so a checkpoint carries
its own record of what it was trained on. That matters for CPT: the new pairs
live in a user-supplied csv that the query side would otherwise never see again.
"""
import ast

import pandas as pd

from . import config, corpus as corpus_module, features

GAP = "-"

SOURCE_CORPUS = "corpus"
SOURCE_CPT_PAIR = "cpt_pair"
SOURCE_CPT_VAL_PAIR = "cpt_val_pair"

SNAPSHOT_COLUMNS = ["new_domain_id", "substrate", "a_domain_sequence",
                    "code_idx", "smiles", "code", "source"]

ANNOTATION_COLUMNS = ["motif_in_training", "motif_training_labels",
                      "motif_training_n_domains", "motif_training_n_labels",
                      "motif_n_unresolved"]


def add_code_column(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in ("a_domain_sequence", "code_idx") if col not in df.columns]
    if missing:
        raise ValueError(f"cannot derive motifs: frame is missing {missing} "
                         f"(have {list(df.columns)})")
    out = df.copy()
    out["code"] = [features.code_idx_to_residues(row.a_domain_sequence, row.code_idx)
                   for row in out.itertuples()]
    return out


def build_motif_index(df: pd.DataFrame) -> dict:
    """{code: {substrate: n_domains}} over a snapshot frame.

    Motifs holding an unresolved anchor (a gap in the code) are skipped: they
    carry no reliable identity, and since no corpus motif contains a gap they
    could only ever produce spurious matches.

    The label is whatever `substrate` holds, which is the key the model trained
    on. For a substrate introduced by CPT that key is a canonical SMILES rather
    than a name (`cpt._resolve_new_pairs`), so such labels read as SMILES.
    """
    if "code" not in df.columns:
        df = add_code_column(df)
    index = {}
    for code, label in zip(df["code"], df["substrate"]):
        if not isinstance(code, str) or GAP in code:
            continue
        counts = index.setdefault(code, {})
        counts[label] = counts.get(label, 0) + 1
    return index


def format_labels(counts: dict) -> str:
    """"serine:276|phenylalanine:2|alanine:1" -- most-supported label first."""
    items = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return "|".join(f"{label}:{n}" for label, n in items)


def _n_unresolved(code, unresolved) -> int:
    if isinstance(unresolved, (list, tuple)):
        return len(unresolved)
    if isinstance(code, str):
        return code.count(GAP)
    return len(config.POSITIONS)


def annotate(df: pd.DataFrame, index: dict, code_col: str = "code",
             unresolved_col: str = "unresolved_positions") -> pd.DataFrame:
    """Add the five motif_* columns to a retrieval result frame."""
    if code_col not in df.columns:
        raise ValueError(f"cannot annotate motifs: no '{code_col}' column "
                         f"(have {list(df.columns)})")
    out = df.copy()
    codes = list(out[code_col])
    hits = [index.get(code) if isinstance(code, str) else None for code in codes]
    unresolved = list(out[unresolved_col]) if unresolved_col in out.columns else [None] * len(codes)

    out["motif_in_training"] = [hit is not None for hit in hits]
    out["motif_training_labels"] = [format_labels(hit) if hit else "" for hit in hits]
    out["motif_training_n_domains"] = [sum(hit.values()) if hit else 0 for hit in hits]
    out["motif_training_n_labels"] = [len(hit) if hit else 0 for hit in hits]
    out["motif_n_unresolved"] = [_n_unresolved(c, u) for c, u in zip(codes, unresolved)]
    return out


def _snapshot_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = add_code_column(df) if "code" not in df.columns else df.copy()
    out["source"] = source
    for col in [c for c in SNAPSHOT_COLUMNS if c not in out.columns]:
        out[col] = None
    return out[SNAPSHOT_COLUMNS]


def corpus_rows(corpus_df: pd.DataFrame = None) -> pd.DataFrame:
    if corpus_df is None:
        corpus_df = corpus_module.load_default_corpus_df()
    return _snapshot_frame(corpus_df, SOURCE_CORPUS)


def pair_rows(pairs_df: pd.DataFrame, source: str, corpus_df: pd.DataFrame = None) -> pd.DataFrame:
    """Snapshot rows for a CPT pair frame as returned by `cpt._resolve_new_pairs`.

    `own_smiles` is None whenever the pair reused a substrate the checkpoint
    already knew, so the SMILES is recovered from the corpus in that case.
    """
    out = pairs_df.copy()
    smiles_map = {}
    if corpus_df is not None:
        dedup = corpus_df.drop_duplicates("substrate")
        smiles_map = dict(zip(dedup["substrate"], dedup["smiles"]))
    if "own_smiles" in out.columns:
        out["smiles"] = [own if isinstance(own, str) else smiles_map.get(sub)
                         for own, sub in zip(out["own_smiles"], out["substrate"])]
    elif "smiles" not in out.columns:
        out["smiles"] = [smiles_map.get(sub) for sub in out["substrate"]]
    return _snapshot_frame(out, source)


def build_snapshot(corpus_df: pd.DataFrame = None, cpt_pairs_df: pd.DataFrame = None,
                   cpt_val_pairs_df: pd.DataFrame = None) -> pd.DataFrame:
    """The full record of labelled data behind a checkpoint.

    The entire bundled corpus is included, not just the rows a given CPT round
    backpropagated through: the question this answers is "do we already know a
    label for this motif", and held-out or validation rows are labelled data too.
    """
    if corpus_df is None:
        corpus_df = corpus_module.load_default_corpus_df()
    frames = [corpus_rows(corpus_df)]
    if cpt_pairs_df is not None and len(cpt_pairs_df):
        frames.append(pair_rows(cpt_pairs_df, SOURCE_CPT_PAIR, corpus_df))
    if cpt_val_pairs_df is not None and len(cpt_val_pairs_df):
        frames.append(pair_rows(cpt_val_pairs_df, SOURCE_CPT_VAL_PAIR, corpus_df))
    return pd.concat(frames, ignore_index=True)


def write_snapshot(df: pd.DataFrame, path) -> None:
    df.to_csv(path, index=False)


def read_snapshot(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "code_idx" in df.columns:
        df["code_idx"] = [ast.literal_eval(v) if isinstance(v, str) else v
                          for v in df["code_idx"]]
    return df


def snapshot_path(checkpoint_name):
    """Where this checkpoint's snapshot would live, or None if it can't be placed.
    """
    if not checkpoint_name:
        return None
    try:
        return config.sidecar_motifs_path(config.checkpoint_path(checkpoint_name))
    except (FileNotFoundError, KeyError):
        return None


def load_motif_index(checkpoint_name: str = None, snapshot_df: pd.DataFrame = None) -> dict:
    """Motif index for a checkpoint: its own snapshot if one was written, else
    derived from the bundled corpus."""
    if snapshot_df is not None:
        return build_motif_index(snapshot_df)
    path = snapshot_path(checkpoint_name)
    if path is not None and path.exists():
        return build_motif_index(read_snapshot(path))
    return build_motif_index(corpus_rows())
