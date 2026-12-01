import tempfile
from pathlib import Path

import pandas as pd
import pytest

from adclip import ADCLIP, corpus, features, motifs

CORPUS_DF = corpus.load_default_corpus_df()
SNAPSHOT = motifs.build_snapshot(CORPUS_DF)
INDEX = motifs.build_motif_index(SNAPSHOT)


def _most_ambiguous_motif():
    """The motif carrying the most distinct substrates, picked from the data
    rather than hardcoded so the test survives a corpus update."""
    return max(INDEX.items(), key=lambda kv: (len(kv[1]), sum(kv[1].values())))


def test_snapshot_has_the_stable_column_set():
    assert list(SNAPSHOT.columns) == motifs.SNAPSHOT_COLUMNS
    assert set(SNAPSHOT["source"]) == {motifs.SOURCE_CORPUS}
    assert len(SNAPSHOT) == len(CORPUS_DF)


def test_every_corpus_motif_is_gap_free_and_indexed():
    codes = SNAPSHOT["code"]
    assert not codes.str.contains(motifs.GAP).any()
    assert set(INDEX) == set(codes)


def test_exact_match_reports_every_label_with_its_support():
    code, counts = _most_ambiguous_motif()
    assert len(counts) > 1, "expected at least one motif with multiple substrates"

    rows = CORPUS_DF[SNAPSHOT["code"] == code]
    assert counts == rows["substrate"].value_counts().to_dict()

    df = motifs.annotate(pd.DataFrame({"code": [code]}), INDEX)
    row = df.iloc[0]
    assert row["motif_in_training"]
    assert row["motif_training_n_domains"] == len(rows) == sum(counts.values())
    assert row["motif_training_n_labels"] == len(counts)
    # no label is dropped, however thin its support
    for label, n in counts.items():
        assert f"{label}:{n}" in row["motif_training_labels"]


def test_labels_are_ordered_by_support():
    formatted = motifs.format_labels({"b": 1, "a": 7, "c": 3})
    assert formatted == "a:7|c:3|b:1"


def test_ties_are_broken_by_label_so_output_is_deterministic():
    assert motifs.format_labels({"b": 2, "a": 2}) == "a:2|b:2"


def test_gapped_motif_never_matches_and_is_counted_as_unresolved():
    code, _ = _most_ambiguous_motif()
    gapped = code[:-2] + motifs.GAP * 2

    df = motifs.annotate(pd.DataFrame({"code": [gapped]}), INDEX)
    row = df.iloc[0]
    assert not row["motif_in_training"]
    assert row["motif_training_labels"] == ""
    assert row["motif_n_unresolved"] == 2


def test_gapped_motifs_are_kept_out_of_the_index():
    code, _ = _most_ambiguous_motif()
    frame = SNAPSHOT.head(3).copy()
    frame["code"] = [code[:-1] + motifs.GAP] * 3
    assert motifs.build_motif_index(frame) == {}


def test_absent_motif_reports_nothing_but_is_not_unresolved():
    df = motifs.annotate(pd.DataFrame({"code": ["WWWWWWWWWWWWWWWW"]}), INDEX)
    row = df.iloc[0]
    assert not row["motif_in_training"]
    assert row["motif_training_n_domains"] == 0
    assert row["motif_training_n_labels"] == 0
    # genuinely novel, as opposed to unreadable -- this is the distinction the column exists for
    assert row["motif_n_unresolved"] == 0


def test_n_unresolved_prefers_the_alignment_report_over_the_code():
    code, _ = _most_ambiguous_motif()
    df = motifs.annotate(
        pd.DataFrame({"code": [code], "unresolved_positions": [[331, 332]]}), INDEX)
    assert df.iloc[0]["motif_n_unresolved"] == 2


def test_annotate_rejects_a_frame_without_a_code_column():
    with pytest.raises(ValueError, match="no 'code' column"):
        motifs.annotate(pd.DataFrame({"cosine": [0.9]}), INDEX)


def test_add_code_column_names_the_columns_it_needs():
    with pytest.raises(ValueError, match="a_domain_sequence"):
        motifs.add_code_column(pd.DataFrame({"substrate": ["serine"]}))


def test_snapshot_round_trip_preserves_the_index():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "snap.csv"
        motifs.write_snapshot(SNAPSHOT, path)
        back = motifs.read_snapshot(path)

    assert isinstance(back["code_idx"].iloc[0], list)
    assert motifs.build_motif_index(back) == INDEX


def _fake_resolved_pairs():
    """Two pairs shaped like `cpt._resolve_new_pairs` output: one reusing a
    substrate the checkpoint knows, one brand-new (whose key is its SMILES)."""
    rows = CORPUS_DF.iloc[:2]
    pAF = "N[C@@H](Cc1ccc(N)cc1)C(=O)O"
    return pd.DataFrame([
        {"new_domain_id": "cpt_pair_0", "substrate": "serine", "display_name": "serine",
         "own_smiles": None, "a_domain_sequence": rows.iloc[0].a_domain_sequence,
         "code_idx": rows.iloc[0].code_idx, "unresolved_positions": []},
        {"new_domain_id": "cpt_pair_1", "substrate": features.canonical_smiles(pAF),
         "display_name": "pAF", "own_smiles": pAF,
         "a_domain_sequence": rows.iloc[1].a_domain_sequence,
         "code_idx": rows.iloc[1].code_idx, "unresolved_positions": []},
    ])


def test_snapshot_folds_in_cpt_pairs_and_recovers_their_smiles():
    pairs = _fake_resolved_pairs()
    snap = motifs.build_snapshot(CORPUS_DF, cpt_pairs_df=pairs)

    assert list(snap.columns) == motifs.SNAPSHOT_COLUMNS, "extra pair columns must be dropped"
    assert len(snap) == len(CORPUS_DF) + 2
    added = snap.tail(2)
    assert set(added["source"]) == {motifs.SOURCE_CPT_PAIR}

    # own_smiles is None for a reused substrate, so the SMILES comes from the corpus
    reused, brand_new = added.iloc[0], added.iloc[1]
    assert reused["smiles"] == CORPUS_DF[CORPUS_DF.substrate == "serine"]["smiles"].iloc[0]
    assert brand_new["smiles"] == "N[C@@H](Cc1ccc(N)cc1)C(=O)O"
    # a brand-new substrate has no name in the snapshot; its key is the canonical SMILES
    assert brand_new["substrate"] == features.canonical_smiles(brand_new["smiles"])

    index = motifs.build_motif_index(snap)
    assert index[reused["code"]]["serine"] == INDEX[reused["code"]].get("serine", 0) + 1
    assert brand_new["substrate"] in index[brand_new["code"]]


def test_val_pairs_are_labelled_data_too():
    pairs = _fake_resolved_pairs()
    snap = motifs.build_snapshot(CORPUS_DF, cpt_val_pairs_df=pairs)
    assert set(snap.tail(2)["source"]) == {motifs.SOURCE_CPT_VAL_PAIR}
    assert len(motifs.build_motif_index(snap)) >= len(INDEX)


def test_shipped_checkpoint_has_no_snapshot_and_falls_back_to_the_corpus():
    assert not motifs.snapshot_path("complete").exists()
    assert motifs.load_motif_index("complete") == INDEX


def test_unresolvable_checkpoint_name_has_no_snapshot_path():
    assert motifs.snapshot_path("complete+cpt") is None
    assert motifs.snapshot_path(None) is None


def test_cpt_writes_a_snapshot_the_next_load_can_read():
    """The CPT pairs live in a user's csv; the snapshot is what keeps their
    motifs visible to a later query that never sees that csv."""
    held_out = "pipecolic_acid"
    sub_rows = CORPUS_DF[CORPUS_DF.substrate == held_out].head(2)
    val_rows = CORPUS_DF[CORPUS_DF.substrate == "serine"].head(2)

    with tempfile.TemporaryDirectory() as tmp:
        pairs_path = Path(tmp) / "pairs.csv"
        sub_rows[["a_domain_sequence", "smiles"]].to_csv(pairs_path, index=False)

        val_path = Path(tmp) / "val_pairs.csv"
        val_rows[["a_domain_sequence", "smiles"]].to_csv(val_path, index=False)

        pool_path = Path(tmp) / "pool.fasta"
        with open(pool_path, "w") as f:
            for r in CORPUS_DF.sample(n=8, random_state=0).itertuples():
                f.write(f">{r.new_domain_id}\n{r.a_domain_sequence}\n")

        out = Path(tmp) / "out.pt"
        model = ADCLIP.load(checkpoint="complete", device="cpu")
        model.continue_pretrain(str(pairs_path), epochs=1, patience=1,
                                alignment_context=str(pool_path), out_checkpoint=str(out),
                                val_pairs_csv=str(val_path))

        snapshot_file = motifs.snapshot_path(str(out))
        assert snapshot_file.exists(), "CPT must leave a motif snapshot beside the checkpoint"

        written = motifs.read_snapshot(snapshot_file)
        new_rows = written[written["source"] == motifs.SOURCE_CPT_PAIR]
        assert len(new_rows) == len(sub_rows)

        # visible both to a fresh load reading the sidecar, and in the session that trained
        reloaded = ADCLIP.load(checkpoint=str(out), device="cpu").motif_index
        for code in new_rows["code"]:
            assert code in reloaded
            assert code in model.motif_index
