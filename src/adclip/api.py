
import json
import numpy as np
import pandas as pd
import torch
import os
from . import alignment, config, corpus, cpt as cpt_module, features, motifs, retrieval
from . import substrates as substrates_module
from .model import DualEncoder


class ADCLIP:
    def __init__(self, model: DualEncoder, device: str, checkpoint_name: str):
        self.model = model
        self.device = device
        self.checkpoint_name = checkpoint_name  # "paper checkpoint" | "complete" | a path
        self._motif_index = None
        self._motif_snapshot_df = None  # set by continue_pretrain, before any checkpoint is written


    @classmethod
    def load(cls, checkpoint: str = "complete", device: str = "cpu") -> "ADCLIP":
        path = config.checkpoint_path(checkpoint)
        model = DualEncoder(**config.MODEL_CTOR_ARGS)
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)
        model.eval()
        return cls(model, device, checkpoint)

    def save(self, out_path, meta: dict = None, motifs_df: pd.DataFrame = None):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        torch.save(self.model.state_dict(), out_path)
        print(f"Saved checkpoint: {out_path}")
        if meta is not None:
            sidecar = config.sidecar_meta_path(out_path)
            with open(sidecar, "w") as f:
                json.dump(meta, f, indent=2)
            print(f"Saved checkpoint metadata: {sidecar}")
        if motifs_df is not None:
            snapshot = config.sidecar_motifs_path(out_path)
            motifs.write_snapshot(motifs_df, snapshot)
            print(f"Saved training-motif snapshot: {snapshot} ({len(motifs_df)} rows)")

    @property
    def motif_index(self) -> dict:
        """{code: {substrate: n_training_domains}} for the data behind this checkpoint.

        Built from the checkpoint's own `.motifs.csv` snapshot when one exists, so
        CPT pairs stay visible long after the csv they came from is gone; the
        shipped checkpoints have no snapshot and fall back to the bundled corpus.
        """
        if self._motif_index is None:
            self._motif_index = motifs.load_motif_index(
                self.checkpoint_name, snapshot_df=self._motif_snapshot_df)
        return self._motif_index

  
    def query_adomain(self, sequences, substrate_smiles: dict = None,
                       alignment_context: str = "training", top_k: int = None,
                       threads: int = 4, aligned_fasta: str = None,
                       save_alignment_path: str = None) -> pd.DataFrame:
        """

        sequences: {id: raw_sequence} dict, or a FASTA path.
        substrate_smiles: optional
        {name: smiles} pool to rank against; None -> the 43-substrate default set of corpus.
        aligned_fasta: optional precomputed alignment; skips MUSCLE. Must contain the 1AMU row
        and every query ID.
        save_alignment_path: optional path to write MUSCLE's alignment to, for reuse as aligned_fasta.

        """
        if isinstance(sequences, str):
            if not os.path.exists(sequences):
                raise FileNotFoundError(f"FASTA path not found: {sequences!r}")
            seq_dict = alignment.read_fasta(sequences)
        else:
            seq_dict = dict(sequences)

        aligned = alignment.align_new_sequences(seq_dict, alignment_context=alignment_context,
                                                threads=threads,
                                                aligned_fasta=aligned_fasta,
                                                save_alignment_path=save_alignment_path)

        if substrate_smiles:
            substrate_ids, substrate_latents = substrates_module.custom_substrates_latents(
                self.model, substrate_smiles, self.device)
        else:
            substrate_ids, substrate_latents = substrates_module.default_substrates_latents(self.model, self.device)

        frames = []
        for seq_id, seq in seq_dict.items():
            code_idx = aligned[seq_id]["code_idx"]
            onehot = features.build_adomain_onehot(seq, code_idx)[None]
            z_ad = self.model.project_adomain_latent(onehot, device=self.device)[0]
            frames.append(retrieval.rank_against_pool(
                seq_id, z_ad, substrate_ids, substrate_latents, target_col="substrate", top_k=top_k,
                unresolved_positions=aligned[seq_id]["unresolved_positions"],
                code=features.code_idx_to_residues(seq, code_idx), code_idx=code_idx))
        return motifs.annotate(pd.concat(frames, ignore_index=True), self.motif_index)

   
    def query_substrate(self, smiles: str, retrieval_pool: str = None,
                            alignment_context: str = "training", top_k: int = None,
                            threads: int = 4, aligned_fasta: str = None,
                            save_alignment_path: str = None) -> pd.DataFrame:

        if retrieval_pool is None and (aligned_fasta is not None or save_alignment_path is not None):
            raise ValueError("aligned_fasta / save_alignment_path only apply with retrieval_pool; "
                             "the bundled corpus is already aligned.")

        z_aa = substrates_module.generate_latent_from_smiles(self.model, smiles, self.device)

        if retrieval_pool is None:
            corpus_df = corpus.load_default_corpus_df()
            adomain_ids, adomain_latents, code_map, code_idx_map = corpus.build_latent_adomains_from_df(
                self.model, corpus_df, self.device)
            unresolved_map = {i: [] for i in adomain_ids}
        else:
            adomain_ids, adomain_latents, unresolved_map, code_map, code_idx_map = corpus.build_latent_adomains_from_fasta(
                self.model, retrieval_pool, self.device, alignment_context=alignment_context,
                threads=threads,
                aligned_fasta=aligned_fasta, save_alignment_path=save_alignment_path)

        df = retrieval.rank_against_pool(smiles, z_aa, adomain_ids, adomain_latents,
                                          target_col="a_domain_id", top_k=top_k)
        df["unresolved_positions"] = df["a_domain_id"].map(unresolved_map)
        df["code"] = df["a_domain_id"].map(code_map)
        df["code_idx"] = df["a_domain_id"].map(code_idx_map)
        return motifs.annotate(df, self.motif_index)


    def continue_pretrain(self, pairs_csv: str, lr: float = 1e-4, epochs: int = 50,
                            patience: int = 5,
                            batch_size: int = 64, alignment_context: str = "training",
                            threads: int = 4,
                            val_pairs_csv: str = None, val_split: str = "substrate",
                            out_checkpoint: str = None) -> "ADCLIP":
        def _validate_pairs_columns(df, label):
            if "a_domain_sequence" not in df.columns:
                raise ValueError(f"{label} csv is missing required column: 'a_domain_sequence'")
            if "smiles" not in df.columns and "substrate_name" not in df.columns:
                raise ValueError(
                    f"{label} csv must have a 'smiles' column (for brand-new substrates) "
                    f"and/or a 'substrate_name' column (for substrates the checkpoint already knows)")

        pairs_df = pd.read_csv(pairs_csv)
        _validate_pairs_columns(pairs_df, "pairs")

        val_pairs_df = None
        if val_pairs_csv is not None:
            val_pairs_df = pd.read_csv(val_pairs_csv)
            _validate_pairs_columns(val_pairs_df, "val_pairs")

        base_meta = config.checkpoint_meta(self.checkpoint_name)

        self.model, report = cpt_module.continue_pretrain(
            self.model, self.checkpoint_name, pairs_df, self.device,
            lr=lr, epochs=epochs, patience=patience,
            batch_size=batch_size, alignment_context=alignment_context, threads=threads,
            val_pairs_df=val_pairs_df, val_split=val_split)

        print("\n[cpt] new-pair cosine, before vs after:")
        print(report["new_pairs"].to_string(index=False))
        print("\n[cpt] catastrophic-forgetting check (capped sample of train substrates), before vs after:")
        print(report["forgetting_check"].to_string(index=False))
        if "zero_shot_check" in report:
            print("\n[cpt] zero-shot check (substrates the base checkpoint never trained on), before vs after:")
            print(report["zero_shot_check"].to_string(index=False))

        # Snapshot the labelled data this checkpoint has now seen, so later queries can
        # flag motifs from the new pairs and not just from the bundled corpus. Cached on
        # the instance too, since without out_checkpoint there is no sidecar to read back.
        self._motif_snapshot_df = motifs.build_snapshot(
            cpt_pairs_df=report.get("cpt_pairs_df"),
            cpt_val_pairs_df=report.get("cpt_val_pairs_df"))
        self._motif_index = None

        if out_checkpoint:
            new_meta = {**base_meta, "desc_mean": report["desc_mean"], "desc_std": report["desc_std"],
                        "held_out_substrates": report["held_out_substrates"]}
            self.save(out_checkpoint, meta=new_meta, motifs_df=self._motif_snapshot_df)
        self.checkpoint_name = out_checkpoint or f"{self.checkpoint_name}+cpt"
        self._last_cpt_report = report
        return self
