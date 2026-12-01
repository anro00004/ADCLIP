# ADCLIP

![ADCLIP architecture](docs/ADCLIP.png)

ADCLIP frames A-domain specificity as a dual-modality retrieval problem. A substrate encoder and an A-domain encoder jointly map their respective inputs into a shared latent space, where compatibility is measured by cosine similarity. The model is trained contrastively, pulling matched substrate--A-domain pairs together and pushing mismatched pairs apart. At inference, retrieval is bidirectional: given a query substrate, ADCLIP ranks A-domains by similarity, and vice versa.


- **`query_adomain`** — give one or more raw A-domain sequences, get every
  known substrate ranked by cosine similarity.
- **`query_substrate`** — give a substrate SMILES, get a corpus of A-domain
  sequences ranked by cosine similarity (the bundled training corpus by
  default, or your own FASTA).
- **`cpt`** — continual pretraining: give new (A-domain sequence, activating
  substrate SMILES) pairs, they get folded into the existing training data,
  and training continues from a chosen checkpoint.

## Install

```
pip install -e .
```

Also requires the **MUSCLE** alignment binary on `PATH` — not a pip
package. See `docs/ENVIRONMENT.md`.

## Why alignment at all?

The model is based on a fixed set of 16 specificity-determining residues, 
numbered against the reference sequence (PDB: 1AMU, https://www.rcsb.org/structure/1AMU).
A raw sequence has no inherent "position 210" until it's aligned against that reference.
So every new sequence goes through a quick MUSCLE alignment step first

To skip it on later runs, save the alignment once with `--save_alignment` and
pass it back with `--aligned_fasta`. The saved file contains the 1AMU row and
your sequence IDs, which is what `--aligned_fasta` requires; you still pass the
unaligned FASTA (`--fasta` / `--retrieval_pool`) alongside it.

```
# first run: align with MUSCLE and keep the result
adclip query_adomain --fasta new.fasta --save_alignment new_aln.fasta

# later runs: skip MUSCLE
adclip query_adomain --fasta new.fasta --aligned_fasta new_aln.fasta
```

## CLI

```
adclip query_adomain --fasta new.fasta [--substrates smiles.csv] [--alignment_context training|path.fasta] \
    [--aligned_fasta aln.fasta | --save_alignment aln.fasta] \
    [--checkpoint complete|path] [--top_k 20] [--out results.csv]

adclip query_substrate --smiles "..." [--retrieval_pool candidates.fasta] \
    [--alignment_context training|path.fasta] \
    [--aligned_fasta aln.fasta | --save_alignment aln.fasta] \
    [--checkpoint complete|path] [--top_k 20] [--out results.csv]

adclip cpt --pairs new_pairs.csv --checkpoint complete \
    [--lr 1e-4] [--epochs 50] [--patience 5] [--batch_size 64] \
    [--alignment_context training|path.fasta] [--threads 4] [--val_pairs val_pairs.csv] [--val_split substrate|row] \
    --out my_checkpoint.pt
```

`--substrates smiles.csv` columns: `name,smiles`.
`--aligned_fasta` / `--save_alignment` for `query_substrate` only apply with
`--retrieval_pool` (the bundled corpus is already aligned).
`--retrieval_pool` is the set of A-domains that get ranked; `--alignment_context`
is only extra sequences aligned alongside them to place the anchor columns, and
is never ranked. It has no effect with `--aligned_fasta`, which already fixes
those columns, and passing both is an error.
`--pairs new_pairs.csv` columns: `a_domain_sequence`, plus `smiles` (for a
brand-new substrate) and/or `substrate_name` (for a substrate the checkpoint
already knows).

## Python API

```python
from adclip import ADCLIP

model = ADCLIP.load(checkpoint="complete")  # or a .pt path

# A-domain -> ranked substrates
df = model.query_adomain("new.fasta", save_alignment_path="aln.fasta")   # first run
df = model.query_adomain("new.fasta", aligned_fasta="aln.fasta")

# substrate -> ranked A-domains (SMILES required)
df = model.query_substrate("C1CCNC(C1)C(=O)O")

# continual pretraining on new pairs
model.continue_pretrain("new_pairs.csv", out_checkpoint="my_checkpoint.pt")
```

## Checkpoint

- **`complete`** — trained on the full (motif-deduplicated) dataset, all 43
  substrates included. Epoch count (9) picked via cross-validation.


## Repo layout

```
src/adclip/      --- the package
  data/          --- checkpoints, fingerprints, 1AMU reference, training corpus
    checkpoints/
      complete.pt
tests/           --- alignment round-trip, query, and CPT smoke tests
docs/            --- environment prerequisites
```
