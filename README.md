# RRLDA

Reference-conditioned relational representations for predicting associations between long noncoding RNAs (lncRNAs) and diseases. This repository contains the **reference-conditioned direct CVAE** evaluated in the manuscript, the numerical benchmark used to fit it, the original held-out predictions, and scripts to reproduce the reported comparisons.

## Get the benchmark

```bash
git clone https://github.com/rlatkddnr122/RRLDA.git
cd RRLDA
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m rrlda.report verify
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. Python 3.11 was used for the release checks. The [feature matrices and association labels](benchmark/data), [100 train/test splits](benchmark/splits), and [saved test predictions](results/predictions.npz) are regular Git files. No account or additional data download is required for the reported RRLDA analyses. For a browser download, use [the repository ZIP](https://github.com/rlatkddnr122/RRLDA/archive/refs/heads/main.zip).

The common 2-core contains **1,662 lncRNAs, 220 diseases, and 9,920 recorded positive pairs**. Both node types have at least two incident positive edges in the benchmark before splitting. All 100 splits come from this **one benchmark**: four settings × five split seeds (41001–41005) × five folds (0–4). A key such as `both_s41001_f0` denotes one training/test partition. No external cohort is involved.

| Split prefix | What is held out |
| --- | --- |
| `warm` | Candidate pairs with training support for their endpoints |
| `lncRNA` | lncRNA groups |
| `disease` | Diseases |
| `both` | Both lncRNA groups and diseases. Test pairs are taken from their intersection. |

The binary `positive` matrix records known associations. Unreported, permitted pairs provide evaluation controls. `allowed` excludes protected unobserved pairs from training and testing. The lncRNA features have 640 sequence, 8 structure and 54 tissue-expression dimensions; disease features have 768 text, 220 semantic-similarity and 8 graph-structure dimensions. Alignment uses the IDs in `population.json`. Disease similarity columns are restricted to training diseases before use. See [data terms and attribution](benchmark/DATA_TERMS.md) before reusing the data. RNADisease-derived associations are provided for **noncommercial use with attribution**. The included code license notice is separate from the data terms.

## Recreate the paper results on CPU

```bash
python -m rrlda.report tables
python -m rrlda.report replay --split both_s41001_f0
python -m rrlda.report replay
python -m rrlda.report specificity
python -m rrlda.report specificity --overlap
python -m rrlda.report case
```

| Experiment | What the command computes |
| --- | --- |
| Main benchmark | `tables` aggregates 1,100 original model/split records (11 predictors). `replay` independently recalculates disease-macro AP and AUROC for RRLDA from individual held-out scores and labels on all 100 splits. |
| Both-cold ablation | `tables` aggregates 7 conditions on the same 25 splits. Five donor permutations are averaged within a split. Individual permutation draws are in [the results directory](results). |
| Disease specificity | `specificity` summarizes the original disease-input swap runs. `--overlap` calculates the overlap, Jaccard index and Spearman correlation of rankings from the archived predictions on common candidates. |
| Case study | `case` reconstructs the breast and prostate cancer rankings from the disease-cold split, seed 41001, fold 0. The two lists use 1,227 common unreported candidates. The [literature classifications](results/case_study.csv) and [cited publications](results/case_references.md) document the manual review. |

Within each split, AP and AUROC are averaged over diseases with at least one positive and one permitted unreported candidate. Average the five fold scores for each seed, then report the mean and sample standard deviation across the five seed means. For RRLDA the **both-cold mean AP is 0.139979 and AUROC is 0.686649**. The reference-only arm has AP 0.136012 and AUROC 0.686452.

## Train RRLDA from the frozen benchmark features

Install a CUDA-enabled PyTorch build compatible with the GPU. The release training check used Linux, an RTX 4090 and PyTorch 2.6.0+cu124. For this configuration:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m rrlda.train --split both_s41001_f0 --smoke
python -m rrlda.train --split both_s41001_f0 --controls
python -m rrlda.train --all --controls
```

Each full split fits its attention retrieval encoder (600 updates), LightGCN teacher (2,000 updates) and association model (50 epochs). For each epoch, all training positives and an equal number of permitted unreported pairs sampled without replacement enter minibatches. Two node-type-specific CVAEs condition on the query content and a weighted reference from up to eight same-type training nodes. The decoder directly estimates the missing graph representation. The association predictor averages eight sigmoid scores at inference. Training writes checkpoints, per-pair test scores and metrics under `runs/paper/`. Smoke-test outputs are kept under `runs/smoke/`. Completed runs are skipped; use a new `--output` directory when enabling additional controls for an already completed run.

To refit the four both-cold component models, run the following Bash loop. The main-model command with `--controls` also evaluates the conditional-prior mean, permuted donors and disease-input swaps wherever applicable.

```bash
for arm in ContentOnly DirectCVAE ReferenceOnly ReferenceResidualCVAE; do
  for seed in 41001 41002 41003 41004 41005; do
    for fold in 0 1 2 3 4; do
      python -m rrlda.train --arm "$arm" --split "both_s${seed}_f${fold}"
    done
  done
done
```

## Comparison models and verification

```bash
python -m rrlda.baselines --model CDELDA --split both_s41001_f0
```

The baseline entry point provides CDELDA, CDELDA-DT, MF, Popularity and Random. CDELDA uses its original 500 full-objective updates. The other five comparison methods (SIMCLDA, DSCMF, IPCARF, VGAELDA and LDA-VGHB) have archived fold results here and separate upstream reconstruction workflows. Those workflows can require restricted third-party data, separate environments or independently obtained code. See the [CDELDA reproducibility release](https://github.com/rlatkddnr122/CDELDA/tree/main/reproducibility/20260910) for prerequisites and deviations from the original baseline papers.

For the release check, both masks and node indices were regenerated for all 100 splits. Replaying the original RRLDA predictions agreed with the archived metrics within an absolute tolerance of 1e-10 for all 100 splits. A separate full retraining of `both_s41001_f0` from the released inputs produced AP **0.133899** and AUROC **0.712405** (archived **0.133908** and **0.712404**). This is a single-split retraining check. The larger replay check uses the saved predictions.

The benchmark is derived from [RNADisease v4.0](https://doi.org/10.1093/nar/gkac814) using the [CDELDA common 2-core benchmark](https://doi.org/10.3390/biomedicines14092121). Please cite both when using it.

