# EpiStrata

## Overview

**EpiStrata: multi-scale prediction of chromatin signals and DNA methylation from personal genomes for non-coding variant interpretation.**

Deep sequence-to-function models learned gene regulation from a single reference genome and a single genomic scale, so they miss personal variant effects and the cross-scale interplay between chromatin signals and DNA methylation. `EpiStrata` is the first context-aware, mixed-resolution framework that integrates personal genomes and transcription factor expression to jointly predict broad chromatin signals and single-CpG methylation. It is implemented in python using pytorch and pytorch-lightning. Here we provide the core codes and the pre-trained models.

Two innovations drive it:

1) **Cross-sample training on personal genomes.** EpiStrata was trained and evaluated on the methylomes of 487 GTEx samples from 165 donors across 29 tissues, together with eight ENTEx chromatin tracks. Departing from models that optimize absolute methylation alone, a cross-sample loss directly targets methylation *differences* between samples at the same genomic locus, which forces the model to learn variation across tissues and individuals rather than across genomic regions.
2) **A coupled, two-module architecture across scales.** A long-range genomic language module captures regional chromatin and methylation dependencies, and a nucleotide-resolution U-Net module encodes local sequence context around each CpG. The two are integrated by Feature-wise Linear Modulation (FiLM), so local base-pair representations are conditioned on the broader regulatory state.

On unseen genomic regions, donors and tissues, EpiStrata predicted CpG-level methylation more accurately than existing context-aware models (MELODY-G, MethylProphet) and captured the cross-tissue and cross-individual differences those models largely missed, while improving all eight chromatin tracks over the pretrained model. Adding EpiStrata's predicted epigenome to a genotype-only model (PrediXcan) significantly improved cross-individual gene expression prediction, and EpiStrata inferred strong meQTL directions zero-shot — bringing sequence-based models closer to explaining how personal genetic variation shapes tissue-specific regulation.

This repository provides the two models that make up the framework:

1) **the base model** (`epistrata.base_model`), the long-range module, which predicts eight chromatin tracks and methylation at 128 bp resolution over 128 kb windows;
2) **the CpG model** (`epistrata.cpg_model`), which predicts methylation at individual CpG sites on top of the frozen base model, and is the model used for the single-CpG analyses.

Neither model takes measured chromatin marks, measured methylation, or any other ground-truth epigenetic signal as input: the inputs are the personal genome sequence and transcription factor features.

The long-range module adapts [EpiGePT](https://github.com/ZjGaothu/EpiGePT) (Zeng lab); please cite EpiGePT alongside this repository.

## Pre-requisite packages

EpiStrata was developed on an HPC, with the following system information:
Linux login1 5.14.0-741.34.1.el9_9.x86_64 #1 SMP PREEMPT_DYNAMIC Fri Dec 11 21:28:44 UTC 2026 x86_64 GNU/Linux
Training and inference require at least one NVIDIA GPU; no other non-standard hardware is required.

The package versions of the environment the released models were trained in are in `environment.yml`:

```
conda env create -f environment.yml
conda activate epistrata
```

Newer pytorch and pytorch-lightning are not drop-in replacements: the `setup` / `configure_optimizers` contract and the `training_step` signature changed after pytorch-lightning 1.2.

## Usage

There are two core modules:
1) `epistrata/base_model/epistrata_base.py`, the bin-level base model (class `EpiStrataBase`).
2) `epistrata/cpg_model/epistrata_cpg.py`, the single-CpG model on the frozen base (class `EpiStrataCpG`).

Each module holds one configuration: the configuration that trained the released checkpoint. The research code these were flattened from selected among ~130 environment switches; in the released code every such value is a plain constant, with a comment naming the setting it came from. The module docstring of each model lists what was dropped, and what is kept but unused.

Put the repository root on `PYTHONPATH`, then import as `epistrata.base_model.*` and `epistrata.cpg_model.*`.

### Load the base model

`EpiStrataBase` takes the EpiGePT backbone as its first argument, so it is constructed and then given the checkpoint's `state_dict` (`load_from_checkpoint` cannot build it). The keyword values below are the released run's own:

```python
import torch
from epistrata.base_model import EpiGePT
from epistrata.base_model.config import WORD_NUM, TF_DIM, BATCH_SIZE
from epistrata.base_model.epistrata_base import EpiStrataBase

backbone = EpiGePT.EpiGePT(WORD_NUM, TF_DIM, BATCH_SIZE)
model = EpiStrataBase(
    backbone, BATCH_SIZE,
    lambda_meth=6.0, lambda_epi=1.0,
    lr_backbone=2e-5, lr_meth_head=1e-4, warmup_steps=1000,
    epi_normalize=True, meth_dropout=0.0,
    locus_dir=<roadmap prior directory>, locus_loo=False,
    lambda_rank=1.0, rank_tau=0.05, rank_margin=0.05, samples_per_batch=12,
)
sd = torch.load(<base checkpoint>, map_location='cpu')['state_dict']
model.load_state_dict(sd)
```

The base model predicts methylation as a deviation from the Roadmap locus prior, `sigmoid(logit(mu) + raw)`, so `locus_dir` must point at a prior directory built by the data preparation step. The base model was trained in **fp32**: its prior-offset term mixes the float32 prior with the activation and fails under fp16 autocast.

### Load the CpG model

The CpG model is built on the frozen base, wrapped by `ExtendedEpiGePT_DtmLayerProbLoss.ExtendedEpiGePT`:

```python
import torch
from epistrata.cpg_model import EpiGePT, ExtendedEpiGePT_DtmLayerProbLoss as frozen_base
from epistrata.cpg_model.config import WORD_NUM, TF_DIM, BATCH_SIZE
from epistrata.cpg_model.epistrata_cpg import EpiStrataCpG

backbone = EpiGePT.EpiGePT(WORD_NUM, TF_DIM, BATCH_SIZE)
pretrained = frozen_base.ExtendedEpiGePT(backbone, BATCH_SIZE)
model = EpiStrataCpG(pretrained, BATCH_SIZE)
sd = torch.load(<CpG checkpoint>, map_location='cpu')['state_dict']
model.load_state_dict(sd)
```

The CpG checkpoint carries the frozen base's weights as well (`base.*`, `fc_epigenetic.*`), so this single `load_state_dict` restores both stages. Five modules in the checkpoint are built but never used by `forward` (`local_encoder`, `fc_cpg_meth`, `ln_v4_region`, `ln_v4_epi`, `fc_bin_meth`); they are kept so that `strict=True` succeeds, and the module docstring says why for each.

The CpG model predicts a deviation from the per-CpG Roadmap prior, so the prior is not optional: set `CPG4_PRIOR_DIR` for training, or pass the prior to inference. Without it every prediction is missing the `logit(mu)` term. The CpG model was trained in fp16 (`CPG_PRECISION=16`).

### Pre-trained models

We provide two pre-trained models: the bin-level base model (`fa_classifier_2026-10-15_epoch=05.ckpt`, 846,880,273 bytes) and the single-CpG model (`fa_classifier_2026-10-23_step=120000.ckpt`, 395,927,341 bytes). Due to the limit of file size on GitHub, we deposit these two models on Zenodo:

https://doi.org/10.5281/zenodo.25403112

```
sha256  994f578171794f798b08ccd37e0bce8d25a5c03fea9fbc6f72c129460925c26b  fa_classifier_2026-10-15_epoch=05.ckpt
sha256  bb59ad4c71177294826d010113efefb5677b58dcd9d8d0fba79cd8de189c85a8  fa_classifier_2026-10-23_step=120000.ckpt
```

Both are pytorch-lightning checkpoints. The CpG model is the one to use for single-CpG methylation; the base model is needed only to train a new CpG model, since the CpG checkpoint already contains the frozen base.

The released weights cannot be reproduced bit for bit, because the CpG model was trained with fp16 autocast and `cudnn.benchmark`, and the GPU kernels and dataloader workers are not deterministic. What this code does reproduce, and what we checked against the released checkpoints, is that both load with `strict=True` with no missing, extra or mis-shaped tensors; that the CpG optimiser rebuilds the four parameter groups the checkpoint records; that `setup('fit')` rebuilds the released data split (248 training and 24 validation samples, 8,339 windows with chr8 and chr18 held out, 2,726,654 training CpGs); and that training steps run with finite losses while no frozen parameter moves.

## Citation

<!-- TODO before release: manuscript citation and link -->
