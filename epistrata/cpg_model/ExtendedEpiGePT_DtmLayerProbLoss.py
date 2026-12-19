import torch
from transformers import EncoderDecoderModel, BertConfig,EncoderDecoderConfig,BertTokenizer,BertModel
import numpy as np
import sys,os
import pandas as pd
import argparse
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score,roc_curve
import math

import torch.nn.functional as F
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from transformers import AdamW
from scipy.stats import pearsonr
torch.backends.cudnn.deterministic = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from epistrata.cpg_model.config import *
from epistrata.cpg_model.dataset import GenomicData

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

class ExtendedEpiGePT(pl.LightningModule):
    def __init__(self, pretrained_model, batch_size, 
    			 hidden_dim=8, fc_last_dim=128, 
                 sigmoid_factor: float = 10.0, ema_momentum: float = 0.99,
                 prior_std: float = 0.1):
        """
        Args:
            pretrained_model: pre-trained EpiGePT model
            batch_size: batch size
            fc_last_dim: output dim of fc1 from pretrained EpiGePT
            sigmoid_factor: weighting factor for methylation loss
            ema_momentum: EMA momentum for dynamic weighting
            prior_std: standard deviation for KL regularization
        """
        super().__init__()
        self.batch_size = batch_size
        self.base = pretrained_model  # pre-trained EpiGePT
        self.fc_last_dim = fc_last_dim
        self.hidden_dim = hidden_dim

        # Deterministic epigenetic prediction (8 markers)
        self.fc_epigenetic = nn.Sequential(
            nn.LayerNorm(fc_last_dim),
            nn.Linear(fc_last_dim, hidden_dim)
        )

        # Methylation prediction head (uses seq_embed + predicted epigenetic signals)
        self.fc_meth = nn.Sequential(
            nn.LayerNorm(fc_last_dim + hidden_dim),
            nn.Linear(fc_last_dim + hidden_dim, 1),
            nn.Sigmoid()
        )

        # EMA buffers for weighted loss
        self.sigmoid_factor = sigmoid_factor
        self.ema_momentum = ema_momentum
        self.register_buffer("avg_loss_meth", torch.tensor(1.0))
        self.register_buffer("avg_loss_kl", torch.tensor(1.0))

        # Prior standard deviation for KL
        self.register_buffer("prior_std", torch.ones(hidden_dim) * prior_std)

        # Save hyperparameters (ignore pretrained_model for PL logging)
        # self.save_hyperparameters()
        self.save_hyperparameters('batch_size', 'hidden_dim', 'fc_last_dim', 'sigmoid_factor', 'ema_momentum', 'prior_std')


    def _compute_weighted_loss(self, loss_meth, loss_kl):
        """Dynamically weight methylation loss vs KL loss."""
        self.avg_loss_meth = self.ema_momentum * self.avg_loss_meth + (1 - self.ema_momentum) * loss_meth.detach()
        self.avg_loss_kl = self.ema_momentum * self.avg_loss_kl + (1 - self.ema_momentum) * loss_kl.detach()
        w_meth = self.sigmoid_factor / (self.avg_loss_meth + 1e-8)
        w_kl = 1.0 / (self.avg_loss_kl + 1e-8)
        return w_meth * loss_meth + w_kl * loss_kl, w_meth, w_kl

    def forward(self, batch_inputs_seq, batch_inputs_tf):
        """
        Forward pass:
        - Encode sequence using pretrained EpiGePT
        - Predict deterministic epigenetic signals
        - Predict methylation from sequence embedding + predicted epigenetic signals
        """
        # Pretrained sequence encoder
        x = self.base.convmodule(batch_inputs_seq)
        x = x.transpose(1, 2)
        x = torch.cat([x, batch_inputs_tf], dim=2)
        x = self.base.encoder(inputs_embeds=x)
        seq_embed = F.relu(self.base.fc1(x[0]))  # [B, L, fc_last_dim]

        # Predict epigenetic signals (deterministic)
        pred_epigenetic = self.fc_epigenetic(seq_embed)  # [B, L, 8]

        # Predict methylation using seq_embed + epigenetic prediction
        combined = torch.cat([seq_embed, pred_epigenetic], dim=-1)
        pred_meth = self.fc_meth(combined)  # [B, L, 1]

        return pred_epigenetic, pred_meth

    def training_step(self, batch, batch_idx):
        batch_inputs_seq, batch_inputs_tf, targets, targets_mask = batch
        B = batch_inputs_seq.size(0)

        # Split targets and masks
        target_epi = targets[..., :self.hidden_dim]         # [B, L, 8]
        target_meth = targets[..., self.hidden_dim:]        # [B, L, 1]
        mask_epi = targets_mask[..., :self.hidden_dim]      # [B, L, 8]
        mask_meth = targets_mask[..., self.hidden_dim:]     # [B, L, 1]

        # Forward pass
        pred_epi, pred_meth = self.forward(batch_inputs_seq, batch_inputs_tf)

        # Apply mask
        pred_epi_masked = pred_epi * mask_epi
        pred_meth_masked = pred_meth * mask_meth
        target_epi_masked = target_epi * mask_epi
        target_meth_masked = target_meth * mask_meth

        # Methylation loss (MSE)
        loss_meth = F.mse_loss(pred_meth_masked, target_meth_masked, reduction='sum') / (mask_meth.sum() + 1e-8)

        # KL-like loss: predicted epi vs tissue prior
        loss_kl = ((pred_epi_masked - target_epi_masked) ** 2 / (2 * self.prior_std**2)).mean()

        # Weighted total loss
        loss, w_meth, w_kl = self._compute_weighted_loss(loss_meth, loss_kl)

        # Logging
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_loss_meth", loss_meth, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_loss_kl", loss_kl, on_step=True, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        batch_inputs_seq, batch_inputs_tf, targets, targets_mask = batch

        # Split targets and masks
        target_epi = targets[..., :self.hidden_dim]         # [B, L, 8]
        target_meth = targets[..., self.hidden_dim:]        # [B, L, 1]
        mask_epi = targets_mask[..., :self.hidden_dim]      # [B, L, 8]
        mask_meth = targets_mask[..., self.hidden_dim:]     # [B, L, 1]

        # Forward pass
        pred_epi, pred_meth = self.forward(batch_inputs_seq, batch_inputs_tf)

        # Apply mask
        pred_epi_masked = pred_epi * mask_epi
        pred_meth_masked = pred_meth * mask_meth
        target_epi_masked = target_epi * mask_epi
        target_meth_masked = target_meth * mask_meth

        # MSE for methylation
        loss_meth = F.mse_loss(pred_meth_masked, target_meth_masked, reduction='sum') / (mask_meth.sum() + 1e-8)

        # KL-like loss for epigenetic signals
        loss_kl = ((pred_epi_masked - target_epi_masked) ** 2 / (2 * self.prior_std**2)).mean()

        # Weighted total loss
        loss, w_meth, w_kl = self._compute_weighted_loss(loss_meth, loss_kl)

        # Logging
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("val_loss_meth", loss_meth, on_step=True, on_epoch=True, prog_bar=True)
        self.log("val_loss_kl", loss_kl, on_step=True, on_epoch=True, prog_bar=True)

        return loss

    def configure_optimizers(self):
        # Train the entire model, including pretrained base
        return torch.optim.Adam([
            {'params': self.base.parameters(), 'lr': 5e-6},
            {'params': self.fc_epigenetic.parameters(), 'lr': 1e-3},
            {'params': self.fc_meth.parameters(), 'lr': 5e-5},
        ])

    def setup(self, stage):
        np.random.seed(123)
        train_idx = np.load('EpiGePT/data/encode/train_test_cells.npy')
        test_idx = np.load('EpiGePT/data/encode/valid_cells.npy')
        dataset = GenomicData(train_idx)
        train_size = int(0.9 * len(dataset))
        np.random.seed(123)
        self.dataset_train, self.dataset_val = torch.utils.data.random_split(
            dataset, [train_size, len(dataset) - train_size]
        )
        print(len(self.dataset_train), len(self.dataset_val))

    def train_dataloader(self):
        return DataLoader(self.dataset_train, batch_size=self.batch_size, shuffle=True, num_workers=10, drop_last=False)

    def val_dataloader(self):
        return DataLoader(self.dataset_val, batch_size=self.batch_size, num_workers=10)

