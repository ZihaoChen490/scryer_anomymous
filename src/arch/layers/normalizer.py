"""
Independent Normalizer, does not depend on POCO framework
Copied from POCO and modified, removed POCO dependencies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MuStdModel(nn.Module):
    """Mean-Std prediction model"""

    def __init__(self, Tin, hidden_dim=64, datum_size=None, separate_projs=False):
        super(MuStdModel, self).__init__()

        self.linear = nn.Linear(Tin + 2, hidden_dim)
        if not separate_projs:
            self.proj = nn.Linear(hidden_dim, 2)
        else:
            # Simplified version: don't use BatchedLinear, use regular Linear
            self.proj = nn.ModuleList([nn.Linear(hidden_dim, 2) for _ in datum_size])
        self.separate_projs = separate_projs

        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize parameters"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.zeros_(p)

    def forward(self, x_list):
        """
        x_list: list of tensors, each of shape (L, B, D)
        return: tensor of shape (sum(B * D), 2)
        """
        results = []
        for i, x in enumerate(x_list):
            if x.size(1) == 0:
                results.append(torch.zeros((0, 2), device=x.device))
                continue
            mean = torch.mean(x, dim=0, keepdim=True)
            std = torch.sqrt(torch.var(x, dim=0, keepdim=True, unbiased=False) + 1e-5)
            x = torch.cat((x, mean, std), dim=0)  # L + 2, B, D
            x = x.permute(1, 2, 0)  # B, D, L + 2
            x = self.linear(x)
            x = F.relu(x)
            proj = self.proj if not self.separate_projs else self.proj[i]
            x = proj(x)  # B, D, 2
            results.append(x.reshape(-1, 2))
        return torch.cat(results, dim=0)


class MuStdWrapper(nn.Module):
    """Independent MuStdWrapper, does not depend on POCO configuration class"""

    def __init__(
        self,
        seq_length,
        pred_length,
        datum_size,
        normalize_input=True,
        mu_module_mode="original",
        std_module_mode="original",
        mu_std_separate_projs=False,
    ):
        super(MuStdWrapper, self).__init__()

        self.Tin = seq_length - pred_length
        self.normalize_input = normalize_input
        self.mu_module_mode = mu_module_mode
        self.std_module_mode = std_module_mode

        self.datum_size = datum_size
        print(
            f"Normalizer: normalize_input {self.normalize_input}, mu_mode {self.mu_module_mode}, std_mode {self.std_module_mode}"
        )

        self.mustd = MuStdModel(
            self.Tin, datum_size=datum_size, separate_projs=mu_std_separate_projs
        )

    def normalize(self, x_list, concat_output=False):
        """
        x_list: list of tensors, each of shape (L, B, D)
        concat_output: if True, return single tensor, else return list
        """
        self.bsz = bsz = [xx.size(1) for xx in x_list]
        self.L = L = x_list[0].size(0)
        x = torch.cat(
            [xx.reshape(L, b * d) for xx, b, d in zip(x_list, bsz, self.datum_size)],
            dim=1,
        ).transpose(0, 1)

        if (
            not self.normalize_input
            and self.mu_module_mode == "none"
            and self.std_module_mode == "none"
        ):
            return x if concat_output else x_list

        mu, std = self.mustd(x_list).chunk(2, dim=1)
        x_mean, x_std = x.mean(dim=1, keepdim=True), x.std(dim=1, keepdim=True)

        # Mu mode
        if self.mu_module_mode == "last":
            mu = x[:, -1:]
        elif self.mu_module_mode == "original":
            mu = x_mean
        elif self.mu_module_mode == "combined":
            mu = mu + x_mean
        elif self.mu_module_mode == "last_combined":
            mu = mu + x[:, -1:]
        elif self.mu_module_mode == "learned":
            mu = mu
        elif self.mu_module_mode == "none":
            mu = torch.zeros_like(mu)
        else:
            raise ValueError(f"Unknown mu_module_mode {self.mu_module_mode}")

        if self.normalize_input:
            x = (x - x_mean) / (x_std + 1e-6)

        # Std mode
        if self.std_module_mode == "original":
            std = x_std
        elif self.std_module_mode == "learned":
            std = std
        elif self.std_module_mode == "learned_exp":
            std = torch.exp(std)
        elif self.std_module_mode == "learned_softplus":
            std = F.softplus(std)
        elif self.std_module_mode == "combined":
            std = std + x_std
        elif self.std_module_mode == "combined_exp":
            std = torch.exp(std + torch.log(x_std + 1e-6))
        elif self.std_module_mode == "combined_softplus":
            val = torch.log(torch.exp(x_std) - 1 + 1e-6)
            std = F.softplus(std + val)
        elif self.std_module_mode == "none":
            std = torch.ones_like(std)
        else:
            raise ValueError(f"Unknown std_module_mode {self.std_module_mode}")

        self.params = (mu, std)
        if not concat_output:
            split_size = [b * d for b, d in zip(bsz, self.datum_size)]
            x = torch.split(x.transpose(0, 1), split_size, dim=1)
            x = [xx.reshape(L, b, d) for xx, b, d in zip(x, bsz, self.datum_size)]

        return x

    def unnormalize(self, x):
        """
        x: list of tensors, each of shape (L, B, D)
        return: list of unnormalized tensors
        """
        if (
            not self.normalize_input
            and self.mu_module_mode == "none"
            and self.std_module_mode == "none"
        ):
            return x

        # Use actual batch sizes from x (may differ from normalize time, e.g., validation)
        actual_bsz = [xx.size(1) for xx in x]  # Actual batch sizes from predictions
        L = self.L if hasattr(self, "L") else x[0].size(0)
        mu, std = self.params

        # Split mu and std using stored bsz (from normalize time)
        # But we'll reshape using actual batch sizes
        stored_bsz = self.bsz if hasattr(self, "bsz") else actual_bsz
        split_size = [b * d for b, d in zip(stored_bsz, self.datum_size)]
        mu = torch.split(mu, split_size, dim=0)
        mu = [xx.reshape(b, d) for xx, b, d in zip(mu, stored_bsz, self.datum_size)]
        std = torch.split(std, split_size, dim=0)
        std = [xx.reshape(b, d) for xx, b, d in zip(std, stored_bsz, self.datum_size)]

        preds = []
        for xx, m, s, d, actual_b in zip(x, mu, std, self.datum_size, actual_bsz):
            # Handle empty batches
            if xx.numel() == 0 or m.numel() == 0 or s.numel() == 0:
                preds.append(xx)  # Return as-is if empty
                continue

            # xx shape: (pred_len, actual_B, D)
            # m, s shape: (stored_B, D)
            # If batch sizes differ, we need to handle it
            # Option 1: Use the last stored_B samples (if actual_B > stored_B)
            # Option 2: Repeat if actual_B < stored_B
            # Option 3: Use mean/std (most robust)

            stored_b = m.shape[0]
            if actual_b != stored_b:
                # Batch sizes differ (e.g., validation vs training)
                # Use mean and std across stored batch dimension for robustness
                m = m.mean(dim=0, keepdim=True)  # (1, D)
                s = s.mean(dim=0, keepdim=True)  # (1, D)
                # Expand to match actual batch size
                m = m.expand(actual_b, -1)  # (actual_B, D)
                s = s.expand(actual_b, -1)  # (actual_B, D)

            # xx shape: (pred_len, actual_B, D)
            # m, s shape: (actual_B, D)
            # Expand m and s to (1, actual_B, D) for explicit broadcasting
            if xx.dim() == 3 and m.dim() == 2:
                m = m.unsqueeze(0)  # (1, actual_B, D)
                s = s.unsqueeze(0)  # (1, actual_B, D)
            preds.append(xx * s + m)

        self.params = None
        return preds
