import os
import torch
import torch.nn as nn
import itertools
import sys
from pathlib import Path
from typing import List, Dict
import logging
from src.configs.configs import PRISMFMConfig

# === BEGIN POCO MULTI-SESSION MODELS (inlined) ===
__all__ = [
    "MultiSessionWrapper",
    "MultiSessionSharedWrapper",
    "Autoregressive",
    "MultiAutoregressive",
    "TCN",
    "MultiTCN",
    "DLinear",
    "MultiDLinear",
    "MultiNLinear",
    "TexFilter",
    "PaiFilter",
    "Latent_to_Obs",
    "LatentModel",
    "Decoder",
    "NetFormer",
]

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from src.poco.models import single_session_models as single_models
import itertools

from src.configs.configs import SupervisedLearningBaseConfig, NeuralPredictionConfig
from src.poco.models.model_utils import get_rnn, get_pretrained_model, get_rnn_from_config
from src.poco.models.layers.transformer import XcodeYtimeDecoder
from src.poco.models.poyo.poyo import POYO
from src.poco.models.layers.normalizer import MuStdWrapper, BatchedLinear, RevIN
from src.poco.models.layers.netformer import BaseNetFormer
from src.configs.configs import DEVICE

_CONDITIONING_WARNING_EMITTED = False


def _sanitize_decoder_conditioning(config, hidden_dim):
    global _CONDITIONING_WARNING_EMITTED
    conditioning = getattr(config, "conditioning", "none")
    conditioning_dim = getattr(config, "conditioning_dim", None)
    conditioning_layers = getattr(config, "conditioning_layers", 1)
    if conditioning == "mlp":
        if not isinstance(conditioning_dim, int) or conditioning_dim <= 0:
            if not _CONDITIONING_WARNING_EMITTED:
                logging.warning(
                    "conditioning_dim missing; disabling conditioning "
                    "(got %r, hidden_dim=%s)",
                    conditioning_dim,
                    hidden_dim,
                )
                _CONDITIONING_WARNING_EMITTED = True
            conditioning = "none"
            conditioning_dim = None
        if not isinstance(conditioning_layers, int) or conditioning_layers <= 0:
            conditioning_layers = 1
    return conditioning, conditioning_dim, conditioning_layers


class MultiSessionWrapper(nn.Module):
    # A wrapper for models that work on a single session of data, define a model for each session

    def __init__(
        self,
        config: NeuralPredictionConfig,
        model_class,
        input_sizes,
        model_kwargs={},
        add_normalizer=False,
    ):
        super().__init__()
        if len(input_sizes) > 1:
            print(
                f"WARNING: Using separate models for each session, consider using shared backbone instead"
            )
        input_sizes = list(itertools.chain(*input_sizes))
        self.models = nn.ModuleList(
            [
                model_class(config, input_size, **model_kwargs)
                for input_size in input_sizes
            ]
        )

        self.add_normalizer = add_normalizer
        if add_normalizer:
            self.normalizer = MuStdWrapper(config, input_sizes)

    def forward(self, x, **kwargs):
        if self.add_normalizer:
            x = self.normalizer.normalize(x, concat_output=False)
        preds = [model(xx, **kwargs) for model, xx in zip(self.models, x)]
        if self.add_normalizer:
            preds = self.normalizer.unnormalize(preds)
        return preds


class MultiSessionSharedWrapper(nn.Module):
    # a wrapper that assumes some shared latent space and separate linear projections for each session

    def __init__(
        self,
        config: NeuralPredictionConfig,
        model_class,
        input_sizes,
        model_kwargs={},
        linear_proj=True,
        add_normalizer=False,
    ):
        super().__init__()
        input_sizes = list(itertools.chain(*input_sizes))
        self.shared_model = model_class(config, config.hidden_size, **model_kwargs)
        if linear_proj:
            print(f"Using shared backbone with dim {config.hidden_size}")
            self.in_projs = nn.ModuleList(
                [nn.Linear(size, config.hidden_size) for size in input_sizes]
            )
            self.out_projs = nn.ModuleList(
                [nn.Linear(config.hidden_size, size) for size in input_sizes]
            )
        else:
            print(
                f"Using shared backbone without linear projection, the model must be agnostic to input size"
            )

        if add_normalizer:
            self.normalizer = MuStdWrapper(config, input_sizes)
        self.add_normalizer = add_normalizer

    def forward(self, x, **kwargs):
        # x: list of tensors, each of shape (L, B, D)
        if self.add_normalizer:
            x = self.normalizer.normalize(x, concat_output=False)
        if hasattr(self, "in_projs"):
            x = [proj(xx) for proj, xx in zip(self.in_projs, x)]
        bsz = [xx.size(1) for xx in x]
        x = torch.cat(x, dim=1)
        x = self.shared_model(x, **kwargs)
        x = torch.split(x, bsz, dim=1)
        if hasattr(self, "out_projs"):
            x = [proj(xx) for proj, xx in zip(self.out_projs, x)]
        if self.add_normalizer:
            x = self.normalizer.unnormalize(x)
        return x


class Autoregressive(MultiSessionWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__(
            config, single_models.Autoregressive, input_size, add_normalizer=True
        )


class MultiAutoregressive(MultiSessionSharedWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__(
            config,
            single_models.Autoregressive,
            input_size,
            model_kwargs={"omit_linear": True},
            add_normalizer=True,
        )


class TCN(MultiSessionWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__(config, single_models.TCN, input_size)


class MultiTCN(MultiSessionSharedWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__(config, single_models.TCN, input_size)


class DLinear(MultiSessionWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__(config, single_models.DLinear, input_size)


class MultiDLinear(MultiSessionSharedWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        # Mice multi-session inputs have heterogeneous channel dims.
        # Use per-session in/out projections so shared backbone can batch-concat safely.
        super().__init__(config, single_models.DLinear, input_size, linear_proj=True)


class MultiPaiFilter(MultiSessionSharedWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__(config, single_models.PaiFilter, input_size, linear_proj=False)


class TSMixer(MultiSessionWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__(config, single_models.TSMixer, input_size)


class MultiTSMixer(MultiSessionSharedWrapper):
    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__(config, single_models.TSMixer, input_size)


class PaiFilter(nn.Module):

    def __init__(self, configs: NeuralPredictionConfig, input_size):
        super().__init__()
        input_size = list(itertools.chain(*input_size))
        self.seq_len = configs.seq_length - configs.pred_length
        self.pred_len = configs.pred_length
        self.scale = 0.02
        self.revin_layer = nn.ModuleList(
            [RevIN(size, affine=True, subtract_last=False) for size in input_size]
        )

        self.embed_size = self.seq_len
        self.hidden_size = configs.hidden_size

        self.w = nn.Parameter(self.scale * torch.randn(1, self.embed_size))

        self.fc = nn.Sequential(
            nn.Linear(self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.pred_len),
        )

    def circular_convolution(self, x, w):
        x = torch.fft.rfft(x, dim=2, norm="ortho")
        w = torch.fft.rfft(w, dim=1, norm="ortho")
        y = x * w
        out = torch.fft.irfft(y, n=self.embed_size, dim=2, norm="ortho")
        return out

    def forward(self, x_list):
        pred_list = []

        for revin_layer, x in zip(self.revin_layer, x_list):
            x = x.permute(1, 0, 2)  # L, B, D -> B, L, D

            if x.shape[0] == 0:
                pred_list.append(
                    torch.zeros(0, x.shape[1], self.pred_len, device=x.device)
                )
                continue

            z = x
            z = revin_layer(z, "norm")
            x = z

            x = x.permute(0, 2, 1)
            x = self.circular_convolution(x, self.w.to(x.device))  # B, N, D

            x = self.fc(x)
            x = x.permute(0, 2, 1)

            z = x
            z = revin_layer(z, "denorm")
            x = z

            x = x.permute(1, 0, 2)  # B, L, D -> L, B, D
            pred_list.append(x)

        return pred_list


class TexFilter(nn.Module):

    def __init__(self, configs: NeuralPredictionConfig, input_size):
        super().__init__()
        input_size = list(itertools.chain(*input_size))
        self.seq_len = configs.seq_length - configs.pred_length
        self.pred_len = configs.pred_length
        self.embed_size = configs.filter_embed_size
        self.hidden_size = configs.hidden_size
        self.dropout = configs.dropout
        self.band_width = self.seq_len
        self.scale = 0.02
        self.sparsity_threshold = 0.01

        self.revin_layer = nn.ModuleList(
            [RevIN(size, affine=True, subtract_last=False) for size in input_size]
        )
        self.embedding = nn.Linear(self.seq_len, self.embed_size)
        self.token = nn.Conv1d(
            in_channels=self.seq_len, out_channels=self.embed_size, kernel_size=(1,)
        )

        self.w = nn.Parameter(self.scale * torch.randn(2, self.embed_size))
        self.w1 = nn.Parameter(self.scale * torch.randn(2, self.embed_size))

        self.rb1 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.ib1 = nn.Parameter(self.scale * torch.randn(self.embed_size))

        self.rb2 = nn.Parameter(self.scale * torch.randn(self.embed_size))
        self.ib2 = nn.Parameter(self.scale * torch.randn(self.embed_size))

        self.fc = nn.Sequential(
            nn.Linear(self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.embed_size),
        )

        self.output = nn.Linear(self.embed_size, self.pred_len)
        self.layernorm = nn.LayerNorm(self.embed_size)
        self.layernorm1 = nn.LayerNorm(self.embed_size)
        self.dropout = nn.Dropout(self.dropout)

    def tokenEmbed(self, x):
        x = self.token(x)
        return x

    def texfilter(self, x):
        B, N, _ = x.shape
        o1_real = torch.zeros([B, N // 2 + 1, self.embed_size], device=x.device)
        o1_imag = torch.zeros([B, N // 2 + 1, self.embed_size], device=x.device)

        o2_real = torch.zeros([B, N // 2 + 1, self.embed_size], device=x.device)
        o2_imag = torch.zeros([B, N // 2 + 1, self.embed_size], device=x.device)

        o1_real = F.relu(
            torch.einsum("bid,d->bid", x.real, self.w[0])
            - torch.einsum("bid,d->bid", x.imag, self.w[1])
            + self.rb1
        )

        o1_imag = F.relu(
            torch.einsum("bid,d->bid", x.imag, self.w[0])
            + torch.einsum("bid,d->bid", x.real, self.w[1])
            + self.ib1
        )

        o2_real = (
            torch.einsum("bid,d->bid", o1_real, self.w1[0])
            - torch.einsum("bid,d->bid", o1_imag, self.w1[1])
            + self.rb2
        )

        o2_imag = (
            torch.einsum("bid,d->bid", o1_imag, self.w1[0])
            + torch.einsum("bid,d->bid", o1_real, self.w1[1])
            + self.ib2
        )

        y = torch.stack([o2_real, o2_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        y = torch.view_as_complex(y)
        return y

    def forward(self, x_list):
        pred_list = []
        for revin_layer, x in zip(self.revin_layer, x_list):
            x = x.permute(1, 0, 2)
            # x: [Batch, Input length, Channel]
            if x.shape[0] == 0:
                pred_list.append(
                    torch.zeros(0, x.shape[1], self.pred_len, device=x.device)
                )
                continue

            B, L, N = x.shape
            z = x
            z = revin_layer(z, "norm")
            x = z

            x = x.permute(0, 2, 1)
            x = self.embedding(x)  # B, N, D
            x = self.layernorm(x)
            x = torch.fft.rfft(x, dim=1, norm="ortho")

            weight = self.texfilter(x)
            x = x * weight
            x = torch.fft.irfft(x, n=N, dim=1, norm="ortho")
            x = self.layernorm1(x)
            x = self.dropout(x)
            x = self.fc(x)
            x = self.output(x)
            x = x.permute(0, 2, 1)

            z = x
            z = revin_layer(z, "denorm")
            x = z
            x = x.permute(1, 0, 2)
            pred_list.append(x)

        return pred_list


class Latent_to_Obs(nn.Module):

    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__()
        self.latent_to_ob_mode = config.latent_to_ob
        if config.latent_to_ob == "linear":
            self.projs = nn.ModuleList(
                [nn.Linear(config.hidden_size, size) for size in input_size]
            )
        elif config.latent_to_ob == "identity":
            self.projs = [nn.Identity() for _ in input_size]
        else:
            raise ValueError(f"Unknown latent_to_ob mode {config.latent_to_ob}")
        self.out_sizes = input_size

    def latent_to_obs(self, z):
        """
        :param z: list of tensors, each of shape (L, B, D)
        """
        x = [proj(xx) for proj, xx in zip(self.projs, z)]
        return x

    def forward(self, z):
        return self.latent_to_obs(z)

    def obs_to_latent(self, x):
        """
        Infer latent states from observations via the pseudo-inverse of the projection matrix
        :param x: list of tensors, each of shape (L, B, D)
        """
        z = []
        for proj, xx in zip(self.projs, x):
            if self.latent_to_ob_mode == "linear":
                W = proj.weight
                xx = xx - proj.bias
                W_PI = torch.linalg.pinv(W)
                z.append(F.linear(xx, W_PI))
            elif self.latent_to_ob_mode == "identity":
                z.append(xx)
        return z


class LatentModel(nn.Module):

    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__()

        input_size = list(itertools.chain(*input_size))
        self.proj = Latent_to_Obs(config, input_size)
        assert config.num_layers == 1, "Only support single layer for now"
        self.rnn = get_rnn_from_config(config, rnn_in_size=None)
        self.out_sizes = input_size
        self.teacher_forcing = config.teacher_forcing
        self.train_tf_interval = config.tf_interval
        self.target_mode = config.target_mode
        self.normalizer = MuStdWrapper(config, input_size)
        self.pred_step = config.pred_length

        assert self.teacher_forcing, "Only support teacher forcing for now"

    def forward(self, input):
        """
        :param x: list of tensors, each of shape (L, B, D)
        """
        bsz = [xx.size(1) for xx in input]
        input = self.normalizer.normalize(input)
        z = self.proj.obs_to_latent(input)
        z = torch.cat(z, dim=1)

        # use sparse teacher forcing
        z_list = [z[0]]
        for step in range(z.shape[0] - 1):
            if step % self.train_tf_interval == 0:
                last_z = z[step]
            ret = self.rnn(hidden_in=last_z)
            last_z = ret[0] if isinstance(ret, tuple) else ret
            z_list.append(last_z)

        last_z = z[-1]
        for step in range(self.pred_step):
            ret = self.rnn(hidden_in=last_z)
            last_z = ret[0] if isinstance(ret, tuple) else ret
            z_list.append(last_z)

        z = torch.stack(z_list[1:])
        z = torch.split(z, bsz, dim=1)

        x = self.proj.latent_to_obs(z)
        x = self.normalizer.unnormalize(x)
        return x

    def set_mode(self, mode):
        pass


class Decoder(nn.Module):
    """
    Tokenizer + Decoder
    TODO: delete embed length (multi query mode for POYO), if it doesn't work
          delete TOTEM, if it doesn't make a difference
    """

    def __init__(self, config: NeuralPredictionConfig, input_size, unit_types):
        super().__init__()

        self.Tin = (
            config.decoder_context_length
            if config.decoder_context_length is not None
            else config.seq_length - config.pred_length
        )
        self.dataset_idx = []  # the dataset index for each session
        for i_dataset, size in enumerate(input_size):
            self.dataset_idx += [i_dataset] * len(size)
        self.num_datasets = len(input_size)
        self.num_unit_types = [
            np.concatenate(unit_type).max() + 1 for unit_type in unit_types
        ]
        input_size = list(itertools.chain(*input_size))
        self.unit_types = list(itertools.chain(*unit_types))
        self.unit_types = [
            torch.from_numpy(unit_type).to(DEVICE) for unit_type in self.unit_types
        ]

        self.tokenizer = None
        self.TC = self.Tin // config.compression_factor
        self.tokenizer_type = "none"
        self.token_dim = config.compression_factor
        self.T_step = self.Tin // self.TC

        self.input_size = input_size
        self.embedding_length = 1
        self.pred_step = config.pred_length

        if config.decoder_type == "Linear":
            self.decoder = nn.Flatten(1, 2)
            self.embedding_dim = self.TC * self.token_dim
        elif config.decoder_type == "MLP":
            self.decoder = nn.Sequential(
                nn.Flatten(1, 2),
                nn.Linear(self.TC * self.token_dim, config.decoder_hidden_size),
                nn.ReLU(),
                *[
                    nn.Sequential(
                        nn.Linear(
                            config.decoder_hidden_size, config.decoder_hidden_size
                        ),
                        nn.ReLU(),
                    )
                    for _ in range(config.mlp_hidden_layers - 1)
                ],
            )
            self.embedding_dim = config.decoder_hidden_size
        elif config.decoder_type == "Transformer":
            self.decoder = XcodeYtimeDecoder(
                self.token_dim,
                config.decoder_hidden_size,
                config.decoder_num_heads,
                config.decoder_hidden_size,
                config.decoder_num_layers,
            )
            self.embedding_dim = config.decoder_hidden_size * self.TC
        elif config.decoder_type == "POYO":
            poyo_query_mode = config.poyo_query_mode
            self.embedding_length = (
                1 if poyo_query_mode == "single" else config.pred_length
            )
            self.decoder = POYO(
                input_dim=self.token_dim,
                dim=config.decoder_hidden_size,
                depth=config.decoder_num_layers,
                self_heads=config.decoder_num_heads,
                input_size=input_size,
                num_latents=config.poyo_num_latents,
                query_length=self.embedding_length,
                T_step=self.T_step,
                unit_dropout=config.poyo_unit_dropout,
                output_latent=config.poyo_output_mode == "latent",
                t_max=config.rotary_attention_tmax,
                num_datasets=self.num_datasets,
                unit_embedding_components=config.unit_embedding_components,
                latent_session_embedding=config.latent_session_embedding,
                num_unit_types=self.num_unit_types,
                embedding_only=config.poyo_embedding_only,
            )
            if config.poyo_output_mode == "latent":
                self.embedding_dim = (
                    config.poyo_num_latents * config.decoder_hidden_size
                )
            else:
                self.embedding_dim = config.decoder_hidden_size
        else:
            raise NotImplementedError

        self.separate_projs = config.separate_projs
        self.linear_out_size = config.pred_length
        if config.decoder_type == "POYO" and poyo_query_mode == "multi":
            self.linear_out_size = 1

        (
            self.conditioning,
            self.conditioning_dim,
            self.conditioning_layers,
        ) = _sanitize_decoder_conditioning(config, self.embedding_dim)
        if self.conditioning == "mlp":
            self.in_proj = nn.Sequential(
                nn.Linear(self.Tin, self.conditioning_dim),
                nn.ReLU(),
                *[
                    nn.Sequential(
                        nn.Linear(self.conditioning_dim, self.conditioning_dim),
                        nn.ReLU(),
                    )
                    for _ in range(self.conditioning_layers - 1)
                ],
            )

            self.conditioning_alpha = nn.Linear(
                self.embedding_dim, self.conditioning_dim
            )
            self.conditioning_beta = nn.Linear(
                self.embedding_dim, self.conditioning_dim
            )

            # init as zeros
            self.conditioning_alpha.weight.data.zero_()
            self.conditioning_alpha.bias.data.zero_()
            self.conditioning_beta.weight.data.zero_()
            self.conditioning_beta.bias.data.zero_()

            self.out_proj = nn.Linear(self.conditioning_dim, self.linear_out_size)
            assert (
                not self.separate_projs
            ), "Separate projs not supported for MLP conditioning"
            assert self.linear_out_size == config.pred_length, "Not implemented for now"
            assert self.embedding_length == 1, "Not implemented for now"
        elif self.conditioning == "none":
            if not self.separate_projs:
                self.proj = nn.Linear(self.embedding_dim, self.linear_out_size)
            else:
                self.proj = nn.ModuleList(
                    [
                        BatchedLinear(
                            size,
                            self.embedding_dim,
                            self.linear_out_size,
                            init=config.decoder_proj_init,
                        )
                        for size in input_size
                    ]
                )
        else:
            raise NotImplementedError(
                f"Unknown conditioning model {config.conditioning}"
            )

        self.normalizer = MuStdWrapper(config, input_size)

        # freeze parts of the model for finetuning
        if config.freeze_backbone:
            for param in self.decoder.parameters():
                param.requires_grad = False
            if config.decoder_type == "POYO":
                # allow all embedding layers to be trained
                self.decoder.embedding_requires_grad(True)
            self.normalizer.requires_grad_(False)
            if self.tokenizer_type != "none":
                self.tokenizer.requires_grad_(False)

        if config.freeze_conditioned_net:
            assert (
                self.conditioning == "mlp"
            ), "Only support freezing conditioned net for MLP conditioning"
            self.in_proj.requires_grad_(False)
            self.conditioning_alpha.requires_grad_(False)
            self.conditioning_beta.requires_grad_(False)
            self.out_proj.requires_grad_(False)

    def forward(self, x, unit_indices=None, unit_timestamps=None):
        """
        x: list of tensors, each of shape (L, B, D)
        return: list of tensors, each of shape (pred_length, B, D)
        """

        bsz = [xx.size(1) for xx in x]
        L = x[0].size(0)
        pred_step = self.pred_step
        x_list = self.normalizer.normalize(x, concat_output=False)  # [L, B, D]
        x = self.normalizer.normalize(x, concat_output=True)  # sum(B * D), L

        # only use the last Tin steps
        if L != self.Tin:
            x_list = [xx[-self.Tin :] for xx in x_list]
            x = x[:, -self.Tin :]

        # Tokenize the input sequence
        if self.tokenizer_type == "vqvae":
            with torch.no_grad():
                out = self.tokenizer.encode(x)  # out: sum(B * D), TC, E
        elif self.tokenizer_type == "cnn":
            out = x.unsqueeze(1)
            out = self.tokenizer(out)  # out: sum(B * D), C, TC
            out = out.permute(0, 2, 1)  # out: sum(B * D), TC, C
        elif self.tokenizer_type == "none":
            out = x.reshape(
                x.shape[0], self.TC, self.Tin // self.TC
            )  # out: sum(B * D), TC, E
        else:
            raise ValueError(f"Unknown tokenizer type {self.tokenizer_type}")
        d_list = self.input_size

        if isinstance(self.decoder, POYO):
            if unit_indices is None:
                sum_channels = 0
                unit_indices = []
                for b, d in zip(bsz, self.input_size):
                    indices = (
                        torch.arange(d, device=x.device)
                        .unsqueeze(0)
                        .repeat(b, 1)
                        .reshape(-1)
                    )  # B * D
                    unit_indices.append(indices + sum_channels)
                    sum_channels += d
                unit_indices = torch.cat(unit_indices, dim=0)  # sum(B * D)
            elif unit_indices.device != x.device:
                unit_indices = unit_indices.to(x.device)
            if unit_timestamps is None:
                unit_timestamps = torch.zeros_like(unit_indices).unsqueeze(
                    1
                ) + torch.arange(
                    0, self.Tin, self.T_step, device=x.device
                )  # sum(B * D), TC
            elif unit_timestamps.device != x.device:
                unit_timestamps = unit_timestamps.to(x.device)

            input_seqlen = torch.cat(
                [
                    torch.full((b,), d, device=x.device)
                    for b, d in zip(bsz, self.input_size)
                ],
                dim=0,
            )
            session_index = torch.cat(
                [torch.full((b,), i, device=x.device) for i, b in enumerate(bsz)], dim=0
            )
            dataset_index = torch.cat(
                [
                    torch.full((b,), self.dataset_idx[i], device=x.device)
                    for i, b in enumerate(bsz)
                ],
                dim=0,
            )
            unit_types = torch.cat(
                [
                    unit_type.repeat(b, 1).reshape(-1)
                    for b, unit_type in zip(bsz, self.unit_types)
                ],
                dim=0,
            )  # sum(B * D)

            embed = self.decoder(
                out,
                unit_indices=unit_indices,
                unit_timestamps=unit_timestamps,
                input_seqlen=input_seqlen,
                session_index=session_index,
                dataset_index=dataset_index,
                unit_type=unit_types,
            )  # sum(B * D), embedding_dim; or sum(B * D), pred_length, embedding_dim

            if embed.dim() == 3:
                embed = embed.reshape(embed.shape[0], -1)  # sum(B * D), pred_length
                d_list = [1 for _ in self.input_size]

        else:
            embed = self.decoder(out)  # sum(B * D), embedding_dim

        # partition embed to a list of tensors, each of shape (B, D, 1, embedding_dim)
        split_size = [b * d * self.embedding_length for b, d in zip(bsz, d_list)]
        embed = torch.split(embed, split_size, dim=0)
        embed = [
            xx.reshape(b, d, self.embedding_length, self.embedding_dim)
            for xx, b, d in zip(embed, bsz, d_list)
        ]  # (B, D, 1, E)

        preds = []
        for i, (e, d, input) in enumerate(zip(embed, self.input_size, x_list)):
            if e.shape[1] < d:
                assert e.shape[1] == 1
                e = e.repeat(1, d, 1, 1)

            if self.conditioning == "none":
                if self.separate_projs:
                    proj = self.proj[i]
                else:
                    proj = self.proj

            if e.shape[2] > 1:
                b = e.shape[0]
                e = e.permute(0, 2, 1, 3)
                e = e.reshape(
                    -1, e.shape[2], e.shape[3]
                )  # B * pred_length, D, token_dim

                pred: torch.Tensor = proj(e)  # B * pred_length, D, 1
                pred = pred.reshape(b, pred_step, d).permute(
                    0, 2, 1
                )  # B, D, pred_length
            else:
                if self.conditioning == "mlp":
                    alpha = self.conditioning_alpha(e.squeeze(2))  # B, D, cond_dim
                    beta = self.conditioning_beta(e.squeeze(2))  # B, D, cond_dim
                    input = input.permute(1, 2, 0)  # B, D, L
                    weights = self.in_proj(input) * alpha + beta  # B, D, cond_dim
                    pred = self.out_proj(weights)  # B, D, pred_length
                elif self.conditioning == "none":
                    pred: torch.Tensor = proj(e.squeeze(2))  # B, D, pred_length
                else:
                    raise ValueError(f"Unknown conditioning mode {self.conditioning}")
            assert pred.shape[2] == pred_step

            preds.append(pred.permute(2, 0, 1))

        preds = self.normalizer.unnormalize(preds)
        return preds

    def load_pretrained(self, state_dict):
        own_state = self.state_dict()

        # copy the pretrained weights to the model
        for name, param in state_dict.items():
            if name in own_state and param.shape == own_state[name].shape:
                own_state[name].copy_(param)

        if hasattr(self.decoder, "reset_for_finetuning"):
            self.decoder.reset_for_finetuning()


class NetFormer(nn.Module):
    """
    NetFormer model
    """

    def __init__(self, config: NeuralPredictionConfig, input_size):
        super().__init__()

        input_size = list(itertools.chain(*input_size))
        self.pred_step = config.pred_length
        sum_channels = sum(input_size)

        self.input_size = input_size
        self.netformer = BaseNetFormer(
            sum_channels,
            config.seq_length,
            config.pred_length,
        )

        self.normalizer = MuStdWrapper(config, input_size)

    def forward(self, input):
        """
        :param x: list of tensors, each of shape (L, B, D)
        """
        x_list = self.normalizer.normalize(input, concat_output=False)  # [L, B, D]
        pred_list = []

        for i in range(len(x_list)):
            x = x_list[i].permute(1, 2, 0)  # (B, D, L)
            neuron_ids = torch.arange(
                sum(self.input_size[:i]), sum(self.input_size[: i + 1]), device=x.device
            ).unsqueeze(0)
            pred = self.netformer(x, neuron_ids)
            pred = pred.permute(2, 0, 1)  # (B, D, L) -> (L, B, D)
            if self.pred_step is not None and pred.shape[0] > self.pred_step:
                pred = pred[-self.pred_step :, :, :]
            pred_list.append(pred)

        pred_list = self.normalizer.unnormalize(pred_list)
        return pred_list


# from zapbench_scripts.standalone_poco import POCO

# class POCOtest(POCO):
#     """
#     Use the standalone version of POCO
#     """

#     def __init__(self, config: NeuralPredictionConfig, input_size):
#         super().__init__(config, input_size)


class NLinear(nn.Module):
    """
    Normalization-Linear
    """

    def __init__(self, configs: NeuralPredictionConfig, input_size):
        super().__init__()

        input_size = list(itertools.chain(*input_size))
        self.task_name = "short_term_forecast"
        self.seq_len = configs.seq_length - configs.pred_length
        self.pred_len = configs.pred_length
        self.Linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_list):
        preds = []
        for x in x_list:
            # x: (L, B, D)
            seq_last = x[-1:, :, :].detach()
            x = x - seq_last
            x = self.Linear(x.permute(1, 2, 0)).permute(2, 0, 1)
            x = x + seq_last
            preds.append(x)
        return preds


class MultiNLinear(NLinear):
    """Multi-session NLinear baseline."""

    pass

# === END POCO MULTI-SESSION MODELS (inlined) ===

_prism_core = "scryer"
logging.info("PRISM core selected: %s", _prism_core)
from src.arch.scryer import ScryerCore as PrismCore

# class PRISMPOCO(nn.Module):

#     def __init__(self, config: PRISMFMConfig, input_size):
#         super().__init__()

#         input_size = list(itertools.chain(*input_size))
#         self.seq_len = config.seq_length - config.pred_length
#         self.pred_len = config.pred_length
#         self.input_sizes = input_size

#         hidden_dim = config.hidden_dim

#         use_film_conditioning = getattr(config, "use_film_conditioning", True)
#         film_cond_dim = getattr(config, "film_cond_dim", 128)
#         use_tokenization = getattr(config, "use_tokenization", True)
#         compression_factor = getattr(config, "compression_factor", None)
#         d_channel_model = getattr(config, "d_channel_model", 256)
#         use_identity = getattr(config, "use_identity", True)

#         self.models = nn.ModuleList(
#             [
#                 PrismCore(
#                     input_dim=size,
#                     hidden_dim=hidden_dim,
#                     num_components=config.num_components,
#                     dropout=config.prism_fm_dropout,
#                     seq_len=self.seq_len,
#                     pred_len=self.pred_len,
#                     save_dir=config.save_path,
#                     overlap=config.prism_overlap,
#                     decomp_kind=config.decomp_kind,
#                     tree_depth=config.prism_tree_depth,
#                     use_last_layer_only=False,
#                     selector_hidden=config.selector_hidden,
#                     use_identity=use_identity,
#                     use_film_conditioning=use_film_conditioning,
#                     film_cond_dim=film_cond_dim,
#                     use_tokenization=use_tokenization,
#                     compression_factor=compression_factor,
#                     d_channel_model=d_channel_model,
#                 )
#                 for size in input_size
#             ]
#         )

#         self.num_sessions = len(input_size)
#         print(
#             f"[PRISMPOCO] Initialized {self.num_sessions} independent PRISM models (Forest method, no identity)"
#         )

#     def forward(self, input):
#         self._last_input = input

#         preds = []
#         for session_idx, (x, model) in enumerate(zip(input, self.models)):
#             x = x.permute(1, 0, 2)
#             if os.getenv("PRISM_DEBUG") == "1":
#                 print(
#                     f"[PRISMPOCO] session={session_idx} x(L,B,C)={tuple(x.shape)} "
#                     f"seq_len={self.seq_len} pred_len={self.pred_len}"
#                 )
#             B = x.shape[0]

#             if B == 0:
#                 preds.append(
#                     torch.zeros(
#                         0, self.pred_len, self.input_sizes[session_idx], device=x.device
#                     )
#                 )
#                 continue

#             # PrismCore expects (B, L, C). x is already (B, L, C) here.
#             x_for_prism = x
#             if os.getenv("PRISM_DEBUG") == "1":
#                 print(
#                     f"[PRISMPOCO] session={session_idx} x_for_prism(B,L,C)={tuple(x_for_prism.shape)}"
#                 )

#             y = model.forecast(x_for_prism)

#             if len(y.shape) == 3:
#                 if y.shape[1] == self.pred_len:
#                     y_session = y
#                 elif y.shape[2] == self.pred_len:
#                     y_session = y.permute(0, 2, 1)
#                 else:
#                     if y.shape[1] == self.input_sizes[session_idx]:
#                         y_session = y.permute(0, 2, 1)
#                     else:
#                         y_session = y
#             else:
#                 raise RuntimeError(f"Unexpected output shape: {y.shape}")

#             B_out, pred_len_out, C_out = y_session.shape
#             D_i = self.input_sizes[session_idx]
#             if C_out != D_i:
#                 if C_out < D_i:
#                     pad_size = D_i - C_out
#                     padding = torch.zeros(
#                         B_out,
#                         pred_len_out,
#                         pad_size,
#                         device=y_session.device,
#                         dtype=y_session.dtype,
#                     )
#                     y_session = torch.cat([y_session, padding], dim=2)
#                 else:
#                     y_session = y_session[:, :, :D_i]

#             preds.append(y_session.permute(1, 0, 2))

#         return preds

#     def set_target_and_plot(self, target):
#         if target is not None and len(target) > 0:
#             for i, (x, t, model) in enumerate(
#                 zip(self._last_input, target, self.models)
#             ):
#                 if x.numel() > 0 and t.numel() > 0:
#                     x = x.permute(1, 0, 2)
#                     t = t.permute(1, 0, 2)

#                     if t.shape[1] > self.pred_len:
#                         t = t[:, -self.pred_len :, :]

#                     x_for_prism = x.permute(0, 2, 1)
#                     t_for_prism = t.permute(0, 2, 1)

#                     if hasattr(model.backbone, "tree"):
#                         model.backbone.tree.test_mode = True
#                     model.forecast(x_for_prism, y=t_for_prism)
#                     break

#     def set_current_epoch(self, epoch):
#         for model in self.models:
#             if hasattr(model, "set_current_epoch"):
#                 model.set_current_epoch(epoch)


class PRISMFM(nn.Module):

    def __init__(self, config: PRISMFMConfig, input_size):
        super().__init__()
        prism_core_cls = PrismCore
        prism_core_label = _prism_core

        # Flatten input_size while keeping session->dataset mapping.
        session_dataset_idx = []
        if (
            isinstance(input_size, list)
            and len(input_size) > 0
            and isinstance(input_size[0], list)
        ):
            input_size_flat = []
            for ds_idx, ds_sizes in enumerate(input_size):
                input_size_flat.extend(ds_sizes)
                session_dataset_idx.extend([ds_idx] * len(ds_sizes))
        else:
            input_size_flat = (
                input_size if isinstance(input_size, list) else [input_size]
            )
            session_dataset_idx = [0] * len(input_size_flat)

        self.seq_len = config.seq_length - config.pred_length
        self.pred_len = config.pred_length
        self.input_sizes = input_size_flat
        self.return_extra = bool(getattr(config, "return_extra", True))

        self.num_sessions = len(input_size_flat)
        self.total_units = sum(input_size_flat)
        self.max_dim = max(input_size_flat) if input_size_flat else 1
        self.num_datasets = getattr(config, "num_datasets", 1)
        self.session_dataset_idx = session_dataset_idx

        # Batched forward pads channels to max_dim; reserve one unit id for padding.
        self.pad_unit_id = self.total_units
        self.num_units_vocab = max(self.total_units + 1, 1)

        hidden_dim = config.hidden_dim
        max_input_dim = self.max_dim

        id_dim = getattr(
            config, "id_dim", getattr(config, "d_channel_model", config.hidden_dim)
        )
        use_identity = getattr(config, "use_identity", True)

        use_film_conditioning = getattr(config, "use_film_conditioning", True)
        film_cond_dim = getattr(config, "film_cond_dim", 128)
        use_tokenization = getattr(config, "use_tokenization", True)
        compression_factor = getattr(config, "compression_factor", None)
        d_channel_model = getattr(config, "d_channel_model", 256)
        channel_emb_dim = getattr(config, "channel_emb_dim", 16)
        rotary_nhead = getattr(config, "rotary_nhead", 8)
        enable_channel_cross_attn = getattr(config, "enable_channel_cross_attn", True)
        use_multi_scale_tokens = getattr(config, "use_multi_scale_tokens", True)
        multi_scale_candidate_factors = getattr(
            config, "multi_scale_candidate_factors", None
        )
        use_horizon_decoder = getattr(config, "use_horizon_decoder", True)
        horizon_decoder_tokenize = getattr(config, "horizon_decoder_tokenize", False)
        horizon_token_size = getattr(config, "horizon_token_size", 4)
        prism_norm_mode = getattr(config, "prism_norm_mode", "none")
        use_band_pos = getattr(config, "use_band_pos", False)
        retr_query_from_weighted_bands = getattr(
            config, "retr_query_from_weighted_bands", False
        )
        hdec_out = getattr(config, "hdec_out", 2)
        prism_core_kwargs = dict(
            input_dim=max_input_dim,
            hidden_dim=hidden_dim,
            num_components=config.num_components,
            dropout=config.prism_fm_dropout,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            save_dir=config.save_path,
            overlap=config.prism_overlap,
            decomp_kind=config.decomp_kind,
            tree_depth=config.prism_tree_depth,
            use_last_layer_only=False,
            selector_hidden=config.selector_hidden,
            num_sessions=self.num_sessions,
            num_units_vocab=self.num_units_vocab,
            num_datasets=self.num_datasets,
            id_dim=id_dim,
            use_film_conditioning=use_film_conditioning,
            film_cond_dim=film_cond_dim,
            use_tokenization=use_tokenization,
            compression_factor=compression_factor,
            d_channel_model=d_channel_model,
            rotary_nhead=rotary_nhead,
            enable_channel_cross_attn=enable_channel_cross_attn,
            use_multi_scale_tokens=use_multi_scale_tokens,
            multi_scale_candidate_factors=multi_scale_candidate_factors,
            use_horizon_decoder=use_horizon_decoder,
            use_identity=use_identity,
            channel_emb_dim=channel_emb_dim,
            use_band_pos=use_band_pos,
            retr_query_from_weighted_bands=retr_query_from_weighted_bands,
            hdec_out=hdec_out,
            norm_mode=prism_norm_mode,
        )
        try:
            prism_core_ctor_params = set(
                inspect.signature(prism_core_cls.__init__).parameters.keys()
            )
            prism_core_kwargs = {
                k: v for k, v in prism_core_kwargs.items() if k in prism_core_ctor_params
            }
        except Exception:
            pass

        # Scryer/new and old cores accept different constructor kwargs.
        self.shared_model = prism_core_cls(**prism_core_kwargs)

        # cache supported kwargs of forecast() so forward doesn't re-inspect every time
        try:
            self._forecast_param_names = set(
                inspect.signature(self.shared_model.forecast).parameters.keys()
            )
        except Exception:
            self._forecast_param_names = None

        print(f"[PRISMFM] Pure PRISM Foundation Model:")
        print(f"  - Core: {prism_core_label}")
        print(f"  - Input: batched with channel pad to max_dim={max_input_dim}")
        print(f"  - Shared PRISM: input_dim={max_input_dim}, hidden_dim={hidden_dim}")
        print(f"  - Output: direct PRISM output, no projection")
        print(f"  - Sessions: {self.num_sessions} sessions share one PRISM model")
        print(f"  - Identity: use_identity={use_identity}, id_dim={id_dim}")
        print(
            f"  - Identity vocab: sessions={self.num_sessions}, units_vocab={self.num_units_vocab}, datasets={self.num_datasets}"
        )
        print(f"  - Hdec out: {hdec_out}")
        print(f"  - Prism norm mode: {prism_norm_mode}")
        try:
            tree = getattr(getattr(self.shared_model, "backbone", None), "tree", None)
            if tree is not None and getattr(tree, "use_horizon_decoder", False):
                print(
                    f"  - Horizon vocab: {int(tree.horizon_pos_emb.num_embeddings)}"
                )
            print(
                f"  - Hdec1 legacy token path: {hasattr(tree, 'legacy_forecast_channel_embedder')}"
            )
        except Exception:
            pass
        if use_multi_scale_tokens:
            print(f"  - Multi-scale candidate factors: {multi_scale_candidate_factors}")

    def forward(self, input):
        self._last_input = input

        # DataParallel replicas can occasionally hit an empty parameter iterator
        # in this wrapper module. Prefer inferring device from runtime inputs.
        device = None
        if isinstance(input, (list, tuple)):
            for x in input:
                if torch.is_tensor(x):
                    device = x.device
                    break
        elif torch.is_tensor(input):
            device = input.device
        if device is None:
            try:
                device = next(self.shared_model.parameters()).device
            except StopIteration:
                try:
                    device = next(self.parameters()).device
                except StopIteration:
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        preds = [None] * len(input)
        extra_infos = [None] * len(input)
        unit_offset = 0
        packed_x = []
        packed_session_idx = []
        packed_dataset_idx = []
        packed_unit_idx = []
        packed_meta = []  # (session_idx, B, D_i)

        for session_idx, x in enumerate(input):
            x = x.permute(1, 0, 2).to(device)  # (B, L, D_i)
            B, _, D_i = x.shape
            if B == 0:
                preds[session_idx] = (
                    torch.zeros(
                        self.pred_len, 0, self.input_sizes[session_idx], device=device
                    )
                )
                unit_offset += self.input_sizes[session_idx]
                continue

            if D_i < self.max_dim:
                x_pad = torch.zeros(
                    B, x.shape[1], self.max_dim - D_i, device=device, dtype=x.dtype
                )
                x = torch.cat([x, x_pad], dim=2)
            elif D_i > self.max_dim:
                x = x[:, :, : self.max_dim]
                D_i = self.max_dim

            unit_real = (
                torch.arange(D_i, device=device, dtype=torch.long) + unit_offset
            ).unsqueeze(0).expand(B, -1)
            if D_i < self.max_dim:
                unit_pad = torch.full(
                    (B, self.max_dim - D_i),
                    int(self.pad_unit_id),
                    device=device,
                    dtype=torch.long,
                )
                unit_idx_all = torch.cat([unit_real, unit_pad], dim=1)
            else:
                unit_idx_all = unit_real

            packed_x.append(x)
            packed_session_idx.append(
                torch.full((B,), session_idx, dtype=torch.long, device=device)
            )
            packed_dataset_idx.append(
                torch.full(
                    (B,),
                    int(self.session_dataset_idx[session_idx]),
                    dtype=torch.long,
                    device=device,
                )
            )
            packed_unit_idx.append(unit_idx_all)
            packed_meta.append((session_idx, B, D_i))

            unit_offset += self.input_sizes[session_idx]

        y_all = None
        extra_all = None
        if len(packed_x) > 0:
            x_all = torch.cat(packed_x, dim=0)  # [B_total, L, max_dim]
            session_idx_all = torch.cat(packed_session_idx, dim=0)  # [B_total]
            dataset_idx_all = torch.cat(packed_dataset_idx, dim=0)  # [B_total]
            unit_idx_all = torch.cat(packed_unit_idx, dim=0)  # [B_total, max_dim]

            kwargs = dict(
                session_idx=session_idx_all,
                unit_idx=unit_idx_all,
                dataset_idx=dataset_idx_all,
            )
            if self._forecast_param_names is None:
                res = self.shared_model.forecast(x_all, **kwargs)
            else:
                filtered_kwargs = {
                    k: v for k, v in kwargs.items() if k in self._forecast_param_names
                }
                res = self.shared_model.forecast(x_all, **filtered_kwargs)
            if isinstance(res, tuple):
                y_all, extra_all = res
            else:
                y_all, extra_all = res, None

            if y_all.ndim != 3:
                raise RuntimeError(f"PRISM output must be 3D, got shape: {y_all.shape}")
            if y_all.shape[1] != self.pred_len:
                raise RuntimeError(
                    f"PRISM output pred_len mismatch: got {y_all.shape[1]}, expected {self.pred_len}."
                )
            if y_all.shape[2] != self.max_dim:
                raise RuntimeError(
                    f"PRISM output dim mismatch: got {y_all.shape[2]}, expected {self.max_dim}."
                )

        def _slice_extra(extra_obj, b0, b1, d_keep):
            if extra_obj is None:
                return None
            if torch.is_tensor(extra_obj):
                if extra_obj.ndim >= 1 and extra_obj.shape[0] == (y_all.shape[0] if y_all is not None else 0):
                    t = extra_obj[b0:b1]
                    if t.ndim >= 2 and t.shape[1] == self.max_dim:
                        t = t[:, :d_keep, ...]
                    return t
                return extra_obj
            if isinstance(extra_obj, dict):
                out = {}
                for k, v in extra_obj.items():
                    out[k] = _slice_extra(v, b0, b1, d_keep)
                return out
            if isinstance(extra_obj, (list, tuple)):
                seq = [_slice_extra(v, b0, b1, d_keep) for v in extra_obj]
                return type(extra_obj)(seq)
            return extra_obj

        cursor = 0
        for session_idx, B, D_i in packed_meta:
            ys = y_all[cursor : cursor + B, :, :D_i]  # [B, pred_len, D_i]
            preds[session_idx] = ys.permute(1, 0, 2)  # [pred_len, B, D_i]
            if self.return_extra:
                extra_infos[session_idx] = _slice_extra(
                    extra_all, cursor, cursor + B, D_i
                )
            cursor += B

        for i in range(len(preds)):
            if preds[i] is None:
                preds[i] = torch.zeros(
                    self.pred_len, 0, self.input_sizes[i], device=device
                )

        if self.return_extra:
            return [(p, e) for p, e in zip(preds, extra_infos)]
        return [(p, None) for p in preds]

    def set_target_and_plot(self, target):
        pass

    def set_current_epoch(self, epoch):
        if hasattr(self.shared_model, "set_current_epoch"):
            self.shared_model.set_current_epoch(epoch)

    def set_return_extra(self, enabled: bool):
        self.return_extra = bool(enabled)

    def load_pretrained(self, state_dict):
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state and param.shape == own_state[name].shape:
                own_state[name].copy_(param)
            else:
                print(f"Skipping parameter {name} due to shape mismatch or missing in model")


class POCO(nn.Module):
    """
    Wrapper for POCO model (POYO-based foundation model)
    Uses the Decoder class from POCO's multi_session_models with decoder_type="POYO"
    """

    def __init__(self, config: PRISMFMConfig, input_size, unit_types):
        super().__init__()
        # Match old POCO defaults before entering Decoder.
        config.decoder_type = "POYO"
        if getattr(config, "conditioning", None) in (None, "none"):
            config.conditioning = "mlp"
        if not hasattr(config, "poyo_query_mode"):
            config.poyo_query_mode = "single"
        if not hasattr(config, "poyo_num_latents"):
            config.poyo_num_latents = 8
        if not hasattr(config, "poyo_unit_dropout"):
            config.poyo_unit_dropout = 0
        if not hasattr(config, "poyo_output_mode"):
            config.poyo_output_mode = "query"

        logging.info("  [POCO Wrapper] Building POYO-based backbone (Actual POCO)")
        self.model = Decoder(config, input_size, unit_types)
        self.pred_len = config.pred_length

    def forward(self, input):
        # input: list of tensors (L, B, D)
        # Decoder.forward expects list of tensors (L, B, D)
        preds = self.model(input)
        # TaskFunction expects list of (output, extra_info)
        return [(p, None) for p in preds]

    def load_pretrained(self, state_dict):
        if hasattr(self.model, "load_pretrained"):
            self.model.load_pretrained(state_dict)
        else:
            self.load_state_dict(state_dict)


class MLP(nn.Module):
    """
    Wrapper for MLP foundation model
    Uses the Decoder class from POCO's multi_session_models
    """

    def __init__(self, config: PRISMFMConfig, input_size, unit_types):
        super().__init__()
        # Ensure decoder_type is set to MLP
        config.decoder_type = "MLP"
        logging.info("  [MLP Wrapper] Building standard MLP backbone (NO PRISM bands)")
        self.model = Decoder(config, input_size, unit_types)
        self.pred_len = config.pred_length

    def forward(self, input):
        # input: list of tensors (L, B, D)
        preds = self.model(input)
        return [(p, None) for p in preds]

    def load_pretrained(self, state_dict):
        if hasattr(self.model, "load_pretrained"):
            self.model.load_pretrained(state_dict)
        else:
            self.load_state_dict(state_dict)
