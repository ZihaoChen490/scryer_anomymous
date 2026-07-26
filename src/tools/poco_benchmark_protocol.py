"""Protocol defaults for POCO-native benchmarks."""

from __future__ import annotations

CONTEXT = 48
SEEDS = [0, 1, 2, 3]

DATASETS = {
    # Canonical 48->16 setting from experiments_poco_legacy.poco_single()
    # and the historical 64/16 benchmark scripts.
    "celegans": {"dataset_label": "celegans", "pred_len": 16, "seq_len": 64},
    "celegansflavell": {"dataset_label": "celegansflavell", "pred_len": 16, "seq_len": 64},
    "zebrafishahrens_pc": {"dataset_label": "zebrafishahrens_pc", "pred_len": 16, "seq_len": 64},
}

MODEL_ALIASES = {
    "poco": "POCO",
    "mlp": "MLP",
    "netformer": "NetFormer",
    "nlinear": "NLinear",
    "l-plrnn": "Latent_PLRNN",
    "latent_plrnn": "Latent_PLRNN",
    "latent-plrnn": "Latent_PLRNN",
    "texfilter": "TexFilter",
}

UNSUPPORTED = {
    "ours": "PRISM/Scryer is not implemented in src.poco.models.model_utils/model_init.",
    "ours-ft": "PRISM/Scryer finetuning is not implemented in src.poco.models.model_utils/model_init.",
}

TRAINING_DEFAULTS = {
    # These match NeuralPredictionConfig defaults plus poco_single max_batch.
    "batch_size": 64,
    "lr": 3e-4,
    "max_batch": 10000,
    "num_ep": 100000,
    "loss_fn": "L1Loss",
}


def canonical_dataset(name: str) -> str:
    key = str(name).strip().lower()
    if key not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Supported: {', '.join(sorted(DATASETS))}")
    return key


def canonical_model(name: str) -> str:
    key = str(name).strip().lower()
    if key in UNSUPPORTED:
        raise ValueError(
            f"Model '{name}' is not supported by the POCO-native runner. {UNSUPPORTED[key]}"
        )
    if key not in MODEL_ALIASES:
        raise KeyError(
            f"Unknown model '{name}'. Supported: {', '.join(sorted(MODEL_ALIASES))}"
        )
    return MODEL_ALIASES[key]


def dataset_protocol(name: str) -> dict:
    return dict(DATASETS[canonical_dataset(name)])
