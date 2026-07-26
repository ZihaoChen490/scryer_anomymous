"""Experiments and corresponding analysis.
format adapted from https://github.com/gyyang/olfaction_evolution

Each experiment is described by a function that returns a list of configurations
function name is the experiment name
"""

import os
from pathlib import Path
import yaml
from collections import OrderedDict
from src.configs.configs import BaseConfig, NeuralPredictionConfig
from src.configs.configs import EXPERIMENTS_DIR
from src.configs.configs import EXP_TYPES
from src.utils.config_utils import vary_config
from src.configs.configs import configure_models, configure_dataset


def _load_mice_split_ids(split_name: str):
    split_path = Path(__file__).resolve().parent / "mice_splits.yaml"
    data = yaml.safe_load(split_path.read_text())
    exp = data.get("experiments", {}).get(split_name, {})
    train_ids = exp.get("train", [])
    if not isinstance(train_ids, list):
        raise ValueError(f"Split {split_name} has no train list in {split_path}")
    return train_ids


def _apply_mice_split_ids(configs_dict, split_name: str):
    split_ids = _load_mice_split_ids(split_name)
    for config_list in configs_dict.values():
        for config in config_list:
            for label, ds_cfg in config.dataset_config.items():
                if label.split("_")[0] == "mice":
                    ds_cfg.session_ids = list(split_ids)
    return configs_dict


def all_experiments():
    # only a sanity check that all functions return configs correctly
    # single session models
    compare_models_zebrafish_pc_single_session()
    compare_models_celegans_single_session()
    compare_models_mice_single_session()
    compare_models_celegans_flavell_single_session()
    compare_models_zebrafish_ahrens_single_session()

    # multi session models
    compare_models_zebrafish_single_neuron()
    compare_models_multi_session()
    compare_dataset_filter()
    compare_models_multi_species()
    compare_models_controlled_time_scale()
    zebrafish_multi_datasets()

    # simulations
    compare_models_sim_multi_session()
    compare_models_sim()
    compare_models_sim_all()

    # compare number of sessions / training length
    compare_models_multiple_splits_celegans_flavell()
    compare_models_multiple_splits_mice()
    compare_models_multiple_splits_zebrafish()
    compare_models_multiple_splits_zebrafish_ahrens()
    compare_train_length_celegans_flavell()
    compare_train_length_mice()
    compare_train_length_zebrafish()
    compare_train_length_zebrafish_ahrens()

    # compare context window / dataset filter
    compare_context_window_length()
    compare_dataset_filter()
    compare_large_dataset_filter()

    # finetuning
    basemodels()
    finetuning()
    compare_pretraining_dataset()

    # try different model params
    poyo_compare_compression_factor()
    poyo_compare_num_latents()
    compare_hidden_size()
    poyo_compare_num_layers()
    poyo_compare_conditioning()
    compare_wd()
    compare_lr()
    ablations()

    exit(0)


def poco_test():  # sanity check: different versions of poco should give the same result
    config = NeuralPredictionConfig()
    config.experiment_name = "Mice_multisessions"
    config.max_batch = 1500
    # Reduce batch size to avoid CUDA launch failures on larger models.
    config.batch_size = 64

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = multi_session_model_list
    config_ranges["seq_length"] = [96]  # ensure same seq_length
    config_ranges["pred_length"] = [48]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)

    return configs


def poco_single():
    config = NeuralPredictionConfig()
    dataset_label = os.environ.get("DATASET", "celegans")
    config.experiment_name = f"poco_ctx48_pred16_48_{dataset_label}"
    config.max_batch = 10000

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [dataset_label]
    config_ranges["model_label"] = ["POCO"]
    config_ranges["seq_length"] = [64]  # 48->16 and 48->48
    config_ranges["pred_length"] = [16]

    configs = vary_config(config, config_ranges, mode="sequential", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)

    return configs


def dataset_test():  # just test that dataset loads ...
    config = NeuralPredictionConfig()
    config.experiment_name = "dataset_test"
    config.max_batch = 0

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        [
            "zebrafish",
            "zebrafishahrens",
            "celegans",
            "celegansflavell",
            "mice",
        ]
    ]
    config_ranges["model_label"] = ["NLinear"]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poyo_compare_conditioning():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_conditioning"
    config.model_label = "POCO"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = dataset_list + large_dataset_list
    config_ranges["conditioning_dim"] = [0, 4, 16, 128, 1024]

    configs = vary_config(
        config,
        config_ranges,
        mode="combinatorial",
        num_seed=2,
    )

    for seed in configs.keys():
        for config in configs[seed]:
            config: NeuralPredictionConfig
            if config.conditioning_dim == 0:
                config.model_label = "POYO"

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


single_session_model_list = [
    "POCO",
    "MLP",
    "NLinear",
    "Latent_PLRNN",
    "TexFilter",
    "NetFormer",
    # "AR_Transformer",
    # "DLinear",
    # "TCN",
    # "TSMixer",
]
multi_session_model_list = [
    # "POCO",
    "MLP_L",
    # "NLinear",
    # "Latent_PLRNN",
    # "TexFilter",
    # "NetFormer",
    # "MultiAR_Transformer",
]
single_neuron_model_list = [
    "POCO",
    "MLP_L",
    "NLinear",
    "TexFilter",
]

dataset_list = [
    # "zebrafish_pc",
    # "zebrafishahrens_pc",
    # "celegansflavell",
    # "celegans",
    "mice",
    # "mice_pc",
]
large_dataset_list = [
    "zebrafishahrens",
    "zebrafish",
]

# POYO experiments: poyo_compare_compression_factor poyo_compare_num_latents compare_hidden_size poyo_compare_num_layers
# core experiments (single session): compare_models_zebrafish_pc_single_session compare_models_celegans_single_session compare_models_mice_single_session compare_models_zebrafish_ahrens_single_session compare_models_celegans_flavell_single_session
# core experiments (others): compare_models_multi_session compare_models_multi_species zebrafish_multi_datasets compare_models_zebrafish_single_neuron compare_models_sim_multi_session compare_models_sim
# compare dataset size: compare_models_multiple_splits_celegans_flavell compare_models_multiple_splits_mice compare_models_multiple_splits_zebrafish compare_train_length_celegans_flavell compare_train_length_mice compare_train_length_zebrafish


def compare_dataset_filter():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_dataset_filter"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = ["lowpass", "bandpass", "none"]
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = multi_session_model_list

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_large_dataset_filter():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_dataset_filter"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = ["lowpass", "bandpass", "none"]
    config_ranges["dataset_label"] = ["zebrafishahrens"]
    config_ranges["model_label"] = single_neuron_model_list

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_multi_session():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_dataset_filter"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = multi_session_model_list
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_controlled_time_scale():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_controlled_time_scale"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = dataset_list[1:]
    config_ranges["model_label"] = multi_session_model_list
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)

    configs = configure_models(configs)
    configs = configure_dataset(configs, control_time_scale=True)
    return configs


def compare_model_size_celegans_lowpass():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_model_size_celegans_lowpass"
    config.model_label = "POCO"
    config.dataset_filter = "lowpass"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = ["celegansflavell", "celegans"]
    config_ranges["lr"] = [3e-5, 1e-4, 1e-3]
    config_ranges["conditioning_layers"] = [2, 3]
    config_ranges["decoder_hidden_size"] = [
        16,
        32,
        128,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def ablations():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_dataset_filter"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = [
        "POCO",
        "POYO",
        "MLP",
        "TACO",
        "UICO",
        "MLP_L",
        "UICO_L",
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)

    for seed in configs.keys():
        for config in configs[seed]:
            config: NeuralPredictionConfig
            if config.model_label == "TACO" and config.dataset_label == "mice":
                config.batch_size = 16
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poyo_compare_embedding_mode():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_embedding_mode"
    config.model_label = "POCO"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = ["zebrafish_pc", "mice"]
    config_ranges["unit_embedding_components"] = [
        [],
        ["session"],
        ["session", "unit_type"],
    ]
    config_ranges["latent_session_embedding"] = [
        False,
        True,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poyo_compare_compression_factor():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_compression_factor"
    config.model_label = "POCO"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["compression_factor"] = [
        1,
        4,
        16,
        48,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poyo_compare_num_latents():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_num_latents"
    config.model_label = "POCO"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["poyo_num_latents"] = [
        1,
        2,
        4,
        8,
        16,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_wd():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_wd"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = ["POCO", "NLinear", "TexFilter"]
    config_ranges["wdecay"] = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 10]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_lr():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_lr"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = ["POCO", "NLinear", "TexFilter"]
    config_ranges["lr"] = [
        1e-4,
        3e-4,
        1e-3,
        5e-3,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_hidden_size():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_hidden_size"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = [
        "POCO",
    ]
    config_ranges["decoder_hidden_size"] = [
        8,
        32,
        128,
        512,
        1024,
        1536,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_mlp_hidden_size():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_mlp_hidden_size"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = [
        "MLP",
    ]
    config_ranges["mlp_hidden_layers"] = [1, 2, 3]
    config_ranges["mlp_hidden_size"] = [
        256,
        1024,
        2048,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poco_compare_conditioning_layers():
    config = NeuralPredictionConfig()
    config.experiment_name = "poco_compare_conditioning_layers"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = large_dataset_list
    config_ranges["model_label"] = [
        "POCO",
    ]
    config_ranges["conditioning_layers"] = [2, 3]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def tsmixer_compare_ffdim():
    config = NeuralPredictionConfig()
    config.experiment_name = "tsmixer_compare_fdim"
    config.max_batch = 5000

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = (
        [f"zebrafish_pc-{session}" for session in range(19)]
        + [f"zebrafishahrens_pc-{session}" for session in range(15)]
        + [f"mice-{session}" for session in range(12)]
    )
    config_ranges["model_label"] = [
        "TSMixer",
    ]
    config_ranges["tsmixer_ff_dim"] = [64, 128, 256, 512]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_baseline_size():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_baseline_size"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list[:3]
    config_ranges["model_label"] = [
        "TexFilter",
        "AR_Transformer",
        "Latent_PLRNN",
        "NetFormer",
    ]
    config_ranges["baseline_size"] = [
        64,
        128,
        256,
        512,
        1024,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    for seed in configs.keys():
        for config in configs[seed]:
            config: NeuralPredictionConfig
            size: int = config.baseline_size
            if config.model_label == "TexFilter":
                config.hidden_size = size
                config.filter_embed_size = size // 4
            elif config.model_label == "AR_Transformer":
                config.hidden_size = size
            elif config.model_label == "Latent_PLRNN":
                config.hidden_size = size
            elif config.model_label == "NetFormer":
                config.netformer_embed_size = size // 4

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_context_window_length():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_context_window_length"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        "zebrafish_pc",
        "mice",
    ]
    config_ranges["model_label"] = ["POCO", "NLinear", "TexFilter"]
    config_ranges["seq_length"] = [config.pred_length + x for x in [1, 3, 12, 24, 48]]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)

    for seed in configs.keys():
        for config in configs[seed]:
            config: NeuralPredictionConfig
            config.compression_factor = max(
                1, (config.seq_length - config.pred_length) // 3
            )
    return configs


def poyo_compare_num_layers():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_num_layers"
    config.model_label = "POCO"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["decoder_num_layers"] = [
        1,
        4,
        8,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_multi_species():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_multi_species"
    config.dataset_label = [
        "zebrafish_pc",
        "zebrafishahrens_pc",
        "mice_pc",
        "mice",
        "celegans",
        "celegansflavell",
    ]
    config.max_batch = 20000
    config_ranges = OrderedDict()
    config_ranges["model_label"] = [
        "POCO",
    ]
    config_ranges["log_loss"] = [
        False,
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_multi_species_model_size():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_multi_species"
    config.dataset_label = [
        "zebrafish_pc",
        "zebrafishahrens_pc",
        "mice_pc",
        "mice",
        "celegans",
        "celegansflavell",
    ]
    config.max_batch = 20000
    config_ranges = OrderedDict()
    config_ranges["model_label"] = [
        "POCO",
    ]
    config_ranges["decoder_hidden_size"] = [
        128,
        256,
        512,
    ]
    config_ranges["decoder_num_layers"] = [
        1,
        2,
        4,
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poco_test_prismfm_celegans():  # PRISM Foundation Model test - Celegans only
    """
    PRISM Foundation Model experiment for celegans dataset only.
    Uses PRISMFM model which integrates PrismFMModel with POCO's framework.
    """
    config = NeuralPredictionConfig()
    config.experiment_name = "poco_test_prismfm_celegans"
    config.max_batch = 5000
    config.seq_length = 48
    config.pred_length = 16
    config.num_ep = 50  # Set max epochs to 50

    # PRISM-FM specific hyperparameters
    config.num_components = 6  # Number of frequency bands (K)
    config.decomp_kind = "haar"  # Decomposition method
    config.prism_tree_depth = 2  # Tree depth for shared canonical tree
    config.prism_overlap = 8  # Overlap for tree splits (fixed: match original PRISM)
    config.prism_fm_d_model = 256  # Foundation model dimension (increased from 128)
    config.prism_fm_num_heads = 4  # Number of attention heads
    config.prism_fm_dropout = 0.1  # Dropout rate

    # MLP Conditioning (similar to POCO, but FIXED to use PRISM output)
    config.conditioning = "mlp"  # Use MLP conditioning
    config.conditioning_dim = (
        256  # Conditioning dimension (reduced from 1024 to avoid over-parameterization)
    )

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = ["celegans"]  # Only celegans dataset
    config_ranges["model_label"] = ["PRISMFM"]

    # Generate configs: 1 dataset × 1 seed = 1 job
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poco_test_prismpoco_celegans():  # PRISM POCO (Forest method) test - Celegans only
    """
    PRISM POCO experiment for celegans dataset only.
    Uses PRISMPOCO model (Forest method: each session has independent PRISM model).
    """
    config = NeuralPredictionConfig()
    config.experiment_name = "poco_test_prismpoco_celegans"
    config.max_batch = 5000
    config.seq_length = 48
    config.pred_length = 16
    config.num_ep = 50  # Set max epochs to 50

    # PRISM hyperparameters (for prism_poco.py)
    config.num_components = 6  # Number of frequency bands
    config.decomp_kind = "haar"  # Decomposition method
    config.prism_tree_depth = 2  # Tree depth
    config.prism_overlap = 8  # Overlap for tree splits
    config.hidden_dim = 64  # Hidden dimension
    config.selector_hidden = 32  # Selector hidden dimension
    config.prism_fm_dropout = 0.1  # Dropout rate

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = ["celegans"]  # Only celegans dataset
    config_ranges["model_label"] = ["PRISMPOCO"]  # Use PRISMPOCO model

    # Generate configs: 1 dataset × 1 seed = 1 job
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def prism_test_144_32_prism_Celegon():
    """Minimal experiment to trigger external PRISM runner via the main launcher.
    Must return a dict[seed] -> list[BaseConfig] to match POCO's expected format.

    Customization via environment variables (comma-/space-separated):
      - PRISM_DATASETS: list of dataset labels (default: zebrafish_pc)
      - PRISM_MODELS: list of model labels (default: PRISM)
      - PRISM_WAVELETS: list of integers for num_wavelets (default: 6)
      - PRISM_NUM_SEEDS: integer number of seeds (default: 1)
    """
    config = NeuralPredictionConfig()
    config.experiment_name = "prism_test"
    # Defaults; will be overridden by vary_config ranges below
    config.model_label = "PRISM"
    config.max_batch = 5000
    config.num_ep = 50  # Set max epochs to 50
    # Create separate configurations for PRISM and POCO
    prism_configs = []
    poco_configs = []

    # PRISM configurations
    for dataset in ["celegans", "zebrafishahrens_pc"]:
        prism_config = NeuralPredictionConfig()
        prism_config.experiment_name = "prism_4_depth"
        prism_config.model_label = "PRISM"
        # Use dataset label without session filtering first
        prism_config.dataset_label = dataset
        prism_config.max_batch = 5000
        prism_config.num_ep = 50  # Set max epochs to 50
        prism_config.seq_length = 176
        prism_config.pred_length = 32
        prism_config.num_wavelets = 5
        prism_config.prism_overlap = 8
        prism_config.prism_tree_depth = 2
        prism_config.prism_tree_mode = "recursive"
        prism_config.prism_target_sizes = None
        prism_config.use_last_layer = True
        prism_configs.append(prism_config)

    # Combine all configurations
    all_configs = prism_configs

    # Configure models and datasets
    configs_dict = {0: all_configs}
    configs_dict = configure_models(configs_dict)
    configs_dict = configure_dataset(configs_dict)

    # Apply session filtering for zebrafishahrens dataset (exclude session 8)
    for seed, config_list in configs_dict.items():
        for config in config_list:
            if "zebrafishahrens_pc" in config.dataset_label:
                # Set session IDs to exclude session 8
                for label, dataset_config in config.dataset_config.items():
                    if "zebrafishahrens" in label:
                        dataset_config.session_ids = [
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                            6,
                            7,
                            9,
                            10,
                            11,
                            12,
                            13,
                            14,
                        ]

    # Set custom model names and save paths
    for seed, config_list in configs_dict.items():
        for config in config_list:
            # Set custom model names
            if config.model_label == "PRISM":
                config.model_name = f"{config.dataset_label}_PRISM_dp{config.prism_tree_depth}_sl{config.seq_length}_pl{config.pred_length}_w{config.num_wavelets}_ov{config.prism_overlap}_s{seed}"

            # Update save path
            config.save_path = os.path.join(
                EXPERIMENTS_DIR, config.experiment_name, config.model_name
            )

    return configs_dict


def prism_test():
    """Minimal experiment to trigger external PRISM runner via the main launcher.
    Must return a dict[seed] -> list[BaseConfig] to match POCO's expected format.

    Customization via environment variables (comma-/space-separated):
      - PRISM_DATASETS: list of dataset labels (default: zebrafish_pc)
      - PRISM_MODELS: list of model labels (default: PRISM)
      - PRISM_WAVELETS: list of integers for num_wavelets (default: 6)
      - PRISM_NUM_SEEDS: integer number of seeds (default: 1)
    """
    config = NeuralPredictionConfig()
    config.experiment_name = "prism_test"
    # Defaults; will be overridden by vary_config ranges below
    config.model_label = "PRISM"
    config.max_batch = 5000
    config.num_ep = 50  # Set max epochs to 50
    # Create separate configurations for PRISM and POCO
    prism_configs = []
    poco_configs = []

    # PRISM configurations
    for dataset in ["celegans", "zebrafishahrens_pc"]:
        prism_config = NeuralPredictionConfig()
        prism_config.experiment_name = "prism_test_48_16"
        prism_config.model_label = "PRISM"
        # Use dataset label without session filtering first
        prism_config.dataset_label = dataset
        prism_config.max_batch = 5000
        prism_config.num_ep = 50  # Set max epochs to 50
        prism_config.seq_length = 48
        prism_config.pred_length = 16
        prism_config.num_wavelets = 8
        prism_config.prism_overlap = 8
        prism_config.prism_tree_depth = 2
        prism_config.prism_tree_mode = "recursive"
        prism_config.prism_target_sizes = None
        prism_config.use_last_layer = True
        prism_configs.append(prism_config)

    # Combine all configurations
    all_configs = prism_configs

    # Configure models and datasets
    configs_dict = {0: all_configs}
    configs_dict = configure_models(configs_dict)
    configs_dict = configure_dataset(configs_dict)

    # Apply session filtering for zebrafishahrens dataset (exclude session 8)
    for seed, config_list in configs_dict.items():
        for config in config_list:
            if "zebrafishahrens_pc" in config.dataset_label:
                # Set session IDs to exclude session 8
                for label, dataset_config in config.dataset_config.items():
                    if "zebrafishahrens" in label:
                        dataset_config.session_ids = [
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                            6,
                            7,
                            9,
                            10,
                            11,
                            12,
                            13,
                            14,
                        ]

    # Set custom model names and save paths
    for seed, config_list in configs_dict.items():
        for config in config_list:
            # Set custom model names
            if config.model_label == "PRISM":
                config.model_name = f"{config.dataset_label}_PRISM_dp{config.prism_tree_depth}_sl{config.seq_length}_pl{config.pred_length}_w{config.num_wavelets}_ov{config.prism_overlap}_s{seed}"

            # Update save path
            config.save_path = os.path.join(
                EXPERIMENTS_DIR, config.experiment_name, config.model_name
            )

    return configs_dict


def prism_test_2layer():
    """PRISM experiment with 2 layers and only last layer for bands."""
    # Create separate configurations for PRISM and POCO
    prism_configs = []
    poco_configs = []

    # PRISM configurations with 2 layers
    for dataset in ["celegans", "zebrafishahrens_pc"]:
        prism_config = NeuralPredictionConfig()
        prism_config.experiment_name = "prism_test_2layer"
        prism_config.model_label = "PRISM"
        # Use dataset label without session filtering first
        prism_config.dataset_label = dataset
        prism_config.max_batch = 3000
        prism_config.num_ep = 50  # Set max epochs to 50
        prism_config.seq_length = 64
        prism_config.pred_length = 16
        prism_config.num_wavelets = (
            5  # Increase bands for better frequency representation
        )
        prism_config.prism_overlap = 4  # Increase overlap for better temporal modeling
        prism_config.prism_tree_depth = 2  # 2 layers only
        prism_config.selector_hidden = 32  # Increase MLP capacity significantly
        prism_config.prism_tree_mode = "recursive"
        prism_config.prism_target_sizes = None
        prism_configs.append(prism_config)

    # POCO configurations
    for dataset in ["celegans", "zebrafishahrens_pc"]:
        poco_config = NeuralPredictionConfig()
        poco_config.experiment_name = "test_2layer"
        poco_config.model_label = "POCO"
        poco_config.dataset_label = dataset
        poco_config.max_batch = 2000
        poco_config.num_ep = 50  # Set max epochs to 50
        poco_config.seq_length = 64
        poco_config.pred_length = 16
        poco_configs.append(poco_config)

    # Combine all configurations
    all_configs = prism_configs  # + poco_configs

    # Configure models and datasets
    configs_dict = {0: all_configs}
    configs_dict = configure_models(configs_dict)
    configs_dict = configure_dataset(configs_dict)

    # Apply session filtering for zebrafishahrens dataset (exclude session 8)
    for seed, config_list in configs_dict.items():
        for config in config_list:
            if "zebrafishahrens_pc" in config.dataset_label:
                # Set session IDs to exclude session 8
                for label, dataset_config in config.dataset_config.items():
                    if "zebrafishahrens" in label:
                        dataset_config.session_ids = [
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                            6,
                            7,
                            9,
                            10,
                            11,
                            12,
                            13,
                            14,
                        ]

    # Set custom model names and save paths
    for seed, config_list in configs_dict.items():
        for config in config_list:
            # Set custom model names
            if config.model_label == "PRISM":
                config.model_name = f"dataset_label{config.dataset_label}_model_PRISM_2layer_seq{config.seq_length}_s{seed}"
            elif config.model_label == "POCO":
                config.model_name = f"dataset_label{config.dataset_label}_model_POCO_2layer_seq{config.seq_length}_s{seed}"

            # Update save path
            config.save_path = os.path.join(
                EXPERIMENTS_DIR, config.experiment_name, config.model_name
            )

    return configs_dict


def dataset_test():  # just test that dataset loads ...
    config = NeuralPredictionConfig()
    config.experiment_name = "dataset_test"
    config.max_batch = 0
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        [
            "zebrafish",
            "zebrafishahrens",
            "celegans",
            "celegansflavell",
            "mice",
        ]
    ]
    config_ranges["model_label"] = ["NLinear"]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poyo_compare_conditioning():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_conditioning"
    config.model_label = "POCO"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = dataset_list + large_dataset_list
    config_ranges["conditioning_dim"] = [0, 4, 16, 128, 1024]

    configs = vary_config(
        config,
        config_ranges,
        mode="combinatorial",
        num_seed=2,
    )

    for seed in configs.keys():
        for config in configs[seed]:
            config: NeuralPredictionConfig
            if config.conditioning_dim == 0:
                config.model_label = "POYO"

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


single_session_model_list = [
    "POCO",
    "MLP",
    "NLinear",
    "Latent_PLRNN",
    "TexFilter",
    "NetFormer",
    "AR_Transformer",
    "DLinear",
    "TCN",
    "TSMixer",
]
multi_session_model_list = [
    "POCO",
    "MLP",
    "NLinear",
    "Latent_PLRNN",
    "TexFilter",
    "NetFormer",
    "MultiAR_Transformer",
]
single_neuron_model_list = [
    "POCO",
    "MLP",
    "NLinear",
    "TexFilter",
]

dataset_list = [
    "zebrafish_pc",
    "zebrafishahrens_pc",
    "celegansflavell",
    "celegans",
    "mice",
    "mice_pc",
]
large_dataset_list = [
    "zebrafishahrens",
    "zebrafish",
]

# POYO experiments: poyo_compare_compression_factor poyo_compare_num_latents compare_hidden_size poyo_compare_num_layers
# core experiments (single session): compare_models_zebrafish_pc_single_session compare_models_celegans_single_session compare_models_mice_single_session compare_models_zebrafish_ahrens_single_session compare_models_celegans_flavell_single_session
# core experiments (others): compare_models_multi_session compare_models_multi_species zebrafish_multi_datasets compare_models_zebrafish_single_neuron compare_models_sim_multi_session compare_models_sim
# compare dataset size: compare_models_multiple_splits_celegans_flavell compare_models_multiple_splits_mice compare_models_multiple_splits_zebrafish compare_train_length_celegans_flavell compare_train_length_mice compare_train_length_zebrafish


def compare_dataset_filter():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_dataset_filter"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = ["lowpass", "bandpass", "none"]
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = multi_session_model_list

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_large_dataset_filter():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_dataset_filter"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = ["lowpass", "bandpass", "none"]
    config_ranges["dataset_label"] = ["zebrafishahrens"]
    config_ranges["model_label"] = single_neuron_model_list

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_multi_session():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_dataset_filter"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = multi_session_model_list
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def ablations():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_dataset_filter"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = [
        "POCO",
        "POYO",
        "MLP",
        "TACO",
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)

    for seed in configs.keys():
        for config in configs[seed]:
            config: NeuralPredictionConfig
            if config.model_label == "TACO" and config.dataset_label == "mice":
                config.batch_size = 16
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poyo_compare_embedding_mode():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_embedding_mode"
    config.model_label = "POCO"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = ["zebrafish_pc", "mice"]
    config_ranges["unit_embedding_components"] = [
        [],
        ["session"],
        ["session", "unit_type"],
    ]
    config_ranges["latent_session_embedding"] = [
        False,
        True,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poyo_compare_compression_factor():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_compression_factor"
    config.model_label = "POCO"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["compression_factor"] = [
        1,
        4,
        16,
        48,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def poyo_compare_num_latents():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_num_latents"
    config.model_label = "POCO"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["poyo_num_latents"] = [
        1,
        2,
        4,
        8,
        16,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_wd():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_wd"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = ["POCO", "NLinear", "TexFilter"]
    config_ranges["wdecay"] = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 10]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_lr():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_lr"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = ["POCO", "NLinear", "TexFilter"]
    config_ranges["lr"] = [
        1e-4,
        3e-4,
        1e-3,
        5e-3,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_hidden_size():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_hidden_size"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["model_label"] = [
        "POCO",
    ]
    config_ranges["decoder_hidden_size"] = [
        8,
        32,
        128,
        512,
        1024,
        1536,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_context_window_length():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_context_window_length"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        "zebrafish_pc",
        "mice",
    ]
    config_ranges["model_label"] = ["POCO", "NLinear", "TexFilter"]
    config_ranges["seq_length"] = [config.pred_length + x for x in [1, 3, 12, 24, 48]]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)

    for seed in configs.keys():
        for config in configs[seed]:
            config: NeuralPredictionConfig
            config.compression_factor = max(
                1, (config.seq_length - config.pred_length) // 3
            )
    return configs


def poyo_compare_num_layers():
    config = NeuralPredictionConfig()
    config.experiment_name = "poyo_compare_num_layers"
    config.model_label = "POCO"
    config.num_ep = 50  # Set max epochs to 50

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = dataset_list
    config_ranges["decoder_num_layers"] = [
        1,
        4,
        8,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_multi_species():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_multi_species"
    config.dataset_label = [
        "zebrafish_pc",
        "zebrafishahrens_pc",
        "mice_pc",
        "mice",
        "celegans",
        "celegansflavell",
    ]
    config.max_batch = 20000
    config.num_ep = 50  # Set max epochs to 50
    config_ranges = OrderedDict()
    config_ranges["model_label"] = [
        "POCO",
    ]
    config_ranges["log_loss"] = [
        False,
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)
    configs = configure_models(configs)
    configs = configure_dataset(configs)

    return configs


def zebrafish_multi_datasets():
    config = NeuralPredictionConfig()
    config.experiment_name = "zebrafish_multi_datasets"
    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        [
            "zebrafishahrens_pc",
        ],
    ]
    config_ranges["model_label"] = [
        "POCO",
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_zebrafish_pc_single_session():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_zebrafish_single_session"
    config.max_batch = 5000

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        f"zebrafishahrens_pc-{session}" for session in range(19)
    ]
    config_ranges["model_label"] = single_session_model_list
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_celegans_single_session():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_celegans_single_session"
    config.max_batch = 3000

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [f"celegans-{session}" for session in range(5)] + [
        f"celegans_pc-{session}" for session in range(5)
    ]
    config_ranges["model_label"] = single_session_model_list
    config_ranges["seq_length"] = [96]
    config_ranges["pred_length"] = [48]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_celegans_flavell_single_session():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_celegans_flavell_single_session"
    config.max_batch = 500

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        f"celegansflavell-{session}" for session in range(40)
    ]
    config_ranges["model_label"] = single_session_model_list
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_celegans_single_session_96_48():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_celegans_single_session_96_48"
    config.max_batch = 3000

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [f"celegans-{session}" for session in range(5)] + [
        f"celegans_pc-{session}" for session in range(5)
    ]
    config_ranges["model_label"] = single_session_model_list
    config_ranges["seq_length"] = [96]
    config_ranges["pred_length"] = [48]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_celegans_flavell_single_session_96_48():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_celegans_flavell_single_session_96_48"
    config.max_batch = 3000

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        f"celegansflavell-{session}" for session in range(40)
    ]
    config_ranges["model_label"] = single_session_model_list
    config_ranges["seq_length"] = [96]
    config_ranges["pred_length"] = [48]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_mice_single_session():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_mice_single_session"
    config.max_batch = 5000

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [f"mice-{session}" for session in range(12)] + [
        f"mice_pc-{session}" for session in range(12)
    ]
    config_ranges["model_label"] = single_session_model_list
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_zebrafish_ahrens_single_session():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_zebrafish_ahrens_single_session"
    config.max_batch = 5000

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        f"zebrafishahrens_pc-{session}" for session in range(15)
    ]
    config_ranges["model_label"] = single_session_model_list
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def create_splits(n_sessions, n_split_list, dataset_name):
    splits = []
    for n_split in n_split_list:
        if n_split == 1:
            splits.append(f"{dataset_name}-0-{n_sessions}")
            continue
        elif n_split == n_sessions:
            for i in range(n_sessions):
                splits.append(f"{dataset_name}-{i}")
            continue
        split_size = n_sessions // n_split
        residual = n_sessions - split_size * n_split
        start = 0
        for i in range(n_split):
            end = start + split_size + (1 if i < residual else 0)
            splits.append(f"{dataset_name}-{start}-{end}")
            start = end
    return splits


training_set_size_models = ["POCO", "NLinear", "TexFilter"]


def compare_models_multiple_splits_celegans_flavell():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_multiple_splits"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
        "lowpass",
    ]
    config_ranges["dataset_label"] = create_splits(
        40, [1, 2, 3, 5, 8, 12, 20, 40], "celegansflavell"
    )
    config_ranges["model_label"] = ["POCO", "TexFilter"]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_multiple_splits_mice():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_multiple_splits"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
        "lowpass",
    ]
    config_ranges["dataset_label"] = create_splits(12, [1, 2, 3, 4, 6, 12], "mice")
    config_ranges["model_label"] = ["POCO", "TexFilter"]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def mice_200_poco_mlp():
    config = NeuralPredictionConfig()
    config.experiment_name = "mice_200"
    config.max_batch = 5000
    config.batch_size = 128

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = ["mice"]
    config_ranges["model_label"] = ["POCO", "MLP_L"]
    config_ranges["seq_length"] = [432]
    config_ranges["pred_length"] = [96]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return _apply_mice_split_ids(configs, "custom_selected")


def mice_800_poco_mlp():
    config = NeuralPredictionConfig()
    config.experiment_name = "mice_800"
    config.max_batch = 4000
    config.batch_size = 128

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = ["mice"]
    config_ranges["model_label"] = ["MLP_L", "POCO"]
    config_ranges["seq_length"] = [432]
    config_ranges["pred_length"] = [96]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return _apply_mice_split_ids(configs, "medium")


def mice_1335_poco_mlp():
    config = NeuralPredictionConfig()
    config.experiment_name = "mice_1335"
    config.max_batch = 4000
    config.batch_size = 64

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = ["mice"]
    config_ranges["model_label"] = ["POCO", "MLP_L"]
    config_ranges["seq_length"] = [432]
    config_ranges["pred_length"] = [96]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return _apply_mice_split_ids(configs, "large")


def compare_models_multiple_splits_zebrafish():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_multiple_splits"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = create_splits(
        19, [1, 2, 3, 5, 10, 19], "zebrafish"
    ) + create_splits(19, [1, 2, 3, 5, 10, 19], "zebrafish_pc")
    config_ranges["model_label"] = ["POCO", "TexFilter"]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_multiple_splits_zebrafish_ahrens():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_multiple_splits"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = create_splits(
        15, [1, 2, 3, 5, 8, 15], "zebrafishahrens"
    ) + create_splits(15, [1, 2, 3, 5, 8, 15], "zebrafishahrens_pc")
    config_ranges["model_label"] = ["POCO", "TexFilter"]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_multiple_splits_zebrafish_ahrens_lowpass():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_multiple_splits"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "lowpass",
    ]
    config_ranges["dataset_label"] = create_splits(
        15, [1, 2, 3, 5, 8, 15], "zebrafishahrens"
    ) + create_splits(15, [1, 2, 3, 5, 8, 15], "zebrafishahrens_pc")
    config_ranges["model_label"] = ["POCO", "TexFilter"]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_train_length_celegans_flavell():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_train_length"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
        "lowpass",
    ]
    config_ranges["dataset_label"] = [
        "celegansflavell",
    ]
    config_ranges["model_label"] = training_set_size_models
    config_ranges["train_data_length"] = [
        256,
        512,
        768,
        1024,
        1536,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_train_length_mice():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_train_length"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
        "lowpass",
    ]
    config_ranges["dataset_label"] = [
        "mice",
    ]
    config_ranges["model_label"] = training_set_size_models
    config_ranges["train_data_length"] = [
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
    ]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_train_length_zebrafish():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_train_length"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = [
        "zebrafish",
        "zebrafish_pc",
    ]
    config_ranges["model_label"] = training_set_size_models
    config_ranges["train_data_length"] = [256, 512, 1024, 1536, 2048, 3072]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_train_length_zebrafish_ahrens():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_train_length"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
        "lowpass",
    ]
    config_ranges["dataset_label"] = [
        "zebrafishahrens_pc",
    ]
    config_ranges["model_label"] = training_set_size_models
    config_ranges["train_data_length"] = [256, 512, 1024, 1536, 2048, 3072]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=2)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_zebrafish_single_neuron():  # need h100
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_zebrafish_single_neuron"

    config_ranges = OrderedDict()
    config_ranges["dataset_label"] = large_dataset_list
    config_ranges["model_label"] = single_neuron_model_list
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=4)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


selected_models = [
    "POCO",
]


def compare_models_sim_multi_session():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_sim_multi_session"

    config_ranges = OrderedDict()
    config_ranges["connectivity_noise"] = [0, 0.05, 0.5, 1]
    config_ranges["dataset_label"] = [f"sim_{n}" for n in [300]]
    config_ranges["model_label"] = selected_models
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=16)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_sim():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_sim"
    config.max_batch = 5000

    config_ranges = OrderedDict()
    config_ranges["connectivity_noise"] = [0, 0.05, 0.5, 1]
    config_ranges["dataset_label"] = [
        f"sim_{n}-{seed}" for n in [300] for seed in range(16)
    ]
    config_ranges["model_label"] = selected_models

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=16)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_models_sim_all():
    config = NeuralPredictionConfig()
    config.experiment_name = "compare_models_sim"
    config.max_batch = 5000

    config_ranges = OrderedDict()
    config_ranges["connectivity_noise"] = [
        0,
    ]
    config_ranges["dataset_label"] = [
        f"sim_{n}-{seed}" for n in [150, 300] for seed in range(1)
    ]
    config_ranges["model_label"] = single_session_model_list

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=16)
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def basemodels():  # train the base model on some sessions/datasets, used for finetuning
    config = NeuralPredictionConfig()
    config.experiment_name = "basemodels"

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = [
        [
            "zebrafish_pc-*",
        ],
        ["zebrafish_pc"],
        [
            "zebrafishahrens_pc-0-11",
        ],
        ["zebrafishahrens_pc"],
        [
            "zebrafish_pc-*",
            "zebrafishahrens_pc",
        ],
        [
            "zebrafish_pc",
            "zebrafishahrens_pc-0-11",
        ],
        ["zebrafish_pc", "zebrafishahrens_pc"],
        ["mice-0-10"],
    ]
    # config_ranges['dataset_label'] = [config_ranges['dataset_label'][x] for x in [0, 2, 7]]
    config_ranges["model_label"] = ["POCO", "TACO", "MLP", "UICO", "MLP_L", "UICO_L"]

    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)

    for seed in configs.keys():
        for config in configs[seed]:
            config: NeuralPredictionConfig
            if config.model_label == "TACO" and config.dataset_label[0].startswith(
                "mice"
            ):
                config.batch_size = 16

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def finetuning_cfg(
    name="finetuning", max_batch=2000
):  # compare finetuning (all), only train embedding, train from scratch, linear/mlp train from scratch
    config = NeuralPredictionConfig()
    config.experiment_name = name
    config.log_every = 20
    config.max_batch = max_batch

    if max_batch == 0:
        config.log_every = config.max_batch = 1
        config.lr = 0

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = (
        [f"zebrafish_pc-{id}" for id in [4, 9, 14, 18]]
        + [f"zebrafishahrens_pc-{id}" for id in [11, 12, 13, 14]]
        + [f"mice-{id}" for id in [10, 11]]
    )
    config_ranges["model_label"] = [
        "Pre-POCO(Full)",
        "Pre-POCO(UI)",
        "Pre-POCO(UI+MLP)",
        "Pre-MLP",
        "Pre-TACO",
        "Pre-UICO(Full)",
        "Pre-UICO(UI)",
        "Pre-MLP_L",
        "Pre-UICO_L(Full)",
        "Pre-UICO_L(UI)",
        "POCO",
        "TACO",
        "UICO",
        "NLinear",
        "MLP",
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)

    pretrained_model_types = [
        "POCO",
        "TACO",
        "MLP",
        "UICO",
        "MLP_L",
        "UICO_L",
    ]
    pretrained_model_id_dict = {
        "zebrafish_pc": 0,
        "zebrafishahrens_pc": 2,
        "mice": 7,
    }  # corresponding to the dataset_id in the basemodels function

    for seed, config_list in configs.items():
        for config in config_list:
            config: NeuralPredictionConfig
            if config.model_label.startswith("Pre-"):
                config.finetuning = True

                model_id = pretrained_model_id_dict[
                    config.dataset_label.split("-")[0]
                ] * len(pretrained_model_types)
                model_label = config.model_label.split("(")[0][4:]
                model_id = model_id + pretrained_model_types.index(model_label)

                config.load_path = os.path.join(
                    basemodels()[seed][model_id].save_path, "net_best.pth"
                )
                if config.model_label.endswith("(UI)"):
                    config.freeze_backbone = True
                    config.freeze_conditioned_net = True
                elif config.model_label == "Pre-POCO(UI+MLP)":
                    config.freeze_backbone = True
                config.model_label = model_label

            if config.model_label == "TACO" and config.dataset_label.startswith("mice"):
                config.batch_size = 16

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def finetuning():
    return finetuning_cfg(name="finetuning", max_batch=2000)


def zeroshot():
    return finetuning_cfg(name="zeroshot", max_batch=0)


def finetuning_test_time():
    config = NeuralPredictionConfig()
    config.experiment_name = "finetuning_test"
    config.log_every = 50
    config.max_batch = 200
    config.batch_size = 1

    config.load_path = os.path.join(basemodels()[0][0].save_path, "net_best.pth")
    config.freeze_backbone = True
    config.freeze_conditioned_net = True
    config.finetuning = True

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = [
        f"zebrafish_pc-{id}"
        for id in [
            4,
        ]
    ]
    config_ranges["model_label"] = [
        "POCO",
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=1)

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs


def compare_pretraining_dataset():
    config = NeuralPredictionConfig()
    config.experiment_name = "finetuning"
    config.log_every = 20
    config.max_batch = 2000

    config_ranges = OrderedDict()
    config_ranges["dataset_filter"] = [
        "none",
    ]
    config_ranges["dataset_label"] = [f"zebrafish_pc-{id}" for id in [4, 9, 14, 18]] + [
        f"zebrafishahrens_pc-{id}" for id in [11, 12, 13, 14]
    ]
    config_ranges["model_label"] = [
        "Pre-POCO(Ahrens)",
        "Pre-POCO(Deisseroth)",
        "Pre-POCO(Both Datasets)",
        "POCO",
        "NLinear",
        "MLP",
    ]
    configs = vary_config(config, config_ranges, mode="combinatorial", num_seed=3)

    pretrained_model_id_dict = {
        "(Deisseroth)": {
            "zebrafish_pc": 0,
            "zebrafishahrens_pc": 1,
        },
        "(Ahrens)": {
            "zebrafish_pc": 3,
            "zebrafishahrens_pc": 2,
        },
        "(Both Datasets)": {
            "zebrafish_pc": 4,
            "zebrafishahrens_pc": 5,
        },
    }

    for seed, config_list in configs.items():
        for config in config_list:
            config: NeuralPredictionConfig
            if config.model_label.startswith("Pre-POCO"):
                config.finetuning = True
                model_id = pretrained_model_id_dict[config.model_label[8:]][
                    config.dataset_label.split("-")[0]
                ]
                config.load_path = os.path.join(
                    basemodels()[seed][model_id].save_path, "net_best.pth"
                )
                config.freeze_backbone = True
                config.freeze_conditioned_net = True
                config.model_label = "POCO"

    configs = configure_models(configs)
    configs = configure_dataset(configs)
    return configs
