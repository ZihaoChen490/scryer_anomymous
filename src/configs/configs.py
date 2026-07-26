"""
Configurations for the project
format adapted from https://github.com/gyyang/olfaction_evolution

Be aware that the each field in the configuration must be in basic data type that
jason save and load can preserve. each field cannot be complicated data type
"""

import logging
import os
import os.path as osp
import torch

# Global constants (merged from config_global.py)
NP_SEED = 233
TCH_SEED = 3407

# Directory paths
ROOT_DIR = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
FIG_DIR = osp.join(ROOT_DIR, "figures")
DATA_DIR = os.path.join(ROOT_DIR, "temp", "data")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "temp", "scryer_fm_runs", "poco_experiments")

ZEBRAFISH_RAW_DIR = os.path.join(DATA_DIR, "raw_zebrafish")
ZEBRAFISH_AHRENS_RAW_DIR = os.path.join(DATA_DIR, "raw_zebrafish_ahrens")
EXP_TYPES = ["control", "shocked", "reshocked", "ketamine"]
CELEGANS_RAW_DIR = os.path.join(DATA_DIR, "raw_celegans_zimmer")
CELEGANS_FLAVELL_RAW_DIR = os.path.join(DATA_DIR, "raw_celegans_flavell")
MICE_RAW_DIR = os.path.join(DATA_DIR, "processed_mice")
MICE_BRAIN_AREAS = ["PPC", "RSP", "V1", "M2"]
ZEBRAFISH_BRAIN_AREAS = [
    "LHb",
    "MHb",
    "gc",
    "raphe",
    "ctel",
    "vent",
    "dthal",
    "vthal",
]

N_ZEBRAFISH_SESSIONS = 19
N_ZEBRAFISH_AHNRENS_SESSIONS = 15
N_CELEGANS_SESSIONS = 5
N_CELEGANS_FLAVELL_SESSIONS = 40
N_MICE_SESSIONS = 12

RAW_DATA_SUFFIX = "_CNMF_compressed.h5"
ZEBRAFISH_PROCESSED_DIR = os.path.join(DATA_DIR, "processed_zebrafish")
ZEBRAFISH_AHRENS_PROCESSED_DIR = os.path.join(DATA_DIR, "processed_zebrafish_ahrens")
CELEGANS_PROCESSED_DIR = os.path.join(DATA_DIR, "processed_celegans_zimmer")
CELEGANS_FLAVELL_PROCESSED_DIR = os.path.join(DATA_DIR, "processed_celegans_flavell")
MICE_PROCESSED_DIR = os.path.join(DATA_DIR, "processed_mice")
SIM_DIR = osp.join(DATA_DIR, "simulations")

# device to run algorithm on
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
MAP_LOC = "cuda:0" if USE_CUDA else torch.device("cpu")
LOG_LEVEL = logging.INFO


def _trace_enabled() -> bool:
    return os.getenv("TRACE", "").strip().lower() in {"1", "true", "yes", "on"}

BASE_MODEL_COLORS = {
    "NLinear": "#2C4875",
    "DLinear": "#5A7684",
    "POYO": "#edae49",
    "POCO": "#E67E22",
    "TACO": "#E99675",
    "Latent_PLRNN": "#9B3D3D",
    "AR_Transformer": "#4E5D6C",
    "MultiAR_Transformer": "#4E5D6C",
    "NetFormer": "#A0C4FF",
    "TexFilter": "#68A4D3",
    "PRISM": "#8B5CF6",
    "TCN": "#E99675",
    "MLP": "#005F73",
    "TSMixer": "#C9A66B",
}
MODEL_COLORS = {}
for model in BASE_MODEL_COLORS:
    MODEL_COLORS["All_" + model] = BASE_MODEL_COLORS[model] + "60"
    MODEL_COLORS["MS_" + model] = BASE_MODEL_COLORS[model]
    MODEL_COLORS[model] = BASE_MODEL_COLORS[model] + "85"


class BaseConfig(object):

    def __init__(self):
        """
        model_type: model type, eg. "ConvRNNBL"
        task_type: task type, eg. "n_back"
        """
        self.experiment_name = None
        self.model_name = None
        self.model_type = None
        self.task_type = None
        self.dataset = None
        self.save_path = None
        self.run_group = None
        self.run_model_type = None
        self.skip_viz = True
        self.model_label = None
        self.dataset_label = None
        self.seed = 0

        # weight for each dataset
        self.mod_w = [
            1.0,
        ]

        # Specify required resources (only used when running on cluster)
        self.hours = 24
        self.mem = 32
        self.cpu = 2
        self.num_workers = 8

        # if not None, load model from the designated path
        self.load_path = None
        self.partial_load_path = None
        self.partial_load_hdec2_to_hdec1 = False
        self.finetuning = False
        self.freeze_backbone = False

    def update(self, new_config):
        self.__dict__.update(new_config.__dict__)

    def __str__(self):
        return str(self.__dict__)


class SupervisedLearningBaseConfig(BaseConfig):

    def __init__(self):
        super().__init__()

        # optimizer, scheduler
        self.batch_size = 64
        self.optimizer_type = "AdamW"
        self.lr = 3e-4
        self.wdecay = 1e-4
        self.log_loss = (
            False  # if True, use log loss, could be useful for multi-dataset training
        )
        self.use_lr_scheduler = False
        self.scheduler_type = "CosineAnnealing"
        self.grad_clip = 5

        # training, evaluation
        self.num_ep = 100000
        self.max_batch = 10000
        self.perform_val = True
        self.perform_test = True
        self.log_every = (
            100  # test on validation set every log_every batches and print the loss
        )
        self.save_every = 50000

        # early stopping / convergence
        self.early_stop_enabled = False  # Enable early stopping based on convergence
        self.early_stop_patience = (
            10  # Number of evaluations without improvement before stopping
        )
        self.early_stop_min_delta = 1e-6  # Minimum change to qualify as an improvement
        self.early_stop_monitor = (
            "val_loss"  # Metric to monitor: 'val_loss' or 'train_loss'
        )

        # autoregressive model config
        self.model_type = "Autoregressive"
        self.rnn_type = "LSTM"
        self.num_layers = 1
        self.teacher_forcing = True
        self.rnn_layernorm = False
        self.hidden_size = 512
        self.rnn_alpha = 0.05  # only for LRRNN, CTRNN, PLRNN
        self.rnn_rank = 4  # only for Low-Rank RNN (LRRNN)
        self.learnable_alpha = False
        self.rnn_residual_connection = True  # only for Low-Rank RNN (LRRNN)

        # TCN model config
        self.stem_ratio = 6
        self.downsample_ratio = 1
        self.ffn_ratio = 1
        self.patch_size = 4
        self.patch_stride = 4
        self.num_blocks = [1]
        self.large_size = [17]
        self.small_size = [5]
        self.dims = [64, 64, 64, 64]
        self.dw_dims = [64, 64, 64, 64]
        self.small_kernel_merged = False
        self.call_structural_reparam = False
        self.use_multi_scale = False
        self.dropout = 0.3
        self.kernel_size = 25
        self.individual = 0
        self.freq = "h"
        self.revin = 1
        self.affine = 0
        self.subtract_last = 0
        self.head_dropout = 0
        self.decomposition = 0

        # latent model config
        self.tf_interval = 4
        self.hidden_size
        self.rnn_type  # only support RNNs without input: CTRNN, PLRNN, ...
        self.latent_to_ob = "linear"  # or 'identity'
        self.rnn_alpha
        self.target_mode = "raw"  # or 'derivative'

        # decoder config
        self.tokenizer_dir = None
        self.tokenizer_type = "none"  # or 'cnn', 'vqvae'
        self.circular_conv = False
        self.population_token = False  # if True, use a single token for the whole population, otherwise use individual tokens
        self.population_token_dim = 512
        self.tokenizer_state_dict_file = f"net_{self.max_batch}.pth"
        self.decoder_type = "Transformer"  # or 'MLP', 'Linear'
        self.decoder_hidden_size = 128
        self.separate_projs = False
        self.decoder_proj_init = "fan_in"

        # config for normalizer, only used for model that includes the MuStd module
        self.normalize_input = (
            False  # if True, normalize the input to the decoder; only works
        )
        self.mu_std_loss_coef = 0
        self.mu_module_mode = "none"  # 'last', 'original', 'learned', 'none', ...
        self.std_module_mode = "none"  # 'original', 'learned', 'learned_exp', 'none', ..., see models/layers/normalizer.py
        self.mu_std_separate_projs = False

        self.compression_factor = 16
        self.conditioning = "none"  # or 'mlp'
        self.conditioning_dim = 1024
        self.conditioning_layers = 1
        self.freeze_conditioned_net = False
        self.decoder_context_length = None  # if not None, use the last decoder_context_length steps as input to the decoder model

        # poyo config
        self.poyo_num_latents = 8
        self.latent_session_embedding = False
        self.unit_embedding_components = [
            "session",
        ]  # embeddings that will in added on top of unit embedding
        self.poyo_query_mode = "single"  # or 'multi'
        self.poyo_output_mode = "query"  # or 'latent'
        self.decoder_num_layers = 1
        self.decoder_num_heads = 16
        self.poyo_unit_dropout = 0
        self.rotary_attention_tmax = 100
        self.poyo_embedding_only = False

        # for mlp
        self.mlp_hidden_size = 1024
        self.mlp_hidden_layers = 1

        # for tsmixer
        self.tsmixer_ff_dim = 64

        # for filter net
        self.filter_embed_size = 128
        self.dropout

        # for netformer
        self.netformer_embed_size = 30

        self.do_analysis = False


class DatasetConfig:

    def __init__(self):
        self.dataset = None  # set in configure_model_datasets.py
        self.batch_size = None
        self.num_workers = 8
        self.pin_memory = True
        self.persistent_workers = True
        self.prefetch_factor = 2
        self.pred_length = None
        self.seq_length = None
        self.show_chance = True

        self.train_split = 0.6
        self.val_split = 0.2
        self.test_split = 0.2
        self.patch_length = (
            5000  # train and val sets will be divided in each patch_length segment
        )
        self.session_ids = None  # if not None, only use data from these sessions
        self.animal_ids = None  # if not None, only use data from these animals
        self.pc_dim = 512  # number of principal components to used for training, if None, predict original data
        self.fc_dim = None  # number of functional clusters to used for training; pc_dim will be ignored if this is not None
        self.normalize_mode = "none"  # 'minmax' (target will be [-1, 1]) or 'zscore' (target will zero-mean and unit variance) or 'none'
        self.sampling_freq = 1  # downsample the data by this factor
        self.sampling_mode = "avg"
        self.test_set_window_stride = (
            1  # larger stride will make the test set smaller but faster to evaluate
        )
        self.shuffle_test = False  # if True, shuffle the test set, otherwise use the original order of the data
        self.split_config_path = None  # path to dataset split yaml (mice)
        self.split_name = None  # split name in yaml (mice)
        self.eval_session_ids = (
            None  # optional: filter eval/test windows without changing vocab
        )

        # config for simulated data
        self.n_neurons = 512  # only used for simulated dataset: the number of neurons used for training
        self.n_regions = 1
        self.ga = 2.0
        self.sim_noise_std = 0.1
        self.portion_observable_neurons = 1  # only used for simulated dataset: the portion of neurons that are observable
        self.train_data_length = 1000000
        self.sparsity = 1
        self.use_template_connectivity = True
        self.connectivity_noise = 1
        self.tseed = 0

        # only available for zebrafish data and when pc_dim is None, could be any brain region name, 'all',
        # or 'average' (in which case we will average the neural activity within each brain region)
        self.brain_regions = "all"
        self.exp_types = EXP_TYPES
        self.filter_type = "none"  # 'lowpass', 'highpass', 'bandpass', 'none'

        # mice window/QC controls
        self.qc_enable = False
        self.mice_window_stride = None
        self.mice_qc_enable = False
        self.mice_qc_variance_threshold = None
        self.mice_qc_mae_threshold = 1.0
        self.mice_qc_negative_ratio = 1.0  # -1 for all, 0 for none, >0 for ratio relative to positives
        self.mice_qc_seed = 0
        self.mice_qc_resample_every = None
        self.mice_channel_var_threshold = None
        self.mice_qc_max_windows = None
        self.mice_qc_label_source = "waveform"  # waveform | spike_amplitudes
        self.mice_qc_peak_threshold = None  # unified sigma multiplier: 0=all pass, >0=peak>k*sigma; None=multi-bin
        self.mice_spike_label_dir = None
        self.event_enriched = False  # use SpikePrediction task for any dataset

    def to_dict(self):
        return {key: getattr(self, key) for key in self.__dict__}

    def __str__(self):
        return str(self.__dict__)


class NeuralPredictionConfig(SupervisedLearningBaseConfig):

    def __init__(self):
        super().__init__()

        self.task_type = "neural_prediction"

        self.seq_length = 64  # the total length of a sequence
        self.pred_length = 16  # the last pred_length frames will be predicted
        self.perform_test = True
        self.perform_val = True
        self.loss_mode = "prediction"  # or 'autoregressive'. If 'autoregressive', loss will be computed on next-step predictions starting from the first frame of the sequence.

        # config for data
        self.dataset = "zebrafish"  # or a list of dataset names
        self.dataset_filter = (
            "none"  # used for real neural data: 'lowpass', 'bandpass', 'none'
        )
        self.connectivity_noise = None  # used for simulated data
        self.dataset_config = {}

        self.max_batch = 10000
        self.test_batch = 100000  # test on all available data

        # Training loss
        self.loss_fn = "L1Loss"

        # Spike-related metrics (evaluation)
        self.spike_topk_k = 5
        self.spike_topk_use_abs = True
        self.spike_event_thr = None
        self.spike_event_delta = 2
        self.spike_event_use_abs = True
        self.spike_event_localmax = True
        self.use_fastl0_pred_spike = False
        self.fastl0_gamma = 0.95
        self.fastl0_lambda = 1.0
        self.fastl0_constraint = False

    def to_dict(self):
        # Convert to a JSON-serializable dictionary
        config_dict = {key: getattr(self, key) for key in self.__dict__}
        # Convert dataset_config dictionary values to dicts
        if isinstance(self.dataset_config, dict):
            config_dict["dataset_config"] = {
                k: v.to_dict() if isinstance(v, DatasetConfig) else v
                for k, v in self.dataset_config.items()
            }
        return config_dict


class PRISMFMConfig(NeuralPredictionConfig):
    def __init__(self):
        super().__init__()  
        # ========== Basic parameters ==========
        # Note: seq_length is TOTAL length (input + prediction), matching POCO convention
        # For input=48, pred=16: seq_length should be 48+16=64
        self.seq_length = (
            64  # Total sequence length (input + prediction), matching POCO
        )
        self.pred_length = 16  # Prediction length
        self.batch_size = 512
        self.lr = 3e-4
        self.wdecay = 1e-4  
        self.num_ep = 100  #
        # ========== Training parameters ==========
        self.seed = 0  # Random seed (matching POCO)
        self.device = "cuda"  # Device
        self.save_path = None
        self.run_group = None
        self.run_model_type = None
        self.experiment_name = None  # Save path
        # ========== PRISM core parameters ==========
        self.prism_fm_d_model = 256  # Foundation model dimension
        self.hidden_dim = 256  # Hidden layer dimension
        self.num_components = 5  # Number of frequency bands
        self.prism_fm_dropout = 0.2  # Dropout rate (increased to prevent overfitting)
        self.prism_overlap = 8  # Tree split overlap
        self.decomp_kind = "haar"  # Decomposition method
        self.prism_tree_depth = 2  # Tree depth
        self.selector_hidden = 32  # Selector hidden layer
        self.prism_fm_input_dim = (
            128  # Number of channels processed by PRISM at once (default 128)
        )
        self.prism_norm_mode = "none"  # "asinh" or "none"
        self.use_band_pos = False
        self.retr_query_from_weighted_bands = False
        # ========== Identity Embedding parameters ==========
        self.use_identity = (
            True  # Enable identity embeddings (CRITICAL for multi-session data)
        )
        self.use_unit_id = True
        self.use_session_id = True
        self.use_dataset_id = True
        self.id_dim = (
            128  # Identity embedding dimension (aligned with POCO decoder_hidden_size)
        )

        # ========== Conditioning parameters ==========
        self.conditioning = "mlp"  # 'mlp' or 'none'
        self.conditioning_dim = 256  # Conditioning dimension

        # ========== FiLM Conditioning parameters ==========
        self.use_film_conditioning = (
            True  # Enable FiLM conditioning on PRISM output (default: true)
        )
        self.film_cond_dim = 128  # FiLM conditioning dimension
        self.hdec_out = 2  # 2=scryer(gamma,beta), 1=hista/additive

        # ========== Tokenization parameters ==========
        self.use_tokenization = (
            True  # Enable tokenization for channel embeddings (default: true)
        )
        # Compression factor: POCO default is 16, but we adjust based on seq_length
        # For seq_length=48, use 4 (gives 12 tokens); for longer sequences, use larger values
        # Rule: compression_factor should divide seq_length evenly
        # Set to None for auto-calculation based on seq_length
        self.compression_factor = 16  # Compression factor (default: 16, matching POCO)
        self.use_multi_scale_tokens = True  # Enable multi-scale tokens
        self.multi_scale_candidate_factors = None  # Optional override for seq_len>=336

        # ========== Channel Attention parameters ==========
        self.d_channel_model = 256  # Channel embedding dimension
        self.rotary_nhead = 8  # Number of attention heads (must divide d_channel_model)
        self.rotary_head_dim = (
            32  # Head dimension (d_channel_model // rotary_nhead = 256 // 8 = 32)
        )

        # ========== Wandb parameters ==========
        self.use_wandb = False  # Enable wandb logging
        self.wandb_project = "scryer"  # Wandb project name
        self.wandb_entity = None  # Wandb entity/team (None = default)
        self.wandb_run_name = None  # Wandb run name (None = auto-generate)
        self.normalize_input = True  
        self.mu_std_loss_coef = 0
        self.mu_module_mode = "original"  
        self.std_module_mode = "original" 
        self.mu_std_separate_projs = False
        # ========== Data parameters ==========
        self.data_root = None  # Data root directory
        self.dataset_name = None  # Dataset name
        self.split_config_path = None  # Optional dataset split yaml
        self.split_name = None  # Optional split name
        self.session_ids = None  # Optional per-session selection
        self.eval_session_ids = None  # Optional eval-only session ids
        self.mice_window_stride = 1  # Default stride for mice windows
        self.test_set_window_stride = 1  # Default stride for test windows
        self.qc_enable = False
        self.mice_qc_enable = False
        self.mice_qc_variance_threshold = None
        self.mice_qc_mae_threshold = 1.0
        self.mice_qc_negative_ratio = 1.0  # -1 for all, 0 for none, >0 for ratio relative to positives
        self.mice_qc_seed = 0
        self.mice_qc_resample_every = None
        self.mice_channel_var_threshold = None
        self.mice_qc_label_source = "waveform"  # waveform | spike_amplitudes
        self.mice_qc_peak_threshold = None  # unified sigma multiplier: 0=all pass, >0=peak>k*sigma; None=multi-bin
        self.mice_spike_label_dir = None
        self.eval_label_mode = "qc"  # qc | derived (eval-only ablation)
        self.event_enriched = False  # use SpikePrediction task for any dataset
        self.use_fastl0_pred_spike = False
        self.fastl0_gamma = 0.95
        self.fastl0_lambda = 1.0
        self.fastl0_constraint = False
        # zfish spike training loss mode:
        #   "mse"       — plain MSE on all channels (default, current behaviour)
        #   "event_clr" — event-masked + spike-weighted loss (like mice CLR)
        #                 uses fast peak>k*sigma detector during training (no L0 overhead)
        #                 reuses mice_spike_loss_alpha / mice_spike_loss_mode for weighting
        self.zfish_spike_loss_mode = "mse"
        # fallback_k for event detection in event_clr training mode
        self.zfish_qc_fallback_k = 1.5

    def __str__(self):
        return f"PRISMFMConfig(d_model={self.prism_fm_d_model}, conditioning={self.conditioning})"

    def __repr__(self):
        return self.__str__()


# === Dataset / model configuration helpers (merged from configure_model_datasets.py) ===
sampling_freqs = {
    "zebrafish": 1,
    "zebrafishahrens": 2,
    "mice": 5,
    "celegans": 3,
    "celegansflavell": 2,
}


def configure_dataset(configs: dict, control_time_scale: bool = False):
    """
    Add dataset configurations to the NeuralPredictionConfig objects according to the dataset label.
    """
    for seed, config_list in configs.items():
        for config in config_list:
            config: NeuralPredictionConfig
            labels = config.dataset_label
            config.dataset = []

            if isinstance(labels, str):
                labels = [labels]
                config.dataset_label = labels

            for label in labels:
                session_id = label.split("-")[1] if len(label.split("-")) > 1 else None
                session_id_2 = label.split("-")[2] if len(label.split("-")) > 2 else None
                label_prefix = label.split("-")[0]
                dataset_name = label_prefix.split("_")[0]
                dataset_type = (
                    label_prefix.split("_")[1] if len(label_prefix.split("_")) > 1 else None
                )
                dataset_config = DatasetConfig()

                dataset_config.batch_size = config.batch_size
                dataset_config.num_workers = config.num_workers
                dataset_config.pred_length = config.pred_length
                dataset_config.seq_length = config.seq_length
                dataset_config.train_data_length = (
                    config.train_data_length
                    if hasattr(config, "train_data_length")
                    else int(1e9)
                )

                if session_id is not None:
                    if session_id == "*":
                        assert dataset_name == "zebrafish"
                        dataset_config.session_ids = [
                            0,
                            1,
                            2,
                            3,
                            5,
                            6,
                            7,
                            8,
                            10,
                            11,
                            12,
                            13,
                            15,
                            16,
                            17,
                        ]
                    elif session_id_2 is not None:
                        dataset_config.session_ids = list(
                            range(int(session_id), int(session_id_2))
                        )
                    else:
                        dataset_config.session_ids = [int(session_id)]

                if dataset_name == "zebrafish":
                    config.dataset.append("zebrafish")
                    if dataset_type == "pc":
                        dataset_config.pc_dim = 512
                    elif dataset_type == "fc":
                        dataset_config.fc_dim = 500
                    elif dataset_type is None:
                        dataset_config.pc_dim = None
                        dataset_config.test_set_window_stride = 8
                        dataset_config.batch_size = 8
                        config.mem = max(config.mem, 128)
                    else:
                        raise ValueError(f"Unknown dataset type: {dataset_type}")

                elif dataset_name in ["zebrafishahrens", "zebrafishjain"]:
                    config.dataset.append(dataset_name)
                    if dataset_type == "pc":
                        dataset_config.pc_dim = 512
                    elif dataset_type is None:
                        dataset_config.pc_dim = None
                        dataset_config.test_set_window_stride = 32
                        dataset_config.batch_size = 4
                        config.mem = max(config.mem, 256)
                    else:
                        raise ValueError(f"Unknown dataset type: {dataset_type}")

                elif dataset_name == "zebrafishstim":
                    config.dataset.append("zebrafishstim")
                    dataset_config.exp_types = ["control"]
                    if dataset_type == "pc":
                        dataset_config.pc_dim = 512
                    elif dataset_type == "avg":
                        dataset_config.brain_regions = "average"
                        dataset_config.pc_dim = None
                    elif dataset_type is None:
                        dataset_config.pc_dim = None
                        dataset_config.test_set_window_stride = 32
                        dataset_config.batch_size = 8
                        config.mem = max(config.mem, 128)
                    else:
                        raise ValueError(f"Unknown dataset type: {dataset_type}")

                elif dataset_name in ["celegans", "celegansflavell"]:
                    config.dataset.append(dataset_name)
                    if dataset_type == "pc":
                        dataset_config.pc_dim = 100
                    elif dataset_type is None:
                        dataset_config.pc_dim = None
                    else:
                        raise ValueError(f"Unknown dataset type: {dataset_type}")

                elif dataset_name == "mice":
                    config.dataset.append("mice")
                    if dataset_type == "pc":
                        dataset_config.pc_dim = 512
                    elif dataset_type is None:
                        dataset_config.pc_dim = None
                        dataset_config.test_set_window_stride = 48
                    else:
                        raise ValueError(f"Unknown dataset type: {dataset_type}")
                    if dataset_config.split_name is None:
                        dataset_config.split_name = "custom_selected"

                elif dataset_name == "sim":
                    config.dataset.append("simulation")
                    dataset_config.n_neurons = int(label_prefix.split("_")[-1])
                    dataset_type = (
                        label_prefix.split("_")[1]
                        if len(label_prefix.split("_")) > 2
                        else None
                    )
                    dataset_config.sampling_freq = 5
                    dataset_config.tseed = seed
                    dataset_config.sim_noise_std = 0.1

                    if config.connectivity_noise is not None:
                        dataset_config.connectivity_noise = config.connectivity_noise

                    if dataset_type == "pc":
                        dataset_config.pc_dim = 512
                    elif dataset_type is None:
                        dataset_config.pc_dim = None
                        dataset_config.batch_size = 16
                    else:
                        raise ValueError(f"Unknown dataset type: {dataset_type}")

                else:
                    raise ValueError(f"Unknown dataset label: {label}")

                if control_time_scale and dataset_name in sampling_freqs:
                    dataset_config.sampling_freq = sampling_freqs[dataset_name]

                if config.dataset_filter is not None:
                    dataset_config.filter_type = config.dataset_filter

                dataset_config.dataset = config.dataset[-1]
                config.dataset_config[label] = dataset_config
                if _trace_enabled():
                    context_length = None
                    if dataset_config.seq_length is not None and dataset_config.pred_length is not None:
                        context_length = dataset_config.seq_length - dataset_config.pred_length
                    payload = {
                        "path": "poco_configure_dataset",
                        "dataset_label": label,
                        "dataset": dataset_config.dataset,
                        "seq_length": dataset_config.seq_length,
                        "pred_length": dataset_config.pred_length,
                        "context_length": context_length,
                        "patch_length": dataset_config.patch_length,
                        "test_set_window_stride": dataset_config.test_set_window_stride,
                        "mice_window_stride": getattr(dataset_config, "mice_window_stride", None),
                        "session_ids": dataset_config.session_ids,
                        "eval_session_ids": dataset_config.eval_session_ids,
                        "split_config_path": dataset_config.split_config_path,
                        "split_name": dataset_config.split_name,
                        "pc_dim": dataset_config.pc_dim,
                        "fc_dim": dataset_config.fc_dim,
                        "filter_type": dataset_config.filter_type,
                        "normalize_mode": dataset_config.normalize_mode,
                    }
                    logging.info("[TRACE][dataset-builder] %s", payload)

            config.mod_w = [1] * len(config.dataset)

    return configs


def configure_models(configs: dict):
    """
    Add model configurations to the NeuralPredictionConfig objects according to the model label.
    """
    for seed, config_list in configs.items():
        for config in config_list:
            config: NeuralPredictionConfig
            label = config.model_label

            model_type = label.split("_")[0]
            sub_model_type = label.split("_")[1] if len(label.split("_")) > 1 else None

            if model_type in ["AR", "MultiAR"]:
                config.loss_mode = "autoregressive"
                config.model_type = (
                    "Autoregressive" if model_type == "AR" else "MultiAutoregressive"
                )
                config.rnn_type = sub_model_type
                config.num_layers = 4 if config.rnn_type in ["S4", "Transformer"] else 1
            elif model_type == "Latent":
                config.loss_mode = "autoregressive"
                config.model_type = "LatentModel"
                config.rnn_type = sub_model_type
                if config.rnn_type == "RNN":
                    config.rnn_type = "CTRNNCell"
                elif config.rnn_type[:5] == "LRRNN":
                    config.rnn_rank = int(config.rnn_type[5:])
                    config.rnn_type = "LRRNN"
                config.tf_interval = 4
            elif model_type in [
                "Linear",
                "MLP",
                "Transformer",
                "POYO",
                "POCO",
                "TACO",
                "PRISM",
                "SharedPRISM",
                "EmbeddedPRISM",
                "PRISMFM",
                "PRISMPOCO",
            ]:
                config.model_type = "Decoder"
                config.loss_mode = "prediction"
                config.decoder_type = model_type

                if config.compression_factor is None:
                    config.compression_factor = (
                        config.decoder_context_length
                        if config.decoder_context_length is not None
                        else config.seq_length - config.pred_length
                    )

                if model_type == "POCO":
                    config.conditioning = "mlp"
                    config.decoder_type = "POYO"
                elif model_type == "MLP":
                    config.decoder_hidden_size = 1024
                elif model_type == "TACO":
                    config.conditioning = "mlp"
                    config.decoder_type = "Transformer"
                elif model_type == "PRISM":
                    config.model_type = "PRISM"
                    config.conditioning = "none"
                elif model_type == "SharedPRISM":
                    config.model_type = "SharedPRISM"
                    config.conditioning = "none"
                elif model_type == "EmbeddedPRISM":
                    config.model_type = "EmbeddedPRISM"
                    config.conditioning = "none"
                elif model_type == "PRISMFM":
                    config.model_type = "PRISMFM"
                    config.conditioning = "none"
                    if not hasattr(config, "num_components"):
                        config.num_components = 6
                    if not hasattr(config, "decomp_kind"):
                        config.decomp_kind = "haar"
                    if not hasattr(config, "prism_tree_depth"):
                        config.prism_tree_depth = 2
                    if not hasattr(config, "prism_overlap"):
                        config.prism_overlap = 24
                    if not hasattr(config, "prism_fm_d_model"):
                        config.prism_fm_d_model = 128
                    if not hasattr(config, "prism_fm_num_heads"):
                        config.prism_fm_num_heads = 4
                    if not hasattr(config, "prism_fm_dropout"):
                        config.prism_fm_dropout = 0.1
                elif model_type == "PRISMPOCO":
                    config.model_type = "PRISMPOCO"
                    config.conditioning = "none"
                    if not hasattr(config, "num_components"):
                        config.num_components = 6
                    if not hasattr(config, "decomp_kind"):
                        config.decomp_kind = "haar"
                    if not hasattr(config, "prism_tree_depth"):
                        config.prism_tree_depth = 2
                    if not hasattr(config, "prism_overlap"):
                        config.prism_overlap = 8
                    if not hasattr(config, "hidden_dim"):
                        config.hidden_dim = 64
                    if not hasattr(config, "selector_hidden"):
                        config.selector_hidden = 32
                    if not hasattr(config, "prism_fm_dropout"):
                        config.prism_fm_dropout = 0.1

            elif model_type == "POCOtest":
                config.model_type = "POCOtest"
                config.loss_mode = "prediction"
                config.decoder_type = "POYO"
                config.conditioning = "mlp"
            elif model_type == "NetFormer":
                config.loss_mode = "autoregressive"
                config.model_type = "NetFormer"
                config.normalize_input = True
                config.mu_module_mode = config.std_module_mode = "original"
            else:
                config.loss_mode = "prediction"
                config.model_type = model_type
                assert sub_model_type is None

    return configs
