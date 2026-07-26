"""
Independent Scryer FM training script.
Reuses POCO's data loaders, but uses an independent model and training loop.
"""

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.optim as optim
import numpy as np
import random
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import os.path as osp
import sys
import logging
import time
import itertools
import copy
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import yaml
import subprocess

# Import independent Scryer/PRISM FM module (PROJECT_ROOT already added above)
from src.arch.model import PRISMFM
from src.configs.configs import PRISMFMConfig
from src.arch.utils import data_batch_to_device
from src.configs.cli_scryer import (
    _apply_scryer_params,
    _build_dataset_config,
    create_poco_config_from_prism_config,
    create_poco_config_from_prism_config_multi,
    create_scryer_config_from_prism_config,
    create_scryer_config_from_prism_config_multi,
    create_scryer_config_from_scryer_config,
    create_scryer_config_from_scryer_config_multi,
)

from src.configs.protocols import trace_enabled
# Try to import wandb
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with: pip install wandb")

# Add PROJECT_ROOT to path for src imports
PROJECT_ROOT = Path(__file__).parent.parent.parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import from src (POCO modules copied to src/)
from src.data.dataloader import DatasetIters
from src.configs.configs import (
    NeuralPredictionConfig,
    DatasetConfig,
    SupervisedLearningBaseConfig,
)
from src.utils.train_utils import task_init
from src.utils.transfer_utils import setup_transfer_inputs, expand_baselines_for_transfer
from src.tasks.taskfunctions import NeuralPrediction, TaskFunction
from src.configs.configs import DEVICE
from src.utils.logger import Logger
from src.configs.configs import (
    LOG_LEVEL,
    NP_SEED,
    TCH_SEED,
    USE_CUDA,
    DATA_DIR,
    DEVICE,
    MICE_PROCESSED_DIR,
    ROOT_DIR,
)
from src.utils.train_utils import grad_clipping, log_complete
from src.utils.model_utils import model_init
from src.utils.eval_wandb_utils import log_eval_metrics_to_wandb
from src.utils.checkpoint_utils import apply_val_checkpoint_policy
from src.utils.config_utils import load_config
from src.utils.run_dir import build_scryer_run_dir
from src.utils.tools import run_poco_experiment
import torch.optim.lr_scheduler as lrs

# Global flag to track if inference time has been printed
_inference_time_printed = False




def _is_main_process() -> bool:
    return int(os.getenv("RANK", "0")) == 0


def _state_dict_with_identity(net: nn.Module) -> dict:
    module = net.module if hasattr(net, "module") else net
    # Save unwrapped module keys even when using DataParallel.
    state = module.state_dict()
    tree = (
        module.shared_model.backbone.tree
        if hasattr(module, "shared_model")
        and hasattr(module.shared_model, "backbone")
        and hasattr(module.shared_model.backbone, "tree")
        else None
    )
    identity = getattr(tree, "_last_identity_emb", None) if tree is not None else None
    if identity is not None:
        state["shared_model.backbone.tree._last_identity_emb"] = identity.detach().cpu()
    return state


def _build_resume_state(
    *,
    net: nn.Module,
    optimizer,
    scheduler,
    i_b: int,
    epoch: int,
    step_in_epoch: int,
    config,
) -> dict:
    return {
        "model_state_dict": _state_dict_with_identity(net),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "batch_num": int(i_b),
        "epoch": int(epoch),
        "step_in_epoch": int(step_in_epoch),
        "best_dataset_metric": copy.deepcopy(
            getattr(config, "best_dataset_metric", {})
        ),
        "best_dataset_aux_metrics": copy.deepcopy(
            getattr(config, "best_dataset_aux_metrics", {})
        ),
        "best_dataset_metric_pair": copy.deepcopy(
            getattr(config, "best_dataset_metric_pair", {})
        ),
        "best_dataset_aux_reg_pair": copy.deepcopy(
            getattr(config, "best_dataset_aux_reg_pair", {})
        ),
        "best_dataset_metric_triplet": copy.deepcopy(
            getattr(config, "best_dataset_metric_triplet", {})
        ),
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }


def _restore_resume_state(
    *,
    resume_path: str,
    net: nn.Module,
    optimizer,
    scheduler,
    config,
):
    resume_state = torch.load(resume_path, map_location="cpu")
    if not isinstance(resume_state, dict) or "model_state_dict" not in resume_state:
        raise RuntimeError(
            f"Resume checkpoint must contain full training state with model_state_dict: {resume_path}"
        )
    net.load_state_dict(resume_state["model_state_dict"], strict=True)
    opt_state = resume_state.get("optimizer_state_dict")
    if opt_state is None:
        raise RuntimeError(
            f"Resume checkpoint missing optimizer_state_dict: {resume_path}"
        )
    optimizer.load_state_dict(opt_state)
    sched_state = resume_state.get("scheduler_state_dict")
    if scheduler is not None and sched_state is not None:
        scheduler.load_state_dict(sched_state)
    for attr in [
        "best_dataset_metric",
        "best_dataset_aux_metrics",
        "best_dataset_metric_pair",
        "best_dataset_aux_reg_pair",
        "best_dataset_metric_triplet",
    ]:
        if attr in resume_state:
            setattr(config, attr, copy.deepcopy(resume_state[attr]))
    try:
        if "python_random_state" in resume_state:
            random.setstate(resume_state["python_random_state"])
        if "numpy_random_state" in resume_state:
            np.random.set_state(resume_state["numpy_random_state"])
        if "torch_random_state" in resume_state:
            torch.set_rng_state(resume_state["torch_random_state"])
        if (
            torch.cuda.is_available()
            and resume_state.get("cuda_random_state_all") is not None
        ):
            torch.cuda.set_rng_state_all(resume_state["cuda_random_state_all"])
    except Exception as exc:
        logging.warning("Failed to restore RNG state from resume checkpoint: %s", exc)
    return (
        int(resume_state.get("batch_num", 0)),
        int(resume_state.get("epoch", 0)),
        int(resume_state.get("step_in_epoch", 0)),
    )



def train_from_path(path):
    """Train from a path with a config file in it."""
    logging.basicConfig(level=LOG_LEVEL)
    config = load_config(path)
    model_train(config)


def eval_from_path(path):
    """Evaluate from a path with a config file in it."""
    logging.basicConfig(level=LOG_LEVEL)
    config = load_config(path)
    if not getattr(config, "dataset_config", None):
        dataset_list = (
            list(config.dataset)
            if isinstance(config.dataset, (list, tuple))
            else [config.dataset]
        )
        dataset_labels = list(getattr(config, "dataset_label", []) or dataset_list)
        config.dataset_label = dataset_labels
        config.dataset_config = {}
        for dataset_name, label in zip(dataset_list, dataset_labels):
            _base_name, dataset_cfg = _build_dataset_config(config, dataset_name)
            config.dataset_config[label] = dataset_cfg
    model_eval(config)


def evaluate_performance(
    net: nn.Module,
    config: SupervisedLearningBaseConfig,
    test_data: DatasetIters,
    task_func: NeuralPrediction,
    logger: Logger,
    testloss_list: list = [],
    i_b: int = 0,
    train_loss: float = 0,
    phase: str = "val",
    testing: bool = False,
    extra_eval_data=None,
    optimizer=None,
    scheduler=None,
    epoch: int = 0,
    step_in_epoch: int = 0,
    call_after_testing_callback: bool = True,
):
    """
    Test the model. Print the test loss and accuracy through logger. Save the model if it is the best model.
    """
    model_type = str(getattr(config, "model_type", "") or "").strip().upper()
    use_prism_eval_features = model_type == "PRISMFM"

    # --- PRISM band plotting: enable test mode on the tree and set current epoch ---
    if use_prism_eval_features:
        try:
            # Unwrap wrapped models (for example DataParallel) if present.
            module = net.module if hasattr(net, "module") else net
            if hasattr(module, "backbone") and hasattr(module.backbone, "tree"):
                module.backbone.tree.test_mode = True
                # current epoch approximated from i_b and config.log_every if available
                epoch_like = getattr(config, "current_epoch", 0)
                if hasattr(module, "set_current_epoch"):
                    module.set_current_epoch(epoch_like)
        except Exception:
            pass

    net.eval()
    start = time.time()
    prev_testing = getattr(task_func, "testing", False)
    task_func.testing = testing
    use_train_objective_on_val = (
        use_prism_eval_features
        and
        (not testing)
        and phase == "val"
        and bool(getattr(config, "val_report_train_loss", True))
    )
    train_phase_snapshot = None
    if use_train_objective_on_val:
        # Snapshot train-phase accumulators so extra val-time train-objective
        # passes do not pollute train metrics.
        train_phase_snapshot = {}
        for attr_name, attr_val in vars(task_func).items():
            if isinstance(attr_val, dict) and "train" in attr_val:
                try:
                    train_phase_snapshot[attr_name] = copy.deepcopy(attr_val["train"])
                except Exception:
                    pass

    # Identify device
    device_name = next(net.parameters()).device
    logging.info(
        f"Starting performance evaluation ({phase}, testing={testing}) on device: {device_name}..."
    )

    try:
        with torch.no_grad():
            test_data.reset()
            all_loss = 0
            all_train_objective_loss = 0.0

            for i_tloader, test_iter in enumerate(test_data.data_iters):
                total = 0
                test_loss = 0.0
                train_objective_loss = 0.0

                pbar = tqdm(test_iter, desc=f"Eval {phase} [loader {i_tloader}]")
                for t_data in pbar:
                    t_data = get_full_input(
                        t_data, i_tloader, config, test_data.input_sizes
                    )
                    result = task_func.roll(net, t_data, phase)
                    loss, num = result[:2]
                    test_loss += loss.item() * num
                    total += num
                    if use_train_objective_on_val:
                        # Evaluate train objective on val batches for metric tracking.
                        train_loss_batch = task_func.roll(net, t_data, "train")
                        train_objective_loss += float(train_loss_batch.item()) * num

                    pbar.set_postfix({"loss": f"{loss.item():.4f}"})

                dataset_loss = test_loss / max(1, total)
                if config.log_loss:
                    dataset_loss = np.log(dataset_loss + 1e-4)
                all_loss += dataset_loss * config.mod_w[i_tloader]
                if use_train_objective_on_val:
                    dataset_train_objective_loss = train_objective_loss / max(1, total)
                    all_train_objective_loss += (
                        dataset_train_objective_loss * config.mod_w[i_tloader]
                    )
            avg_testloss = all_loss / sum(config.mod_w)
            avg_train_objective_loss = (
                all_train_objective_loss / sum(config.mod_w)
                if use_train_objective_on_val
                else None
            )
    finally:
        task_func.testing = prev_testing
        if train_phase_snapshot is not None:
            for attr_name, snap in train_phase_snapshot.items():
                try:
                    curr = getattr(task_func, attr_name, None)
                    if isinstance(curr, dict):
                        curr["train"] = snap
                except Exception:
                    pass

    eval_time = time.time() - start
    # Calculate inference time per batch - EXACTLY matching POCO
    # POCO's formula: eval_time * 1000 / len(dataset) * batch_size
    # This calculates: (total_time_ms) / (dataset_size / batch_size) = time_per_batch_ms
    # EXACTLY matching POCO's implementation
    global _inference_time_printed
    try:
        dataset_size = len(test_data.data_loaders[0].dataset)
        if dataset_size > 0:
            avg_time_per_batch_ms = eval_time * 1000 / dataset_size * config.batch_size
            if not _inference_time_printed:
                logging.info(
                    "Avg inference time per batch: {:.1f} ms".format(
                        avg_time_per_batch_ms
                    )
                )
                _inference_time_printed = True
    except (AttributeError, IndexError, ZeroDivisionError) as e:
        # Fallback: try to calculate from actual batches processed
        try:
            # Count batches by iterating (this is slower but more accurate)
            test_data.reset()
            batch_count = 0
            for i_tloader, test_iter in enumerate(test_data.data_iters):
                while True:
                    try:
                        _ = next(test_iter)
                        batch_count += 1
                    except StopIteration:
                        break
            if batch_count > 0:
                avg_time_per_batch_ms = (eval_time * 1000) / batch_count
                if not _inference_time_printed:
                    logging.info(
                        "Avg inference time per batch: {:.1f} ms".format(
                            avg_time_per_batch_ms
                        )
                    )
                    _inference_time_printed = True
        except Exception:
            pass  # If all else fails, skip the logging

    logger.log_tabular("TestLoss", avg_testloss)
    if use_train_objective_on_val and avg_train_objective_loss is not None:
        logger.log_tabular("ValLoss", avg_train_objective_loss)
        logging.info(
            "[val_metrics][batch=%s] val_loss=%.6f",
            i_b,
            float(avg_train_objective_loss),
        )
        print(
            f"[val_progress] val_loss: {float(avg_train_objective_loss):.6f}",
            flush=True,
        )

    # Log test loss to wandb
    if WANDB_AVAILABLE and wandb.run is not None:
        phase_label = "test" if testing else phase
        wandb_metrics = {
            f"{phase_label}/loss": avg_testloss,
            f"{phase_label}/batch": i_b,
        }
        if use_train_objective_on_val and avg_train_objective_loss is not None:
            wandb_metrics[f"{phase_label}/val_loss"] = float(
                avg_train_objective_loss
            )
        wandb.log(wandb_metrics, step=i_b)
    testloss_list.append(avg_testloss)

    # Optional dual-eval pass on unfiltered windows (dataloader-level).
    # Reports category-1 metrics: all windows + all channels.
    if use_prism_eval_features and extra_eval_data is not None and phase in ("val", "test"):
        task_func_aux = task_init(
            config,
            extra_eval_data.input_sizes,
            extra_eval_data.actual_session_ids,
        )
        task_func_aux.mse_baseline["val"] = expand_baselines_for_transfer(
            config, extra_eval_data.get_baselines()
        )
        prev_testing_aux = getattr(task_func_aux, "testing", False)
        task_func_aux.testing = testing
        try:
            with torch.no_grad():
                extra_eval_data.reset()
                for i_tloader, test_iter in enumerate(extra_eval_data.data_iters):
                    pbar2 = tqdm(
                        test_iter,
                        desc=f"Eval {phase} unfiltered [loader {i_tloader}]",
                    )
                    for t_data in pbar2:
                        t_data = get_full_input(
                            t_data, i_tloader, config, extra_eval_data.input_sizes
                        )
                        _ = task_func_aux.roll(net, t_data, phase)

            pred_len = (
                task_func_aux.pred_step
                if task_func_aux.pred_step > 0
                else task_func_aux.seq_len
            )
            ph = "va" if phase == "val" else ("te" if phase == "test" else phase)
            for dataset, session_ids in task_func_aux.session_ids.items():
                if not str(dataset).startswith("mice"):
                    continue
                sum_pred_num_all = 0.0
                sum_mse_all = 0.0
                sum_mae_all = 0.0
                for idx in session_ids:
                    sum_pred_num_all += (
                        float(task_func_aux.pred_num_all[phase][idx].sum())
                        * float(pred_len)
                    )
                    sum_mse_all += float(task_func_aux.sum_mse_all[phase][idx].sum())
                    sum_mae_all += float(task_func_aux.sum_mae_all[phase][idx].sum())
                logger.log_tabular(
                    f"{ph}_mse_unf_all",
                    (sum_mse_all / sum_pred_num_all)
                    if sum_pred_num_all > 0
                    else float("nan"),
                )
                logger.log_tabular(
                    f"{ph}_mae_unf_all",
                    (sum_mae_all / sum_pred_num_all)
                    if sum_pred_num_all > 0
                    else float("nan"),
                )
        finally:
            task_func_aux.testing = prev_testing_aux

    dataset_list = (
        list(config.dataset) if isinstance(config.dataset, (list, tuple)) else [config.dataset]
    )
    use_mice_checkpoint_policy = use_prism_eval_features and any(str(name).startswith("mice") for name in dataset_list)

    # Save only one best checkpoint file (net_best.pth), chosen by val_metric below.
    best = bool(testing)
    if use_mice_checkpoint_policy:
        best = apply_val_checkpoint_policy(
            config=config,
            task_func=task_func,
            phase=phase,
            testing=testing,
            i_b=i_b,
            avg_train_objective_loss=avg_train_objective_loss,
            net=net,
            logger=logger,
            best=best,
            state_dict_with_identity_fn=_state_dict_with_identity,
            full_checkpoint_state_fn=lambda model: _build_resume_state(
                net=model,
                optimizer=optimizer,
                scheduler=scheduler,
                i_b=i_b,
                epoch=epoch,
                step_in_epoch=step_in_epoch,
                config=config,
            ),
        )
    else:
        if not testing:
            best = avg_testloss <= min(testloss_list)
            if best:
                torch.save(_state_dict_with_identity(net), osp.join(config.save_path, "net_best.pth"))
        if call_after_testing_callback:
            task_func.after_testing_callback(
                logger=logger,
                save_path=config.save_path,
                is_best=best,
                batch_num=i_b,
                testing=testing,
            )
    if WANDB_AVAILABLE and wandb.run is not None and phase in ["val", "test"]:
        try:
            log_eval_metrics_to_wandb(
                config=config,
                task_func=task_func,
                phase=phase,
                testing=testing,
                i_b=i_b,
                wandb_module=wandb,
                data_dir=DATA_DIR,
                mice_processed_dir=MICE_PROCESSED_DIR,
            )
        except Exception:
            logging.exception("wandb eval metric logging failed; continuing evaluation.")


# Define get_full_input and evaluate_performance functions directly here
def get_full_input(batch, dataset_idx, config: NeuralPredictionConfig, input_sizes):
    """
    Use the input list for one dataset to create the full input list for all datasets.
    """
    run_group = str(getattr(config, "run_group", "") or "").lower()
    is_finetune = bool(getattr(config, "finetuning", False)) or (run_group in {"finetune", "transfer"})
    effective_input_sizes = getattr(config, "transfer_input_sizes", input_sizes) if is_finetune else input_sizes
    # prepare an empty list
    input_size_list = list(itertools.chain(*effective_input_sizes))
    n_sessions = [len(input_size) for input_size in effective_input_sizes]
    dataset_start_idx = [sum(n_sessions[:i]) for i in range(len(n_sessions) + 1)]
    transfer_session_offset = (
        int(getattr(config, "transfer_session_offset", 0))
        if getattr(config, "cross_dataset_identity_transfer", False) and dataset_idx == 0
        else 0
    )

    batch_input, batch_target, batch_info = batch

    input_list = []
    target_list = []
    info_list = []

    for i, size in enumerate(input_size_list):
        if (
            i >= dataset_start_idx[dataset_idx]
            and i < dataset_start_idx[dataset_idx + 1]
        ):
            idx = i - dataset_start_idx[dataset_idx]
            if idx < transfer_session_offset:
                input_list.append(
                    torch.zeros(config.seq_length - config.pred_length, 0, size)
                )
                target_list.append(torch.zeros(config.seq_length - 1, 0, size))
                info_list.append({"session_idx": i})
            else:
                actual_idx = idx - transfer_session_offset
                input_list.append(batch_input[actual_idx])
                target_list.append(batch_target[actual_idx])
                # Promote local session_idx to global so session_to_label lookup
                # in TaskFunction succeeds when mice is not the first dataset.
                info_item = dict(batch_info[actual_idx])
                info_item["session_idx"] = i
                info_list.append(info_item)
        else:
            input_list.append(
                torch.zeros(config.seq_length - config.pred_length, 0, size)
            )
            target_list.append(torch.zeros(config.seq_length - 1, 0, size))
            placeholder_session_idx = (
                0
                if getattr(config, "cross_dataset_identity_transfer", False)
                and dataset_idx == 0
                else i
            )
            info_list.append(
                {
                    "session_idx": placeholder_session_idx,
                }
            )

    return input_list, target_list, info_list


def _format_ckpt_suffix(config) -> str:
    suffix = getattr(config, "ckpt_suffix", None)
    if not suffix:
        return ""
    return f"_{suffix}"



def train_scryer_fm(config: PRISMFMConfig, dataset_name: str | list = "celegans"):
    """
    Train Scryer FM model - EXACTLY matching POCO's model_train structure

    Args:
        config: PRISMFMConfig configuration object
        dataset_name: Dataset name (e.g., 'celegans', 'zebrafish_pc', etc.)
    """
    # Import POCO-style constants

    total_train_time = 0.0
    start_time = time.time()

    # Set random seed - EXACTLY matching POCO
    seed = getattr(config, "seed", 0)  # Get seed from config, default to 0
    np.random.seed(NP_SEED + seed)
    torch.manual_seed(TCH_SEED + seed)
    random.seed(seed)
    # set the torch hub directory
    torch.hub.set_dir(osp.join(DATA_DIR, "torch_hub"))
    train_start_time = datetime.now()

    # Configure logging - EXACTLY matching POCO
    logging.basicConfig(level=LOG_LEVEL)
    if _is_main_process():
        print(sys.executable, torch.__version__, torch.__file__)

    if USE_CUDA:
        logging.info("training with GPU")

    # Create POCO config to reuse data loaders and task functions
    if isinstance(dataset_name, (list, tuple)):
        dataset_names = list(dataset_name)
        dataset_display_name = "_".join(dataset_names)
        scryer_config = create_scryer_config_from_scryer_config_multi(
            config, dataset_names
        )
    else:
        dataset_names = [dataset_name]
        dataset_display_name = dataset_name
        scryer_config = create_scryer_config_from_scryer_config(config, dataset_name)

    if not getattr(scryer_config, "save_path", None):
        run_name = getattr(scryer_config, "experiment_name", None) or dataset_display_name
        scryer_config.save_path = build_scryer_run_dir(
            cfg=scryer_config,
            dataset_name=dataset_display_name,
            run_name=run_name,
        )

    # Set task type and training parameters (NeuralPrediction requires)
    scryer_config.task_type = "neural_prediction"
    scryer_config.loss_mode = "prediction"  # Use prediction mode
    scryer_config.grad_clip = 5.0  # Gradient clipping
    scryer_config.log_loss = False  # Don't use log loss

    # Set model_type for model_init (matching POCO)
    scryer_config.model_type = getattr(config, "model_type", "PRISMFM")
    scryer_config.prism_core = getattr(config, "prism_core", None)

    # Set optimizer and scheduler configs (matching POCO)
    scryer_config.optimizer_type = getattr(config, "optimizer_type", "AdamW")
    scryer_config.lr = getattr(
        config, "lr", 3e-4
    )  # Ensure lr is set (matching POCO default)
    scryer_config.wdecay = getattr(config, "weight_decay", 1e-4)
    scryer_config.use_lr_scheduler = getattr(config, "use_lr_scheduler", False)
    scryer_config.scheduler_type = getattr(config, "scheduler_type", "CosineAnnealing")
    scryer_config.lr_SGD = getattr(config, "lr_SGD", 0.01)  # For SGD optimizer
    scryer_config.seed = getattr(config, "seed", 0)

    # Set training control parameters (matching POCO)
    scryer_config.num_ep = getattr(
        config, "num_ep", 100000
    )  # Max epochs (POCO default)
    scryer_config.max_batch = getattr(config, "max_batch", None)  # Max batches
    scryer_config.log_every = getattr(
        config, "log_every", 100
    )  # Log every N batches (from config or default)
    scryer_config.save_every = getattr(
        config, "save_every", 50000
    )  # Save every N batches (from config or default)

    # initialize logger - EXACTLY matching POCO
    logger = Logger(
        output_dir=scryer_config.save_path,
        exp_name=scryer_config.experiment_name,
        sig_digits=6,
    )

    # initialize dataset - EXACTLY matching POCO
    if not torch.cuda.is_available():
        scryer_config.pin_memory = False
        scryer_config.persistent_workers = False
        # Ensure dataset configs inherit pin_memory/persistent_workers
        if isinstance(getattr(scryer_config, "dataset_config", None), dict):
            for ds_cfg in scryer_config.dataset_config.values():
                setattr(ds_cfg, "pin_memory", False)
                setattr(ds_cfg, "persistent_workers", False)
    train_data = DatasetIters(scryer_config, "train")
    if scryer_config.max_batch is None:
        num_epochs = getattr(config, "num_epochs", None)
        if num_epochs is None:
            scryer_config.max_batch = 10000
        else:
            scryer_config.max_batch = int(num_epochs) * train_data.min_iter_len
    assert scryer_config.perform_val
    test_data = DatasetIters(scryer_config, "val")
    # ===== profile resolution (benchmark / finetune / mice) =====
    run_group = str(getattr(scryer_config, "run_group", getattr(config, "run_group", "benchmark")) or "benchmark").lower()
    model_type_u = str(getattr(scryer_config, "model_type", getattr(config, "model_type", "")) or "").strip().upper()
    baseline_models = {"POCO", "MLP", "NLINEAR", "MULTINLINEAR", "LATENT_PLRNN", "TEXFILTER", "NETFORMER"}

    has_mice_dataset = any(str(n).startswith("mice") for n in dataset_names)

    is_finetune = bool(getattr(scryer_config, "finetuning", False)) or bool(getattr(config, "finetuning", False)) or (run_group in {"finetune", "transfer"})
    is_benchmark = (run_group == "benchmark") and (not is_finetune) and (not has_mice_dataset)
    is_mice = has_mice_dataset


    # ===== MODULE: mice-only (dual eval loaders) =====
    test_data_unfiltered = None
    if has_mice_dataset and bool(getattr(scryer_config, "eval_dual_qc_windows", True)) and bool(
        getattr(scryer_config, "mice_qc_enable", False)
    ):
        try:
            scryer_config_unfiltered = copy.deepcopy(scryer_config)
            scryer_config_unfiltered.mice_qc_enable = False
            if isinstance(getattr(scryer_config_unfiltered, "dataset_config", None), dict):
                for ds_cfg in scryer_config_unfiltered.dataset_config.values():
                    if hasattr(ds_cfg, "mice_qc_enable"):
                        ds_cfg.mice_qc_enable = False
            test_data_unfiltered = DatasetIters(scryer_config_unfiltered, "val")
            logging.info("Enabled dual eval loaders: val filtered + val unfiltered.")
        except Exception as exc:
            logging.warning(f"Failed to build unfiltered val loader: {exc}")
    # ===== MODULE: transfer/finetune only =====
    if is_finetune:
        setup_transfer_inputs(scryer_config, train_data.input_sizes)
        test_baseline_performance = expand_baselines_for_transfer(
            scryer_config, test_data.get_baselines()
        )
    else:
        # benchmark / mice (non-transfer): do NOT expand baselines
        test_baseline_performance = test_data.get_baselines()
    # append dataset summary to train_py_path.txt
    try:
        out_path = osp.join(scryer_config.save_path, "train_py_path.txt")
        with open(out_path, "a") as f:
            f.write("\nDATASET SUMMARY\n")
            f.write(f"train_min_iter_len: {train_data.min_iter_len}\n")
            for idx, loader in enumerate(train_data.data_loaders):
                ds = loader.dataset
                ds_name = type(ds).__name__
                total_windows = len(getattr(ds, "_window_index", []))
                num_sessions = getattr(ds, "num_sessions", None)
                qc_enabled = getattr(ds, "_mice_phase", None) and getattr(
                    ds, "_qc_negative_ratio", None
                )
                f.write(
                    f"train_dataset[{idx}]: {ds_name} windows={total_windows} sessions={num_sessions}\n"
                )
                qc_summary = getattr(ds, "_qc_session_summary", None)
                if qc_summary:
                    f.write("train_qc_session_breakdown:\n")
                    for rec in qc_summary:
                        f.write(
                            f"  session={rec['session']} windows={rec['windows']} pos={rec['pos']} neg={rec['neg']} channels={rec['channels']}\n"
                        )
            f.write(f"val_min_iter_len: {test_data.min_iter_len}\n")
            for idx, loader in enumerate(test_data.data_loaders):
                ds = loader.dataset
                ds_name = type(ds).__name__
                total_windows = len(getattr(ds, "_window_index", []))
                num_sessions = getattr(ds, "num_sessions", None)
                f.write(
                    f"val_dataset[{idx}]: {ds_name} windows={total_windows} sessions={num_sessions}\n"
                )
                qc_summary = getattr(ds, "_qc_session_summary", None)
                if qc_summary:
                    f.write("val_qc_session_breakdown:\n")
                    for rec in qc_summary:
                        f.write(
                            f"  session={rec['session']} windows={rec['windows']} pos={rec['pos']} neg={rec['neg']} channels={rec['channels']}\n"
                        )
    except Exception as exc:
        logging.warning(f"Failed to append dataset summary to train_py_path.txt: {exc}")
    if is_finetune:
        effective_input_sizes = getattr(scryer_config, "transfer_input_sizes", train_data.input_sizes)
    else:
        effective_input_sizes = train_data.input_sizes
    # initialize task - EXACTLY matching POCO
    task_func = task_init(
        scryer_config, effective_input_sizes, train_data.actual_session_ids
    )
    task_func.mse_baseline["val"] = test_baseline_performance
    task_func.mse_baseline["train"] = test_baseline_performance  # safe default
    # initialize model - EXACTLY matching POCO (using model_init)
    if not hasattr(config, "target_mode") or config.target_mode is None:
        config.target_mode = "raw"
    if not hasattr(scryer_config, "target_mode") or scryer_config.target_mode is None:
        scryer_config.target_mode = config.target_mode
    net = model_init(scryer_config, train_data.input_sizes, train_data.unit_types)
    param_count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    logging.info(
        f"✅ Model: {scryer_config.model_type} initialized with {param_count:,} trainable parameters"
    )

    # Initialize wandb if enabled
    if config.use_wandb and WANDB_AVAILABLE and _is_main_process():
        # Generate run name if not provided
        if config.wandb_run_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            config.wandb_run_name = f"scryer_fm_{dataset_display_name}_{timestamp}"

        init_timeout = int(os.getenv("WANDB_INIT_TIMEOUT", "120"))
        wandb.init(
            project=config.wandb_project,
            name=config.wandb_run_name,
            entity=config.wandb_entity,
            settings=wandb.Settings(init_timeout=init_timeout),
            config={
                "dataset": dataset_display_name,
                "model_type": scryer_config.model_type,
                "seq_length": config.seq_length,
                "pred_length": config.pred_length,
                "batch_size": scryer_config.batch_size,
                "d_model": getattr(config, "d_model", 256),
                "lr": scryer_config.lr,
                "max_batch": scryer_config.max_batch,
                "num_components": getattr(config, "num_components", 5),
                "tree_depth": getattr(config, "tree_depth", 2),
                "decomp_kind": getattr(config, "decomp_kind", "haar"),
                # 'total_parameters': param_count,
            },
        )
        logging.info(
            f"✅ Wandb initialized: project={config.wandb_project}, run={config.wandb_run_name}"
        )
    elif config.use_wandb and not WANDB_AVAILABLE and _is_main_process():
        logging.warning(
            "⚠️  Wandb requested but not available. Install with: pip install wandb"
        )

    # initialize optimizer - EXACTLY matching POCO
    if scryer_config.optimizer_type == "Adam":
        optimizer = torch.optim.Adam(
            net.parameters(), lr=scryer_config.lr, weight_decay=scryer_config.wdecay
        )
    elif scryer_config.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=scryer_config.lr,
            weight_decay=scryer_config.wdecay,
            amsgrad=True,
        )
    elif scryer_config.optimizer_type == "SGD":
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=scryer_config.lr_SGD,
            momentum=0.9,
            weight_decay=scryer_config.wdecay,
        )
    else:
        raise NotImplementedError("optimizer not implemented")

    # initialize Learning rate scheduler - EXACTLY matching POCO
    scheduler = None
    if scryer_config.use_lr_scheduler:
        if scryer_config.scheduler_type == "ExponentialLR":
            scheduler = lrs.ExponentialLR(optimizer, gamma=0.1)
        elif scryer_config.scheduler_type == "StepLR":
            scheduler = lrs.StepLR(optimizer, 1.0, gamma=0.1)
        elif scryer_config.scheduler_type == "CosineAnnealing":
            scheduler = lrs.CosineAnnealingLR(
                optimizer,
                T_max=scryer_config.max_batch // scryer_config.log_every + 1,
                eta_min=scryer_config.lr / 20,
            )
        else:
            raise NotImplementedError("scheduler_type must be specified")

    # Training loop - EXACTLY matching POCO's structure
    resume_path = getattr(scryer_config, "resume_path", None)
    i_b = 0
    start_epoch = 0
    resume_step_in_epoch = 0
    if resume_path:
        i_b, start_epoch, resume_step_in_epoch = _restore_resume_state(
            resume_path=resume_path,
            net=net,
            optimizer=optimizer,
            scheduler=scheduler,
            config=scryer_config,
        )
        logging.info(
            "Resumed training from %s | batch=%s epoch=%s step_in_epoch=%s",
            resume_path,
            i_b,
            start_epoch,
            resume_step_in_epoch,
        )
    i_log = 0
    testloss_list = []
    break_flag = False
    train_loss = 0.0
    eval_every = int(getattr(scryer_config, "eval_every", 200))
    last_eval_loss = None
    last_regular_ckpt_batch = None

    # Use eval_every as the sole cadence control for both eval and logging.
    scryer_config.log_every = eval_every

    for epoch in range(start_epoch, scryer_config.num_ep):
        train_data.reset()
        pbar = tqdm(
            range(train_data.min_iter_len),
            desc=f"Train epoch {epoch}",
            leave=False,
        )

        for step_ in pbar:
            if epoch == start_epoch and step_ < resume_step_in_epoch:
                for train_iter in train_data.data_iters:
                    try:
                        _ = next(train_iter)
                    except StopIteration:
                        break
                continue
            net.train()
            resample_every = getattr(scryer_config, "mice_qc_resample_every", None)
            if resample_every and (i_b + 1) % int(resample_every) == 0:
                for loader in train_data.data_loaders:
                    ds = getattr(loader, "dataset", None)
                    if ds is not None and hasattr(ds, "resample_qc_negatives"):
                        ds.resample_qc_negatives()
            # Optional periodic checkpoint (disabled by default; keep only net_best.pth).
            if (
                getattr(scryer_config, "save_regular_ckpt", False)
                and (i_b + 1) % scryer_config.save_every == 0
            ):
                curr_batch = i_b + 1
                prev_batch_str = (
                    "none"
                    if last_regular_ckpt_batch is None
                    else str(last_regular_ckpt_batch)
                )
                torch.save(
                    _state_dict_with_identity(net),
                    osp.join(scryer_config.save_path, "net.pth"),
                )
                logging.info(
                    "[ckpt] net.pth overwrite: batch %s -> %s",
                    prev_batch_str,
                    curr_batch,
                )
                last_regular_ckpt_batch = curr_batch

            loss = 0.0
            optimizer.zero_grad()
            for i_loader, train_iter in enumerate(train_data.data_iters):
                mod_weight = scryer_config.mod_w[i_loader]
                data = next(train_iter)
                data = get_full_input(
                    data, i_loader, scryer_config, train_data.input_sizes
                )
                dataset_loss = task_func.roll(net, data, "train")
                if scryer_config.log_loss:
                    dataset_loss = np.log(dataset_loss + 1e-4)
                loss += dataset_loss * mod_weight

            loss.backward()

            # Log training loss to wandb
            if (
                WANDB_AVAILABLE
                and wandb.run is not None
                and _is_main_process()
                and (i_b + 1) % scryer_config.log_every == 0
            ):
                wandb.log(
                    {
                        "train/loss": loss.item(),
                        "train/batch": i_b + 1,
                        "train/epoch": epoch,
                        "train/learning_rate": optimizer.param_groups[0]["lr"],
                    },
                    step=i_b,
                )

            # gradient clipping - EXACTLY matching POCO
            if scryer_config.grad_clip is not None:
                grad_clipping(net, scryer_config.grad_clip)

            optimizer.step()
            train_loss += loss.item()
            if i_b % 10 == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            # log/eval together on eval cadence
            if (i_b + 1) % eval_every == 0 and _is_main_process():
                logger.log_tabular("Epoch", epoch)
                logger.log_tabular("BatchNum", i_b + 1)
                logger.log_tabular(
                    "DataNum",
                    (i_b + 1) * scryer_config.batch_size * train_data.num_datasets,
                )
                logger.log_tabular("TrainLoss", train_loss / scryer_config.log_every)

                evaluate_performance(
                    net,
                    scryer_config,
                    test_data,
                    task_func,
                    logger,
                    testloss_list,
                    i_b + 1,
                    train_loss / scryer_config.log_every,
                    extra_eval_data=test_data_unfiltered,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    step_in_epoch=step_,
                )
                last_eval_loss = testloss_list[-1] if testloss_list else None
                i_log += 1
                logger.dump_tabular()
                train_loss = 0

                if scryer_config.use_lr_scheduler:
                    scheduler.step()

            i_b += 1
            if i_b >= scryer_config.max_batch:
                break_flag = True
                break

        if break_flag:
            break

    total_train_time += time.time() - start_time
    logging.info("Total training time: {:.2f} mins".format(total_train_time / 60))

    dataset_list_for_analysis = (
        config.dataset if isinstance(config.dataset, (list, tuple)) else [config.dataset]
    )
    has_mice_dataset_for_analysis = any(
        str(name).startswith("mice") for name in dataset_list_for_analysis
    )
    if trace_enabled() and _is_main_process():
        logging.info(
            "[TRACE][post-hooks] after_training_callback gate: datasets=%s has_mice_dataset_for_analysis=%s",
            dataset_list_for_analysis,
            has_mice_dataset_for_analysis,
        )
    if _is_main_process() and has_mice_dataset_for_analysis:
        task_func.after_training_callback(scryer_config, net)
        log_complete(scryer_config.save_path, train_start_time)

    if config.perform_test and _is_main_process():
        if (
            isinstance(scryer_config.dataset_label, (list, tuple))
            and len(scryer_config.dataset_label) > 1
        ):
            for dataset_label in scryer_config.dataset_label:
                test_config = copy.deepcopy(scryer_config)
                test_config.test_dataset_label = dataset_label
                test_config.test_output_fname = f"test_{dataset_label}.csv"
                model_eval(test_config)
        else:
            model_eval(scryer_config)

        # should_run_post_viz = (
        #     not bool(getattr(scryer_config, "skip_viz", True))
        #     and has_mice_dataset_for_analysis
        # )
        # if _trace_enabled():
        #     logging.info(
        #         "[TRACE][post-hooks] post-test viz gate: perform_test=%s skip_viz=%s has_mice_dataset_for_analysis=%s save_path=%s",
        #         bool(config.perform_test),
        #         bool(getattr(scryer_config, "skip_viz", True)),
        #         has_mice_dataset_for_analysis,
        #         getattr(scryer_config, "save_path", ""),
        #     )
        # if should_run_post_viz:
        #     logging.info(
        #         "Starting explicit post-test embedding visualization because skip_viz=False and dataset is mice."
        #     )
        #     save_path = scryer_config.save_path

        #     # 1. Locate the best checkpoint
        #     checkpoint = os.path.join(save_path, "net_best_mice.pth")
        #     if not os.path.exists(checkpoint):
        #         checkpoint = os.path.join(save_path, "net_best.pth")

        #     if os.path.exists(checkpoint):
        #         # Use ROOT_DIR from config_global for consistency, but ensure no double 'src'
        #         # If ROOT_DIR already ends with 'src', don't add it again
        #         if ROOT_DIR.endswith("src"):
        #             base_src = ROOT_DIR
        #             real_root = os.path.dirname(ROOT_DIR)
        #         else:
        #             base_src = os.path.join(ROOT_DIR, "src")
        #             real_root = ROOT_DIR

        #         processed_dir = os.path.join(
        #             real_root, "temp", "data", "processed_mice"
        #         )
        #         mice_csv = os.path.join(
        #             real_root, "temp", "data", "raw_mice", "SCAPOYO - All OPHYS.csv"
        #         )

        #         # 2. Run fixed creline identity visualization
        #         cmd_plot = [
        #             sys.executable,
        #             "-m",
        #             "src.configs.cli_scryer",
        #             "plot",
        #             "embeddings",
        #             "--run_dir",
        #             save_path,
        #             "--checkpoint",
        #             checkpoint,
        #             "--out_dir",
        #             save_path,
        #             "--prefix",
        #             "test_analysis_creline",
        #             "--drop_pad_unit",
        #             "--mice_processed_dir",
        #             processed_dir,
        #             "--mice_csv",
        #             mice_csv,
        #         ]
        #         try:
        #             logging.info(f"Running Visualization: {' '.join(cmd_plot)}")
        #             result = subprocess.run(
        #                 cmd_plot, check=False, capture_output=True, text=True
        #             )
        #             if result.returncode != 0:
        #                 logging.error(
        #                     f"Visualization failed (code {result.returncode}):\n{result.stderr}"
        #                 )
        #             else:
        #                 logging.info("Visualization completed successfully.")
        #         except Exception as e:
        #             logging.error(f"Visualization exception: {e}")

        #     else:
        #         logging.warning(
        #             f"Embedding analysis skipped: Checkpoint not found at {checkpoint}"
        #         )

    if dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        except Exception:
            pass
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def model_eval(config: SupervisedLearningBaseConfig):
    np.random.seed(NP_SEED)
    torch.manual_seed(TCH_SEED)
    random.seed(config.seed)

    dataset_list = (
        config.dataset if isinstance(config.dataset, (list, tuple)) else [config.dataset]
    )
    has_mice_dataset = any(str(name).startswith("mice") for name in dataset_list)
    run_group = str(getattr(config, "run_group", "") or "").lower()
    is_finetune = bool(getattr(config, "finetuning", False)) or (run_group in {"finetune", "transfer"})

    test_dataset_label = getattr(config, "test_dataset_label", None)
    if test_dataset_label is not None and isinstance(
        getattr(config, "dataset_label", None), (list, tuple)
    ):
        config.mod_w = [
            1.0 if label == test_dataset_label else 0.0
            for label in config.dataset_label
        ]

    test_data = DatasetIters(config, "test")
    test_data_unfiltered = None
    if has_mice_dataset and bool(getattr(config, "eval_dual_qc_windows", True)) and bool(
        getattr(config, "mice_qc_enable", False)
    ):
        try:
            test_config_unfiltered = copy.deepcopy(config)
            test_config_unfiltered.mice_qc_enable = False
            if isinstance(getattr(test_config_unfiltered, "dataset_config", None), dict):
                for ds_cfg in test_config_unfiltered.dataset_config.values():
                    if hasattr(ds_cfg, "mice_qc_enable"):
                        ds_cfg.mice_qc_enable = False
            test_data_unfiltered = DatasetIters(test_config_unfiltered, "test")
            logging.info("Enabled dual eval loaders: test filtered + test unfiltered.")
        except Exception as exc:
            logging.warning(f"Failed to build unfiltered test loader: {exc}")
    if is_finetune:
        setup_transfer_inputs(config, test_data.input_sizes)
        effective_input_sizes = getattr(config, "transfer_input_sizes", test_data.input_sizes)
    else:
        # benchmark: do NOT touch transfer_* fields
        effective_input_sizes = test_data.input_sizes

    task_func: TaskFunction = task_init(
        config, effective_input_sizes, test_data.actual_session_ids
    )
    # If eval_session_ids is set for mice, map global ids -> local indices
    dataset_labels = list(getattr(config, "dataset_label", []))
    if has_mice_dataset and isinstance(getattr(config, "dataset_config", None), dict):
        for dataset_name, label in zip(dataset_list, dataset_labels):
            if dataset_name != "mice":
                continue
            cfg = config.dataset_config.get(label)
            if cfg is None:
                continue
            eval_ids = getattr(cfg, "eval_session_ids", None)
            split_path = getattr(cfg, "split_config_path", None)
            split_name = getattr(cfg, "split_name", None)
            if not eval_ids or not split_path or not split_name:
                continue

            with open(split_path, "r") as f:
                full_config = yaml.safe_load(f)
            experiment = full_config["experiments"][split_name]
            split_ids = experiment.get("test", experiment.get("eval"))
            if split_ids is None:
                continue
            split_ids = set(split_ids)

            data_dir = MICE_PROCESSED_DIR
            if getattr(cfg, "filter_type", "none") != "none":
                data_dir = f"{data_dir}_{cfg.filter_type}"
            session_files = sorted(
                [name for name in os.listdir(data_dir) if name.endswith(".npz")]
            )
            loaded_global_ids = [
                idx for idx, _name in enumerate(session_files) if idx in split_ids
            ]
            eval_set = set(eval_ids)
            local_indices = [
                i for i, gid in enumerate(loaded_global_ids) if gid in eval_set
            ]
            if local_indices:
                task_func.session_ids[label] = local_indices
                logging.info(
                    f"Eval aggregation restricted to {len(local_indices)} mice sessions for '{label}'."
                )
            else:
                logging.warning(
                    f"Eval session filter for '{label}' produced 0 local indices; using full split."
                )
    if test_dataset_label is not None:
        if test_dataset_label not in task_func.session_ids:
            raise ValueError(
                f"test_dataset_label {test_dataset_label} not in session_ids"
            )
        task_func.session_ids = {
            test_dataset_label: task_func.session_ids[test_dataset_label]
        }
    if is_finetune:
        expanded_baselines = expand_baselines_for_transfer(config, test_data.get_baselines())
    else:
        expanded_baselines = test_data.get_baselines()    
    task_func.mse_baseline["val"] = expanded_baselines
    task_func.mse_baseline["train"] = expanded_baselines
    task_func.mse_baseline["test"] = expanded_baselines
    net = model_init(config, test_data.input_sizes, test_data.unit_types)
    ckpt_suffix = _format_ckpt_suffix(config)
    checkpoint_name = f"net_best{ckpt_suffix}.pth"
    test_dataset_label = getattr(config, "test_dataset_label", None)

    # Priority search for checkpoint
    candidates = []
    if test_dataset_label:
        candidates.append(f"net_best_{test_dataset_label}{ckpt_suffix}.pth")
    candidates.append(f"net_best{ckpt_suffix}.pth")

    found_ckpt = False
    for cand in candidates:
        if osp.exists(osp.join(config.save_path, cand)):
            checkpoint_name = cand
            found_ckpt = True
            break

    if not found_ckpt:
        raise FileNotFoundError(
            f"Could not find best checkpoint in {config.save_path}. Tried: {candidates}"
        )

    checkpoint_path = osp.join(config.save_path, checkpoint_name)
    try:
        ckpt_size = osp.getsize(checkpoint_path)
        ckpt_mtime = datetime.fromtimestamp(osp.getmtime(checkpoint_path))
        ckpt_meta = f"size={ckpt_size} mtime={ckpt_mtime}"
    except Exception:
        ckpt_meta = "size/mtime=unknown"
    logging.info(
        f"Loading checkpoint for test: {checkpoint_path} (test_dataset_label={test_dataset_label}, {ckpt_meta})"
    )
    state = torch.load(checkpoint_path, weights_only=True)
    state.pop("shared_model.backbone.tree._last_identity_emb", None)
    net.load_state_dict(state, strict=True)

    output_fname = getattr(config, "test_output_fname", "test.csv")
    logger = Logger(
        output_dir=config.save_path,
        output_fname=output_fname,
        exp_name=config.experiment_name,
        sig_digits=6,
    )
    evaluate_performance(
        net,
        config,
        test_data,
        task_func,
        logger,
        phase="test",
        testing=True,
        extra_eval_data=test_data_unfiltered,
    )
    logger.dump_tabular()


def train_prism_fm(config: PRISMFMConfig, dataset_name: str | list = "celegans"):
    return train_scryer_fm(config, dataset_name=dataset_name)




if __name__ == "__main__":
    from src.configs.cli_scryer import main as cli_main

    cli_main()
