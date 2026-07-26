import os
import os.path as osp
import torch
import logging

from torch.utils.data import DataLoader, Subset

from src.configs.configs import BaseConfig, NeuralPredictionConfig, DatasetConfig
from src.data import datasets
from src.configs.configs import ROOT_DIR

class DatasetIters(object):

    def __init__(self, config: NeuralPredictionConfig, phase: str):
        """
        Initialize a list of data loaders, compatible with multi-dataset/multi-task training.
        if only one dataset is specified, return a list containing one data loader
        """
        if type(config.dataset) is list or type(config.dataset) is tuple:
            dataset_list = config.dataset
        elif type(config.dataset) is str:
            dataset_list = [config.dataset]
        else:
            raise NotImplementedError('Dataset config not recognized')

        self.num_datasets = len(dataset_list)
        self.phase = phase
        assert len(config.mod_w) == self.num_datasets, 'mod_w and dataset len must match'

        self.data_iters = []
        self.iter_lens = []
        self.min_iter_len = None

        self.data_loaders = []
        self.input_sizes = []
        self.unit_types = []
        self.actual_session_ids = []

        for dataset, label in zip(dataset_list, config.dataset_label):
            data_loader, input_size, unit_type, actual_ids = init_single_dataset(
                dataset, phase, config.dataset_config[label]
            )
            self.data_loaders.append(data_loader)
            self.input_sizes.append(input_size)
            self.unit_types.append(unit_type)
            self.actual_session_ids.append(actual_ids)

        self.reset()

    def reset(self):
        # recreate iterator for each of the dataset
        self.data_iters = []
        self.iter_lens = []
        for data_l in self.data_loaders:
            data_iter = iter(data_l)
            self.data_iters.append(data_iter)
            self.iter_lens.append(len(data_iter))
        self.min_iter_len = min(self.iter_lens)

    def get_baselines(self, key='session_copy_mse'):
        assert self.phase != 'train', 'Baselines are only computed for test and val'
        all_baselines = []
        for loader in self.data_loaders:
            all_baselines.extend(loader.dataset.baseline[key])
        return all_baselines

def init_single_dataset(dataset_name: str, phase: str, config: DatasetConfig):
    collate_f = None
    train_flag = phase == 'train'
    input_size = None

    if dataset_name == 'zebrafish':
        dataset = datasets.Zebrafish(config, phase=phase)
    elif dataset_name == 'zebrafishahrens':
        if getattr(config, "event_enriched", False):
            dataset = datasets.ZebrafishAhrensEvent(config, phase=phase)
        else:
            dataset = datasets.ZebrafishAhrens(config, phase=phase)
    elif dataset_name == 'simulation':
        dataset = datasets.Simulation(config, phase=phase)
    elif dataset_name == 'celegans':
        dataset = datasets.Celegans(config, phase=phase)
    elif dataset_name == 'celegansflavell':
        dataset = datasets.CelegansFlavell(config, phase=phase)
    elif dataset_name == 'mice':
        dataset = datasets.Mice(config, phase=phase)
    else:
        raise NotImplementedError('Dataset not implemented')

    print(
        f"[DatasetConfig] {dataset_name} ({phase}) | mice_stride={config.mice_window_stride} "
        f"test_stride={config.test_set_window_stride} QC={config.mice_qc_enable}"
    )

    collate_f = dataset.collate_fn
    input_size = dataset.input_size
    unit_types = dataset.unit_types
    actual_ids = getattr(dataset, "actual_session_ids", list(range(len(input_size))))
    loader_kwargs = dict(
        dataset=dataset,
        batch_size=config.batch_size,
        shuffle=train_flag or config.shuffle_test,
        num_workers=config.num_workers,
        collate_fn=collate_f,
    )
    if getattr(config, "pin_memory", False):
        loader_kwargs["pin_memory"] = True
    if config.num_workers and getattr(config, "persistent_workers", False):
        loader_kwargs["persistent_workers"] = True
    if config.num_workers and getattr(config, "prefetch_factor", None) is not None:
        loader_kwargs["prefetch_factor"] = config.prefetch_factor
    data_loader = DataLoader(**loader_kwargs)

    return data_loader, input_size, unit_types, actual_ids
