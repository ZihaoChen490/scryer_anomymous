"""
PRISM FM utility functions
Copied from POCO and made independent
"""

import torch


def data_batch_to_device(data_b, device=None):
    """
    Move data batch to specified device
    
    Args:
        data_b: Data batch, can be Tensor, list or tuple
        device: Target device, if None then use data_b's device
    
    Returns:
        Data moved to device
    """
    if device is None:
        # If tensor, use its device; otherwise process recursively
        if isinstance(data_b, torch.Tensor):
            return data_b
        elif isinstance(data_b, (tuple, list)):
            return [data_batch_to_device(data, device) for data in data_b]
        else:
            raise NotImplementedError("input type not recognized")
    
    if isinstance(data_b, torch.Tensor):
        return data_b.to(device)
    elif isinstance(data_b, (tuple, list)):
        return [data_batch_to_device(data, device) for data in data_b]
    else:
        raise NotImplementedError("input type not recognized")

