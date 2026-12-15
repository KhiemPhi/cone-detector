import random

import numpy as np
import torch

DEVICE = 'cuda'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def amp(enabled=True):
    return torch.autocast('cuda', dtype=torch.bfloat16, enabled=enabled)
