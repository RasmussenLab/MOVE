__all__ = ["set_global_seed"]

import os
import random
from typing import Optional

import numpy as np
import torch


def set_global_seed(seed: Optional[int]) -> None:
    """Seed the random number generators.

    Args:
        seed: Seed for global random state.
    """
    if seed is None:
        return
    random.seed(seed)  #
    np.random.seed(seed)  #
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)  #
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
