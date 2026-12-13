import torch
import torch.nn as nn


def copy_linear(old_linear, new_linear):
    with torch.no_grad():

        out = old_linear.out_features
        in_ = old_linear.in_features

        new_linear.weight[:out, :in_] = old_linear.weight
        new_linear.bias[:out] = old_linear.bias


class GradientMaskHook:
    """
    Mask partial gradients.
    """

    def __init__(self, old_in, old_out):
        self.old_in = old_in
        self.old_out = old_out

    def weight_hook(self, grad):
        grad = grad.clone()
        # grad[: self.old_out, :] = 0  # old_in can be removed
        grad[: self.old_out, : self.old_in] = 0  # old_in can be removed
        return grad

    def bias_hook(self, grad):
        grad = grad.clone()
        grad[: self.old_out] = 0
        return grad

    def register(self, linear):
        """_summary_

        Args:
            linear (_type_): nn.linear
        """
        linear.weight.register_hook(self.weight_hook)
        linear.bias.register_hook(self.bias_hook)


class ExpandableLinear(nn.Module):
    def __init__(self, old_linear, old_in, old_out, new_in, new_out):
        super().__init__()
        self.linear = nn.Linear(new_in, new_out)
        self.hook = GradientMaskHook(old_in, old_out)
        self.hook.register(self.linear)

    def forward(self, x):
        return self.linear(x)


def set_seed(seed):
    import random
    import numpy as np

    # import torch

    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
