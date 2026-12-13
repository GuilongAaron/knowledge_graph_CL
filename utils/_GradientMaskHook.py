import torch


class GradientMaskHook:
    """
    Mask partial gradients.
    """

    def __init__(self, old_in, old_out):
        self.old_in = old_in
        self.old_out = old_out

    def weight_hook(self, grad):
        grad = grad.clone()
        grad[: self.old_in, : self.old_out] = 0
        return grad

    def bias_hook(self, grad):
        grad = grad.clone()
        grad[: self.old_in] = 0
        return

    def register(self, linear):
        """_summary_

        Args:
            linear (_type_): nn.linear
        """
        linear.weight.register_hook(self.weight_hook)
        linear.bias.register_hook(self.bias_hook)
