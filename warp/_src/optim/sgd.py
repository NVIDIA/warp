# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import warp as wp
from warp._src.types import type_repr


@wp.kernel
def sgd_step_kernel(
    g: wp.array[Any],
    b: wp.array[Any],
    lr: float,
    momentum: float,
    damping: float,
    weight_decay: float,
    nesterov: int,
    t: int,
    params: wp.array[Any],
):
    i = wp.tid()
    gt = g[i]
    if weight_decay != 0.0:
        gt += weight_decay * params[i]
    if momentum != 0.0:
        bt = b[i]
        if t > 0:
            bt = momentum * bt + (1.0 - damping) * gt
        else:
            bt = gt
        if nesterov == 1:
            gt += momentum * bt
        else:
            gt = bt
        b[i] = bt
    params[i] = params[i] - lr * gt


class SGD:
    """Stochastic Gradient Descent (SGD) optimizer with optional momentum.

    This optimizer implements gradient descent with support for momentum,
    Nesterov accelerated gradient, and weight decay (L2 regularization).

    The interface is similar to `PyTorch's torch.optim.SGD
    <https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html>`_.

    Args:
        params: List of :class:`warp.array` objects to optimize. Can be ``None``
            and set later via :meth:`set_params`.
        lr: Learning rate (step size).
        momentum: Momentum factor for accelerating SGD in relevant directions.
        dampening: Dampening factor applied to the momentum.
        weight_decay: Weight decay coefficient (L2 regularization).
        nesterov: Whether to use Nesterov momentum. Requires ``momentum > 0``
            and ``dampening = 0``.
    """

    def __init__(self, params=None, lr=0.001, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=False):
        self.b = []  # momentum buffer
        self.set_params(params)
        self.lr = lr
        self.momentum = momentum
        self.dampening = dampening
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.t = 0

    def set_params(self, params):
        """Set parameters to optimize and allocate momentum buffers.

        Args:
            params: List of :class:`warp.array` objects to optimize, or ``None``.
        """
        self.params = params
        if params is not None and isinstance(params, list) and len(params) > 0:
            if len(self.b) != len(params):
                self.b = [None] * len(params)
            for i in range(len(params)):
                param = params[i]
                if self.b[i] is None or self.b[i].shape != param.shape or self.b[i].dtype != param.dtype:
                    self.b[i] = wp.zeros_like(param)
                elif self.b[i].device != param.device:
                    self.b[i] = self.b[i].to(param.device)
                # Overload the kernel for each parameter so we can precompile the SGD kernel
                if param is not None:
                    wp.overload(sgd_step_kernel, {"g": param, "b": param, "params": param})

    def reset_internal_state(self):
        """Reset momentum buffers and timestep to zero."""
        for b_i in self.b:
            b_i.zero_()
        self.t = 0

    def step(self, grad):
        """Apply one SGD step using the provided gradients.

        Args:
            grad: List of gradient arrays matching ``params``.
        """
        if self.params is None:
            raise RuntimeError("SGD parameters must be set before calling step(), got None")
        if len(grad) != len(self.params):
            raise ValueError(f"Expected {len(self.params)} gradient arrays, got {len(grad)}")
        for i in range(len(self.params)):
            SGD.step_detail(
                grad[i],
                self.b[i],
                self.lr,
                self.momentum,
                self.dampening,
                self.weight_decay,
                self.nesterov,
                self.t,
                self.params[i],
            )
        self.t = self.t + 1

    @staticmethod
    def step_detail(g, b, lr, momentum, dampening, weight_decay, nesterov, t, params):
        """Apply an SGD update to a single parameter array.

        Args:
            g: Gradient array.
            b: Momentum buffer.
            lr: Learning rate.
            momentum: Momentum factor.
            dampening: Momentum dampening factor.
            weight_decay: Weight decay coefficient.
            nesterov: Whether to use Nesterov momentum.
            t: Current step index.
            params: Parameter array to update in-place.
        """
        if g is None:
            raise ValueError("A gradient array is required")
        if params.dtype != g.dtype:
            raise TypeError(
                f"SGD gradient dtype must match parameter dtype {type_repr(params.dtype)}, got {type_repr(g.dtype)}"
            )
        if params.shape != g.shape:
            raise ValueError(f"SGD gradient shape must match parameter shape {params.shape}, got {g.shape}")
        if params.device != g.device:
            raise ValueError(f"SGD gradient device must match parameter device {params.device}, got {g.device}")
        if b is None and momentum != 0.0:
            raise ValueError("A momentum buffer is required when momentum is nonzero")
        if b is not None:
            if params.dtype != b.dtype:
                raise TypeError(
                    f"SGD momentum buffer dtype must match parameter dtype {type_repr(params.dtype)}, "
                    f"got {type_repr(b.dtype)}"
                )
            if params.shape != b.shape:
                raise ValueError(f"SGD momentum buffer shape must match parameter shape {params.shape}, got {b.shape}")
            if params.device != b.device:
                raise ValueError(
                    f"SGD momentum buffer device must match parameter device {params.device}, got {b.device}"
                )
        kernel_inputs = (g, b, lr, momentum, dampening, weight_decay, int(nesterov), t, params)
        wp.launch(sgd_step_kernel, dim=len(params), inputs=kernel_inputs, device=params.device)
