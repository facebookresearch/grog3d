# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Euler flow sampling with interval classifier-free guidance (TRELLIS.2's sampler).

``x_t`` is a dense tensor (SS) or a `SparseTensor` (Geo); the arithmetic is the same.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from grog3d.config import SIGMA_MIN

Model = Callable[..., Any]


def schedule(params: dict[str, object]) -> list[tuple[float, float]]:
    """The ``(t, t_prev)`` Euler steps from 1 to 0, warped by ``rescale_t``."""
    steps, rescale = int(params["steps"]), float(params["rescale_t"])
    seq = np.linspace(1, 0, steps + 1)
    seq = (rescale * seq / (1 + (rescale - 1) * seq)).tolist()
    return list(zip(seq[:-1], seq[1:]))


def _predict(
    model: Model, x_t: Any, t: float, cond: Any, kwargs: dict[str, Any]
) -> Any:
    t_batch = torch.tensor(
        [1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32
    )
    return model(x_t, t_batch, cond, **kwargs)


def _x0(x_t: Any, t: float, v: Any) -> Any:
    return (1 - SIGMA_MIN) * x_t - (SIGMA_MIN + (1 - SIGMA_MIN) * t) * v


def velocity(
    model: Model,
    x_t: Any,
    t: float,
    params: dict[str, object],
    cond: torch.Tensor,
    neg_cond: torch.Tensor,
    **kwargs: Any,
) -> Any:
    """The guided flow velocity at ``t``: CFG with rescale inside the guidance interval,
    the conditional prediction alone outside it."""
    lo, hi = params["guidance_interval"]
    strength = float(params["guidance_strength"]) if lo <= t <= hi else 1.0
    pos = _predict(model, x_t, t, cond, kwargs)
    if strength == 1:
        return pos
    neg = _predict(model, x_t, t, neg_cond, kwargs)
    pred = strength * pos + (1 - strength) * neg
    rescale = float(params["guidance_rescale"])
    if rescale <= 0:
        return pred
    x0_pos, x0_cfg = _x0(x_t, t, pos), _x0(x_t, t, pred)
    dims = list(range(1, x0_pos.ndim))
    std_pos = x0_pos.std(dim=dims, keepdim=True)
    std_cfg = x0_cfg.std(dim=dims, keepdim=True)
    x0 = rescale * (x0_cfg * (std_pos / std_cfg)) + (1 - rescale) * x0_cfg
    return ((1 - SIGMA_MIN) * x_t - x0) / (SIGMA_MIN + (1 - SIGMA_MIN) * t)


def step(x: Any, v: Any, t: float, t_prev: float) -> Any:
    """One Euler step from ``t`` to ``t_prev`` along velocity ``v``."""
    return x - (t - t_prev) * v


def sample(model: Model, noise: Any, params: dict[str, object], **kwargs: Any) -> Any:
    """Integrate ``noise`` from t = 1 to 0; ``kwargs`` holds ``cond``, ``neg_cond`` and
    the model's other inputs."""
    x = noise
    for t, t_prev in schedule(params):
        x = step(x, velocity(model, x, t, params, **kwargs), t, t_prev)
    return x
