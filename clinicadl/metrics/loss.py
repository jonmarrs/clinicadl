from __future__ import annotations

from typing import Any, Optional

import torch
from monai.metrics import LossMetric as MonaiLossMetric
from torch.nn.modules.loss import _Loss

from clinicadl.losses.config.enum import Reduction


class LossMetric(MonaiLossMetric):
    """
    A wrapper of :py:class:`monai.metrics.LossMetric` to compute
    the loss separately for each image.

    MONAI's LossMetric expects the loss function to return a "batch-first" tensor,
    which is not the case of all losses, even with ``reduction="none"``. For example,
    :py:class:`torch.nn.CrossEntropyLoss` returns a 1D tensor for a classification task,
    and :py:class:`monai.losses.DiceCELoss` a single value for the whole batch.

    Here, the loss function is applied with its own reduction to each image, and the values
    obtained are then averaged or summed, depending on ``reduction``.
    """

    def __init__(self, loss_fn: _Loss, reduction: str | Reduction):
        super().__init__(
            loss_fn=loss_fn, reduction=Reduction(reduction).value, get_not_nans=False
        )

    def _compute_tensor(
        self, y_pred: torch.Tensor, y: Optional[torch.Tensor] = None, **kwargs: Any
    ) -> torch.Tensor:
        """
        Returns a tensor of shape (B, 1), with the loss of each image.
        """
        losses = []
        for i in range(len(y_pred)):
            y_i = None if y is None else y[i : i + 1]
            losses.append(super()._compute_tensor(y_pred[i : i + 1], y_i, **kwargs))

        return torch.cat(losses)

    def aggregate(self) -> torch.Tensor:
        data = self.get_buffer()
        if self.reduction == Reduction.MEAN:
            return data.mean()
        elif self.reduction == Reduction.SUM:
            return data.sum()
