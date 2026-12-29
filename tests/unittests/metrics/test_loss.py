import re

import numpy as np
import pytest
import torch
import torchio as tio
from monai.metrics import LossMetric
from torch.nn import MSELoss

from clinicadl.data.dataloader import Batch as RealBatch
from clinicadl.data.structures import DataPoint
from clinicadl.losses.config import (
    CrossEntropyLossConfig,
    DiceCELossConfig,
    DiceFocalLossConfig,
    DiceLossConfig,
    GeneralizedDiceFocalLossConfig,
    SoftclDiceLossConfig,
)
from clinicadl.metrics.config import LossMetricConfig
from clinicadl.metrics.monai_wrapper import MonaiMetricWrapper


class Batch(list):
    def get_field(self, key: str, **kwargs):
        if "image" in key:
            return torch.stack([data[key].tensor for data in self])
        return torch.Tensor([[data[key]] for data in self])


class Model:
    def get_loss_functions(self):
        return {"loss": MSELoss(reduction="sum")}


class ModelBis:
    def get_loss_functions(self):
        return {"loss": lambda x: x}


MODEL = Model()
MODEL_BIS = ModelBis()


def test_loss_metric():
    config = LossMetricConfig(loss_name="loss_", reduction="mean")
    with pytest.raises(
        ValueError,
        match=(
            re.escape(
                "In LossMetricConfig, loss_name='loss_' but there is no such loss (returned by the 'get_loss_functions' method of you Model). "
                "Losses are: ['loss']"
            )
        ),
    ):
        config.get_object(MODEL)

    config = LossMetricConfig(loss_name="loss")
    assert isinstance(config.get_object(MODEL), MonaiMetricWrapper)
    assert isinstance(config.get_object(MODEL).metric, LossMetric)
    assert config.optimum() == "min"
    batch = Batch(
        [
            DataPoint(
                image=tio.ScalarImage(tensor=torch.ones(1, 2, 2, 2)),
                label=float(i),
                output=float(i + 1),
                output_image=tio.ScalarImage(tensor=torch.ones(1, 2, 2, 2) + 3),
                participant_id=f"sub-{str(i)}",
                session_id=f"ses-{str(i)}",
            )
            for i in range(3)
        ]
    )
    metric: LossMetric = config.get_object(MODEL)
    monai_metric = metric.metric
    assert monai_metric.reduction == "sum"
    assert monai_metric.loss_fn.reduction == "sum"
    out = metric(batch)
    torch.testing.assert_close(out, torch.tensor([1.0, 1.0, 1.0]))
    np.testing.assert_allclose(metric.aggregate(), 3.0)

    config = LossMetricConfig(
        loss_name="loss", label_key="image", pred_key="output_image"
    )
    metric: LossMetric = config.get_object(MODEL)
    out = metric(batch)
    torch.testing.assert_close(out, torch.tensor([9 * 8] * 3, dtype=torch.float32))
    np.testing.assert_allclose(metric.aggregate(), 9 * 8 * 3)

    config = LossMetricConfig(loss_name="loss", reduction="mean", label_key=None)
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "The loss 'loss' (returned by the 'get_loss_functions' method of you Model) "
            "doesn't have a 'reduction' attribute, so ClinicaDL can't compute the validation loss at the image level.",
        ),
    ):
        config.get_object(MODEL_BIS)


def _classification_data():
    torch.manual_seed(0)
    return torch.randn(5, 3), torch.eye(3)[[0, 1, 2, 0, 1]]


def _segmentation_data():
    torch.manual_seed(0)
    label = (torch.rand(5, 1, 8, 8, 8) > 0.5).float()
    return torch.rand(5, 2, 8, 8, 8), torch.cat([1 - label, label], dim=1)


@pytest.mark.parametrize(
    "loss_config,data",
    [
        (CrossEntropyLossConfig(), _classification_data()),
        (CrossEntropyLossConfig(reduction="sum"), _classification_data()),
        (CrossEntropyLossConfig(weight=[1.0, 2.0, 3.0]), _classification_data()),
        (CrossEntropyLossConfig(), _segmentation_data()),
        (DiceLossConfig(softmax=True), _segmentation_data()),
        (DiceLossConfig(softmax=True, reduction="sum"), _segmentation_data()),
        (DiceLossConfig(softmax=True, batch=True), _segmentation_data()),
        (DiceCELossConfig(softmax=True), _segmentation_data()),
        (DiceFocalLossConfig(sigmoid=True), _segmentation_data()),
        (GeneralizedDiceFocalLossConfig(sigmoid=True), _segmentation_data()),
        (SoftclDiceLossConfig(), _segmentation_data()),
    ],
)
def test_loss_metric_in_batches(loss_config, data):
    """The value for each image is the loss of this image, whatever the batch size."""
    loss = loss_config.get_object()
    outputs, labels = data
    expected = torch.stack([loss(o[None], y[None]) for o, y in zip(outputs, labels)])

    model = Model()
    model.get_loss_functions = lambda: {"loss": loss}
    metric = LossMetricConfig().get_object(model)

    results = []
    for indices in ([0, 1, 2], [3, 4]):
        batch = RealBatch(
            [
                DataPoint(
                    image=tio.ScalarImage(tensor=torch.ones(1, 2, 2, 2)),
                    output=outputs[i],
                    label=labels[i],
                    participant_id=f"sub-{i}",
                    session_id="ses-M000",
                )
                for i in indices
            ]
        )
        results.append(metric(batch))

    torch.testing.assert_close(torch.cat(results), expected)
    np.testing.assert_allclose(
        metric.aggregate(), getattr(expected, loss.reduction)().item(), rtol=1e-5
    )
