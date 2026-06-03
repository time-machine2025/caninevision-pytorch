import torch

from dogbreed.utils import accuracy_topk


def test_accuracy_topk():
    logits = torch.tensor(
        [
            [0.1, 0.9, 0.0],
            [0.8, 0.1, 0.2],
            [0.1, 0.4, 0.5],
        ]
    )
    target = torch.tensor([1, 2, 0])

    top1, top2 = accuracy_topk(logits, target, topk=(1, 2))

    assert round(top1, 4) == round(1 / 3, 4)
    assert round(top2, 4) == round(2 / 3, 4)
