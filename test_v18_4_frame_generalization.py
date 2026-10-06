import sys
import numpy as np
import torch
import train_heart_sci_level_v18_4_frame_generalization as m


def main():
    sys.argv = ["test", "--seeds", "42"]
    ce_args = m.parse_args()
    sys.argv += ["--loss_type", "focal"]
    focal_args = m.parse_args()
    assert {k for k in vars(ce_args) if vars(ce_args)[k] != vars(focal_args)[k]} == {"loss_type"}
    logits = torch.tensor([[2., 0., -1.], [0., 1., 3.], [0., 2., 1.]], requires_grad=True)
    labels = torch.tensor([0, 2, 1])
    weights = torch.tensor([1., 1.05, 1.05])
    loss = m.FocalCrossEntropy(weights, 0., .05)(logits, labels)
    expected = (torch.nn.functional.cross_entropy(logits, labels, reduction="none",
                label_smoothing=.05) * weights[labels]).mean()
    assert torch.allclose(loss, expected)
    loss.backward()
    assert torch.isfinite(logits.grad).all()

    class Toy(torch.nn.Module):
        def forward(self, images):
            x = images[:, :, 0, 0]
            return {"logits": x, "chd_logits": x[:, 1], "complexity_logits": x[:, 1:]}

    # Duplicate frames for patient A must not increase the patient support.
    images = torch.tensor([[3., 0., 0.], [3., 0., 0.], [0., 3., 0.], [0., 0., 3.]])[:, :, None, None]
    loader = [(images, torch.tensor([0, 0, 1, 2]), ["a", "a", "b", "c"], ["1", "2", "3", "4"])]
    r = m.evaluate_frame_model(Toy(), loader, torch.device("cpu"), True, 0., False)
    assert len(r["patient_y"]) == 3 and r["patient_metrics"]["accuracy"] == 1.
    assert np.isfinite(r["patient_metrics"]["nll"])
    assert r["patient_metrics"]["wrong_mean_confidence"] == 0
    r2 = m.evaluate_frame_model(Toy(), loader, torch.device("cpu"), True, 0., False)
    assert np.array_equal(r["patient_prob"], r2["patient_prob"])
    print("PASS: paired configs, weighted CE, finite gradients, patient aggregation and repeatability")


if __name__ == "__main__":
    main()
