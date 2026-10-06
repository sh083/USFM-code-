import types
import numpy as np
import torch
import train_heart_sci_level_v18_3_2_fullframe_feature_mil as m

def main():
    criterion = m.FocalCrossEntropy(torch.tensor([1., 1.05, 1.05]), 1., .05)
    logits = torch.tensor([[10., 0., 0.]], dtype=torch.float16, requires_grad=True)
    loss = criterion(logits, torch.tensor([0]))
    assert loss.dtype == torch.float32 and loss.item() > 0
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    torch.manual_seed(42)
    output = {'logits': torch.randn(3, 3, requires_grad=True),
              'chd_logits': torch.randn(3, requires_grad=True),
              'complexity_logits': torch.randn(3, 2, requires_grad=True)}
    labels = torch.tensor([0, 1, 2])
    direct = criterion(output['logits'], labels)
    off, parts = m.compute_loss(output, labels, criterion, True, 0., [1., 1.1], 0., True)
    assert torch.allclose(off, direct)
    off.backward(retain_graph=True)
    assert torch.count_nonzero(output['chd_logits'].grad) == 0
    assert torch.count_nonzero(output['complexity_logits'].grad) == 0
    on, parts = m.compute_loss(output, labels, criterion, True, .2, [1., 1.1], .05, True)
    assert torch.allclose(on, sum(parts.values())) and torch.isfinite(on)
    class Toy(torch.nn.Module):
        def forward(self, x):
            return {k: v.detach() for k, v in output.items()}
    args = types.SimpleNamespace(class_weights=[1.,1.05,1.05], focal_gamma=1.,
        loss_type='focal', label_smoothing=.05, hierarchical_weight=.2,
        complexity_class_weights=[1.,1.1], hierarchical_consistency_weight=.05)
    result = m.evaluate_mil_model(Toy(), [(torch.zeros(3,2,4),labels,['a','b','c'])],
        torch.device('cpu'), True, 0., False, loss_args=args)
    p = torch.softmax(output['logits'].detach(),1).numpy()
    expected = -np.log(p[np.arange(3), labels.numpy()]).mean()
    assert abs(result['probability_diagnostics']['nll'] - expected) < 1e-6
    print('PASS: fp16-input focal stability, zero auxiliary gradients, loss sum, evaluation NLL')

if __name__ == '__main__':
    main()
