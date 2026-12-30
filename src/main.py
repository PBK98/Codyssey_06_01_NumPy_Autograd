"""중심차분 검증과 XOR 초기화 비교."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .core import Tensor
from .nn import Linear, binary_loss, relu, sigmoid, softmax
from .optim import Adam


def gradient_check(function, tensors, epsilon=1e-5):
    """해석적 기울기와 중심차분의 상대 L2 차이를 구한다."""
    function().backward()
    errors = []
    for tensor in tensors:
        numeric = np.empty_like(tensor.data)
        for idx in np.ndindex(tensor.data.shape):
            value = tensor.data[idx]
            tensor.data[idx] = value+epsilon
            plus = float(function().data)
            tensor.data[idx] = value-epsilon
            minus = float(function().data)
            tensor.data[idx] = value
            numeric[idx] = (plus-minus)/(2*epsilon)
        errors.append(float(np.linalg.norm(tensor.grad-numeric)/
                            max(1e-12, np.linalg.norm(tensor.grad)+np.linalg.norm(numeric))))
    return max(errors)


def checks():
    """브로드캐스팅, 공유 노드, 행렬곱 및 모든 레이어를 검증한다."""
    x = Tensor([[.4, -.9], [.6, 1.2]])
    b = Tensor([1.5, 2.0])
    layer = Linear(2, 3, 'he', np.random.default_rng(7))
    weight = Tensor([.3, -.7])
    cases = {
        'arithmetic': (lambda: ((x+b)*(x-b)/b).sum(), [x, b]),
        'matmul_vector': (lambda: ((x @ b)*(x @ b)).sum(), [x, b]),
        'matmul_dot': (lambda: b @ weight, [b, weight]),
        'linear': (lambda: (layer(x)*layer(x)).sum(), [x, *layer.parameters]),
        'relu': (lambda: relu(x).sum(), [x]),
        'sigmoid': (lambda: sigmoid(x).sum(), [x]),
        'softmax': (lambda: (softmax(x)*weight).sum(), [x]),
        'bce': (lambda: binary_loss(x, np.array([[1., 0.], [0., 1.]])), [x]),
    }
    return {name: gradient_check(fn, args) for name, (fn, args) in cases.items()}


def train(initialization):
    """동일한 데이터와 Adam 설정으로 XOR을 100회 학습한다."""
    rng = np.random.default_rng(42)
    x = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    first, second = Linear(2, 16, initialization, rng), Linear(16, 1, initialization, rng)
    optimizer = Adam(first.parameters+second.parameters, lr=.055)
    losses = []
    for _ in range(100):
        loss = binary_loss(second(relu(first(x))), y)
        losses.append(float(loss.data))
        loss.backward()
        optimizer.step()
    logits = second(relu(first(x)))
    losses.append(float(binary_loss(logits, y).data))
    return losses, float(np.mean((logits.data >= 0) == y))


def main():
    """과제의 최소 통과 기준과 초기화 비교 그림을 저장한다."""
    errors = checks()
    if max(errors.values()) >= 1e-7:
        raise AssertionError(errors)
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    results = {'gradient_check': errors, 'xor': {}}
    for name in ('zero', 'random', 'he', 'xavier'):
        losses, accuracy = train(name)
        results['xor'][name] = dict(loss_0=losses[0], loss_5=losses[5], loss_50=losses[50],
                                    loss_100=losses[-1], accuracy=accuracy)
        plt.plot(losses, label=name)
    zero, he = results['xor']['zero'], results['xor']['he']
    assert abs(zero['loss_50']-zero['loss_0']) < 1e-12
    assert he['loss_100'] < .1 or he['accuracy'] >= .95
    plt.xlabel('Epoch')
    plt.ylabel('BCE')
    plt.legend()
    plt.savefig(out/'initialization.png')
    (out/'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
