"""완전 연결층, 활성화 및 안정적인 이진 교차 엔트로피."""
import numpy as np

from .core import Tensor


class Linear:
    """입력과 출력 폭을 연결하는 affine 층."""

    def __init__(self, n_in, n_out, initialization, rng):
        scales = dict(zero=0., random=1., he=np.sqrt(2/n_in), xavier=np.sqrt(2/(n_in+n_out)))
        self.weight = Tensor(rng.normal(size=(n_in, n_out))*scales[initialization])
        self.bias = Tensor(np.zeros(n_out))

    @property
    def parameters(self):
        """가중치와 편향을 반환한다."""
        return [self.weight, self.bias]

    def __call__(self, x):
        return x @ self.weight + self.bias


def relu(x):
    """양수 구간만 통과시킨다."""
    return Tensor._node(np.maximum(x.data, 0.), (x,), lambda g: (g*(x.data > 0.),))


def sigmoid(x):
    """logaddexp로 지수 오버플로를 피한다."""
    p = np.exp(-np.logaddexp(0., -x.data))
    return Tensor._node(p, (x,), lambda g: (g*p*(1-p),))


def softmax(x):
    """마지막 축의 확률을 계산하고 벡터-야코비안 곱을 전파한다."""
    exp = np.exp(x.data-x.data.max(axis=-1, keepdims=True))
    p = exp/exp.sum(axis=-1, keepdims=True)
    return Tensor._node(p, (x,), lambda g: (p*(g-(g*p).sum(axis=-1, keepdims=True)),))


def binary_loss(logits, labels):
    """로짓에서 직접 BCE를 계산한다."""
    raw = logits.data
    labels = np.asarray(labels, dtype=float)
    if labels.shape != raw.shape:
        raise ValueError('로짓과 레이블 모양이 일치해야 합니다.')
    p = np.exp(-np.logaddexp(0., -raw))
    value = np.mean(np.logaddexp(0., raw)-labels*raw)
    return Tensor._node(value, (logits,), lambda g: (g*(p-labels)/raw.size,))
