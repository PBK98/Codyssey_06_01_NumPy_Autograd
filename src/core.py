"""NumPy 역방향 자동미분 엔진."""
import numpy as np


def unbroadcast(gradient, shape):
    """브로드캐스팅으로 늘어난 축을 더해 원래 모양으로 복원한다."""
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient.reshape(shape)


class Tensor:
    """값, 기울기, 연산 그래프를 저장한다."""

    def __init__(self, data):
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.parents = ()
        self._backward = lambda: None

    @staticmethod
    def _tensor(value):
        """상수도 동일한 연산 경로의 Tensor로 만든다."""
        return value if isinstance(value, Tensor) else Tensor(value)

    @classmethod
    def _node(cls, data, parents, vjp):
        """출력과 벡터-야코비안 곱의 연결을 만든다."""
        result = cls(data)
        result.parents = parents

        def propagate():
            """각 입력 노드에 현재 경로의 기울기를 더한다."""
            for parent, gradient in zip(parents, vjp(result.grad)):
                parent.grad += unbroadcast(np.asarray(gradient), parent.data.shape)

        result._backward = propagate
        return result

    def backward(self, seed=None):
        """위상 정렬을 역순으로 방문하고 한 번의 미분 결과를 저장한다."""
        shape = self.data.shape
        if seed is None and shape != ():
            raise ValueError('비 스칼라 출력은 seed가 필요합니다.')
        seed = np.asarray(1. if seed is None else seed, float)
        if seed.shape != shape:
            raise ValueError('seed 모양이 출력과 다릅니다.')
        ordered, seen = [], set()

        def visit(node):
            """공유 노드를 한 번만 방문한다."""
            if node not in seen:
                seen.add(node)
                for parent in node.parents:
                    visit(parent)
                ordered.append(node)

        visit(self)
        for node in ordered:
            node.grad.fill(0)
        self.grad[...] = seed
        for node in reversed(ordered):
            node._backward()

    def __add__(self, other):
        other = self._tensor(other)
        return self._node(self.data+other.data, (self, other), lambda g: (g, g))

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self._tensor(other)

    def __rsub__(self, other):
        return self._tensor(other) + -self

    def __mul__(self, other):
        other = self._tensor(other)
        return self._node(self.data*other.data, (self, other),
                          lambda g: (g*other.data, g*self.data))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._tensor(other)
        return self._node(self.data/other.data, (self, other),
                          lambda g: (g/other.data, -g*self.data/(other.data**2)))

    def __rtruediv__(self, other):
        return self._tensor(other)/self

    def __matmul__(self, other):
        other = self._tensor(other)
        left = self.data
        right = other.data
        a = left[None, :] if left.ndim == 1 else left
        b = right[:, None] if right.ndim == 1 else right

        def vjp(g):
            """NumPy 벡터 승격 규칙을 역방향에도 적용한다."""
            if right.ndim == 1:
                g = np.expand_dims(g, -1)
            if left.ndim == 1:
                g = np.expand_dims(g, -2)
            da, db = g @ b.swapaxes(-1, -2), a.swapaxes(-1, -2) @ g
            return (da.squeeze(-2) if left.ndim == 1 else da,
                    db.squeeze(-1) if right.ndim == 1 else db)

        return self._node(left @ right, (self, other), vjp)

    def __rmatmul__(self, other):
        return self._tensor(other) @ self

    def sum(self):
        """모든 원소의 합을 스칼라로 반환한다."""
        return self._node(self.data.sum(), (self,), lambda g: (np.ones_like(self.data)*g,))

    def mean(self):
        """모든 원소의 평균을 반환한다."""
        return self.sum()/self.data.size
