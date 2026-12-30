"""SGD와 Adam 파라미터 갱신."""
import numpy as np


class SGD:
    """현재 기울기의 반대 방향으로 이동한다."""

    def __init__(self, parameters, lr=.1):
        self.parameters = list(parameters)
        self.lr = lr

    def step(self):
        """한 학습 단계의 갱신을 적용한다."""
        for p in self.parameters:
            p.data -= self.lr*p.grad


class Adam(SGD):
    """편향 보정한 일차·이차 모멘트를 사용한다."""

    def __init__(self, parameters, lr=.03):
        super().__init__(parameters, lr)
        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]
        self.step_index = 0

    def step(self):
        """모멘트를 이동 평균하고 파라미터를 갱신한다."""
        self.step_index += 1
        for i, p in enumerate(self.parameters):
            self.m[i] = .9*self.m[i]+.1*p.grad
            self.v[i] = .999*self.v[i]+.001*p.grad**2
            m = self.m[i]/(1-.9**self.step_index)
            v = self.v[i]/(1-.999**self.step_index)
            p.data -= self.lr*m/(np.sqrt(v)+1e-8)
