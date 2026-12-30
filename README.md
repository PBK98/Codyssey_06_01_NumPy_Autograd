# 6-1 NumPy 자동미분 엔진

Tensor, 순전파 그래프, 역전파, SGD 및 Adam을 NumPy로 구현했습니다.

## 설치 및 실행

Python 3.10 이상을 사용합니다. 프로젝트 루트에서 실행합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
python -m src.main
python -m src.mnist train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz   t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz
```

XOR 및 수치 미분은 외부 데이터 없이 실행합니다. 선택 MNIST 실험은 [MNIST IDX 데이터](https://storage.googleapis.com/cvdf-datasets/mnist/) 네 파일을 입력으로 받습니다.

```python
from src.core import Tensor

x = Tensor([2., 3.])
loss = (x * x).sum()
loss.backward()
print(x.grad)  # [4. 6.]
```

`src/core.py`는 그래프, `src/nn.py`는 레이어와 손실, `src/optim.py`는 옵티마이저, `src/main.py`는 검증과 XOR을 담당합니다.

## 실험 결과와 한계

중심차분 ε=1e-5에서 검증한 여덟 연산·레이어 중 최대 상대 오차는 **2.40e-11**입니다. 기준 1e-7을 통과했습니다.

| 초기화 | Epoch 5 BCE | Epoch 50 BCE | Epoch 100 BCE | XOR 정확도 |
|---|---:|---:|---:|---:|
| Zero | .69315 | .69315 | .69315 | 50% |
| Random | .70821 | .12231 | .01220 | 100% |
| He | .65202 | .05350 | .01177 | 100% |
| Xavier | .64908 | .00616 | .00136 | 100% |

Zero 초기화에서는 은닉 출력이 0이라 두 번째 층의 가중치 기울기가 0입니다. 두 번째 층의 가중치도 0이므로 은닉층까지 전달되는 기울기가 0입니다. XOR 레이블의 균형으로 출력 편향 기울기도 0입니다. MNIST 선택 실험은 1 epoch Test 정확도 **95.69%**를 기록했습니다. 단일 시드의 작은 XOR에서 Xavier가 가장 낮은 손실에 도달했습니다. [손실 곡선](outputs/initialization.png) · [검증 결과](outputs/results.json)

[학습 노트](doc/학습_가이드.md) · [교차 검증 기록](PROJECT_REVIEW.md)
