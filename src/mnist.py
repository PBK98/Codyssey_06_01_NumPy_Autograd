"""MNIST IDX를 직접 파싱해 NumPy 엔진으로 분류한다."""
import argparse
import gzip
import struct
from pathlib import Path

import numpy as np

from .core import Tensor
from .nn import Linear, relu
from .optim import Adam


def idx(path):
    """uint8 IDX 헤더의 차원과 데이터 길이를 검증한다."""
    raw = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    if len(raw) < 4 or raw[:3] != bytes([0, 0, 8]) or raw[3] not in (1, 3):
        raise ValueError(f'지원하지 않는 IDX 헤더: {path}')
    dimensions = raw[3]
    end = 4+4*dimensions
    shape = struct.unpack('>'+'I'*dimensions, raw[4:end])
    return np.frombuffer(raw[end:], dtype=np.uint8).reshape(shape)


def loss(logits, y):
    """안정적인 softmax cross-entropy와 로짓 기울기를 계산한다."""
    raw = logits.data
    shifted = raw-raw.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    totals = exp.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    data = np.mean(np.log(totals[:, 0])-shifted[rows, y])
    gradient = exp/totals
    gradient[rows, y] -= 1
    gradient /= len(y)
    return Tensor._node(data, (logits,), lambda g: (g*gradient,))


def main():
    """로컬 MNIST IDX 이미지와 레이블로 학습하고 정확도를 표시한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train_images', type=Path)
    parser.add_argument('train_labels', type=Path)
    parser.add_argument('test_images', type=Path)
    parser.add_argument('test_labels', type=Path)
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    x, y = idx(args.train_images), idx(args.train_labels)
    xt, yt = idx(args.test_images), idx(args.test_labels)
    if args.epochs < 1 or x.shape[1:] != (28, 28) or xt.shape[1:] != (28, 28):
        parser.error('28×28 이미지와 1 이상의 epochs가 필요합니다.')
    if y.shape != (len(x),) or yt.shape != (len(xt),) or np.any(y > 9) or np.any(yt > 9):
        parser.error('이미지와 레이블 개수 또는 레이블 범위가 맞지 않습니다.')
    rng = np.random.default_rng(42)
    first, second = Linear(784, 128, 'he', rng), Linear(128, 10, 'he', rng)
    optimizer = Adam(first.parameters+second.parameters, lr=.002)
    for epoch in range(args.epochs):
        indices = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            batch = indices[start:start+128]
            inputs = Tensor(x[batch].reshape(len(batch), 784)/255.)
            loss(second(relu(first(inputs))), y[batch]).backward()
            optimizer.step()
        correct = 0
        for start in range(0, len(xt), 256):
            batch = xt[start:start+256]
            prediction = second(relu(first(Tensor(batch.reshape(len(batch), 784)/255.)))).data.argmax(axis=1)
            correct += int((prediction == yt[start:start+len(batch)]).sum())
        print(f'Epoch {epoch+1}: Test accuracy={correct/len(yt):.4f}')


if __name__ == '__main__':
    main()
