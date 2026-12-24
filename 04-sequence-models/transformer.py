"""
A small Transformer encoder in NumPy with hand-written backward passes (Course 5, week 4).
Post-layer-norm blocks as in "Attention Is All You Need": x -> LN(x + MultiHeadAttention(x)) -> LN(. + FeedForward(.)).
Tensors are (N, T, D). `mask` is (N, T) with 1 for real tokens and 0 for padding.
"""
import numpy as np
from seq_layers import Layer, Linear, softmax


def positional_encoding(T, D):
    pos = np.arange(T)[:, None]; i = np.arange(D)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / D)
    pe = np.zeros((T, D)); pe[:, 0::2] = np.sin(angle[:, 0::2]); pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe


class LayerNorm(Layer):
    def __init__(self, D, eps=1e-5):
        super().__init__(); self.eps = eps
        self.params["g"], self.params["b"] = np.ones(D), np.zeros(D)

    def forward(self, x):
        mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        self.inv = 1 / np.sqrt(var + self.eps); self.xhat = (x - mu) * self.inv
        return self.params["g"] * self.xhat + self.params["b"]

    def backward(self, dy):
        self.grads["g"] = (dy * self.xhat).reshape(-1, dy.shape[-1]).sum(0)
        self.grads["b"] = dy.reshape(-1, dy.shape[-1]).sum(0)
        dxh = dy * self.params["g"]
        return self.inv * (dxh - dxh.mean(-1, keepdims=True) - self.xhat * (dxh * self.xhat).mean(-1, keepdims=True))


class MultiHeadAttention(Layer):
    def __init__(self, D, heads, seed=0):
        super().__init__()
        assert D % heads == 0
        self.D, self.h, self.dk = D, heads, D // heads
        self.q, self.k, self.v, self.o = (Linear(D, D, seed + i) for i in range(4))
        self.sub = [self.q, self.k, self.v, self.o]

    def split(self, x):  # (N, T, D) -> (N, h, T, dk)
        N, T, _ = x.shape
        return x.reshape(N, T, self.h, self.dk).transpose(0, 2, 1, 3)

    def merge(self, x):  # (N, h, T, dk) -> (N, T, D)
        N, h, T, dk = x.shape
        return x.transpose(0, 2, 1, 3).reshape(N, T, h * dk)

    def forward(self, x, mask):
        self.Q, self.K, self.V = self.split(self.q.forward(x)), self.split(self.k.forward(x)), self.split(self.v.forward(x))
        s = self.Q @ self.K.transpose(0, 1, 3, 2) / np.sqrt(self.dk)
        s = np.where(mask[:, None, None, :] > 0, s, -1e9)
        self.A = softmax(s)                                    # (N, h, T, T): row = query, column = key
        return self.o.forward(self.merge(self.A @ self.V))

    def backward(self, dout):
        dctx = self.split(self.o.backward(dout))
        dA = dctx @ self.V.transpose(0, 1, 3, 2); dV = self.A.transpose(0, 1, 3, 2) @ dctx
        ds = self.A * (dA - (dA * self.A).sum(-1, keepdims=True)) / np.sqrt(self.dk)
        dQ = ds @ self.K; dK = ds.transpose(0, 1, 3, 2) @ self.Q
        return self.q.backward(self.merge(dQ)) + self.k.backward(self.merge(dK)) + self.v.backward(self.merge(dV))


class Block(Layer):
    def __init__(self, D, heads, F, seed=0):
        super().__init__()
        self.att = MultiHeadAttention(D, heads, seed)
        self.ln1, self.ln2 = LayerNorm(D), LayerNorm(D)
        self.f1, self.f2 = Linear(D, F, seed + 10), Linear(F, D, seed + 11)

    def forward(self, x, mask):
        self.x1 = self.ln1.forward(x + self.att.forward(x, mask))
        self.hid = np.maximum(self.f1.forward(self.x1), 0)
        return self.ln2.forward(self.x1 + self.f2.forward(self.hid))

    def backward(self, dout):
        d = self.ln2.backward(dout)
        dx1 = d + self.f1.backward(self.f2.backward(d) * (self.hid > 0))
        d = self.ln1.backward(dx1)
        return d + self.att.backward(d)

    def layers(self):
        return [self.att.q, self.att.k, self.att.v, self.att.o, self.ln1, self.ln2, self.f1, self.f2]
