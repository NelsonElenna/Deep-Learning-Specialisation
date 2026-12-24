"""
My toolbox for Course 2: a deep network with the options I studied
(initialisation, L2, dropout, mini-batches, momentum / RMSprop / Adam, learning-rate decay, gradient check).
Layout is the same as in Course 1: X is (features, examples), Y is (1, examples) for binary
or (classes, examples) one-hot for softmax. Hidden layers use ReLU.
"""
import numpy as np


# ---------- initialisation ----------
def init_params(dims, method="he", seed=0):
    rng = np.random.default_rng(seed)
    p = {}
    for l in range(1, len(dims)):
        shape = (dims[l], dims[l - 1])
        if method == "zeros":
            W = np.zeros(shape)
        elif method == "small":
            W = rng.standard_normal(shape) * 0.01
        elif method == "large":
            W = rng.standard_normal(shape) * 10
        elif method == "he":
            W = rng.standard_normal(shape) * np.sqrt(2.0 / dims[l - 1])
        else:
            raise ValueError(method)
        p["W%d" % l] = W
        p["b%d" % l] = np.zeros((dims[l], 1))
    return p


# ---------- forward / backward ----------
def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def _softmax(z):
    e = np.exp(z - z.max(axis=0, keepdims=True))
    return e / e.sum(axis=0, keepdims=True)

def forward(X, p, output="sigmoid", keep_prob=1.0, rng=None):
    """Returns the output and a cache. Dropout (inverted) is applied to hidden layers when keep_prob < 1."""
    L = len(p) // 2
    cache = {"A0": X}
    A = X
    for l in range(1, L):
        Z = p["W%d" % l] @ A + p["b%d" % l]
        A = np.maximum(0, Z)
        if keep_prob < 1.0:
            D = (rng.random(A.shape) < keep_prob) / keep_prob      # mask already divided by keep_prob
            A = A * D
            cache["D%d" % l] = D
        cache["Z%d" % l] = Z
        cache["A%d" % l] = A
    ZL = p["W%d" % L] @ A + p["b%d" % L]
    AL = _sigmoid(ZL) if output == "sigmoid" else _softmax(ZL)
    cache["Z%d" % L], cache["A%d" % L] = ZL, AL
    return AL, cache

def cost(AL, Y, p=None, l2=0.0, output="sigmoid"):
    m = Y.shape[1]
    if output == "sigmoid":
        c = -np.sum(Y * np.log(AL + 1e-12) + (1 - Y) * np.log(1 - AL + 1e-12)) / m
    else:
        c = -np.sum(Y * np.log(AL + 1e-12)) / m
    if l2 > 0 and p is not None:
        c += l2 / (2 * m) * sum(np.sum(p["W%d" % l] ** 2) for l in range(1, len(p) // 2 + 1))
    return float(c)

def backward(Y, p, cache, l2=0.0, keep_prob=1.0):
    L = len(p) // 2
    m = Y.shape[1]
    g = {}
    dZ = cache["A%d" % L] - Y                      # same formula for sigmoid+cross-entropy and softmax+cross-entropy
    for l in range(L, 0, -1):
        A_prev = cache["A%d" % (l - 1)]
        g["dW%d" % l] = dZ @ A_prev.T / m + (l2 / m) * p["W%d" % l]
        g["db%d" % l] = dZ.sum(axis=1, keepdims=True) / m
        if l > 1:
            dA = p["W%d" % l].T @ dZ
            if keep_prob < 1.0:
                dA = dA * cache["D%d" % (l - 1)]
            dZ = dA * (cache["Z%d" % (l - 1)] > 0)
    return g


# ---------- optimizers ----------
class Optimizer:
    def __init__(self, method="gd", lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.method, self.lr, self.b1, self.b2, self.eps = method, lr, beta1, beta2, eps
        self.v, self.s, self.t = {}, {}, 0

    def step(self, p, g, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for k in p:
            d = g["d" + k]
            if self.method == "gd":
                p[k] -= lr * d
            elif self.method == "momentum":
                self.v[k] = self.b1 * self.v.get(k, 0) + (1 - self.b1) * d
                p[k] -= lr * self.v[k]
            elif self.method == "rmsprop":
                self.s[k] = self.b2 * self.s.get(k, 0) + (1 - self.b2) * d ** 2
                p[k] -= lr * d / (np.sqrt(self.s[k]) + self.eps)
            elif self.method == "adam":
                self.v[k] = self.b1 * self.v.get(k, 0) + (1 - self.b1) * d
                self.s[k] = self.b2 * self.s.get(k, 0) + (1 - self.b2) * d ** 2
                vh = self.v[k] / (1 - self.b1 ** self.t)                    # bias correction
                sh = self.s[k] / (1 - self.b2 ** self.t)
                p[k] -= lr * vh / (np.sqrt(sh) + self.eps)
            else:
                raise ValueError(self.method)


# ---------- training loop ----------
def train(X, Y, dims, output="sigmoid", init="he", optimizer="gd", lr=0.01, epochs=20, batch_size=None,
          l2=0.0, keep_prob=1.0, lr_decay=0.0, seed=0, log_every=1, X_val=None, Y_val=None, beta1=0.9, beta2=0.999):
    """Mini-batch training. batch_size=None means full-batch. Returns parameters and a log of per-epoch numbers."""
    rng = np.random.default_rng(seed)
    p = init_params(dims, init, seed)
    opt = Optimizer(optimizer, lr, beta1, beta2)
    m = X.shape[1]
    bs = m if batch_size is None else batch_size
    log = {"epoch": [], "train_cost": [], "val_cost": [], "batch_cost": []}
    for epoch in range(epochs):
        perm = rng.permutation(m)
        lr_now = lr / (1 + lr_decay * epoch)
        for start in range(0, m, bs):
            idx = perm[start:start + bs]
            Xb, Yb = X[:, idx], Y[:, idx]
            AL, cache = forward(Xb, p, output, keep_prob, rng)
            log["batch_cost"].append(cost(AL, Yb, p, l2, output))
            g = backward(Yb, p, cache, l2, keep_prob)
            opt.step(p, g, lr_now)
        if epoch % log_every == 0 or epoch == epochs - 1:
            log["epoch"].append(epoch + 1)
            log["train_cost"].append(cost(forward(X, p, output)[0], Y, p, l2, output))
            if X_val is not None:
                log["val_cost"].append(cost(forward(X_val, p, output)[0], Y_val, p, 0.0, output))
    return p, log


# ---------- prediction and metrics ----------
def predict_proba(X, p, output="sigmoid"):
    return forward(X, p, output)[0]

def accuracy(X, Y, p, output="sigmoid"):
    AL = predict_proba(X, p, output)
    if output == "sigmoid":
        return float(np.mean((AL > 0.5) == (Y > 0.5)))
    return float(np.mean(AL.argmax(0) == Y.argmax(0)))

def one_hot(labels, n_classes):
    Y = np.zeros((n_classes, len(labels)))
    Y[labels, np.arange(len(labels))] = 1
    return Y

def auc(y, s):
    y = np.asarray(y).ravel(); s = np.asarray(s).ravel()
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt)); np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    P = y.sum(); N = len(y) - P
    return float((ranks[y == 1].sum() - P * (P + 1) / 2) / (P * N))


# ---------- gradient check ----------
def gradient_check(X, Y, p, output="sigmoid", l2=0.0, n_per_param=6, eps=1e-6, seed=0, grads=None):
    """Relative difference between backprop and (J(+eps)-J(-eps))/2eps for random entries of every parameter."""
    rng = np.random.default_rng(seed)
    if grads is None:
        AL, cache = forward(X, p, output)
        grads = backward(Y, p, cache, l2)
    out = {}
    for k in p:
        worst = 0.0
        for _ in range(n_per_param):
            idx = tuple(rng.integers(0, s) for s in p[k].shape)
            old = p[k][idx]
            p[k][idx] = old + eps; cp = cost(forward(X, p, output)[0], Y, p, l2, output)
            p[k][idx] = old - eps; cm = cost(forward(X, p, output)[0], Y, p, l2, output)
            p[k][idx] = old
            num, ana = (cp - cm) / (2 * eps), grads["d" + k][idx]
            worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-12))
        out[k] = worst
    return out
