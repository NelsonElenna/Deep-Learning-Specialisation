"""
My L-layer neural network, written step by step (Course 1, week 4).
Data layout: X has shape (features, examples), Y has shape (1, examples).
Hidden layers use ReLU, the output layer uses sigmoid (binary classification).
"""
import numpy as np


# ---------- activations ----------
def sigmoid(Z):
    return 1.0 / (1.0 + np.exp(-np.clip(Z, -500, 500))), Z

def relu(Z):
    return np.maximum(0, Z), Z

def sigmoid_backward(dA, Z):
    s = 1.0 / (1.0 + np.exp(-np.clip(Z, -500, 500)))
    return dA * s * (1 - s)

def relu_backward(dA, Z):
    return dA * (Z > 0)


# ---------- initialisation ----------
def initialize_parameters_deep(layer_dims, seed=1, scale="he"):
    """scale='he' -> sqrt(2/n_prev), 'small' -> 0.01 (what I used first), 'zeros' -> all zeros."""
    rng = np.random.default_rng(seed)
    params = {}
    for l in range(1, len(layer_dims)):
        n, n_prev = layer_dims[l], layer_dims[l - 1]
        if scale == "he":
            params["W" + str(l)] = rng.standard_normal((n, n_prev)) * np.sqrt(2.0 / n_prev)
        elif scale == "small":
            params["W" + str(l)] = rng.standard_normal((n, n_prev)) * 0.01
        else:
            params["W" + str(l)] = np.zeros((n, n_prev))
        params["b" + str(l)] = np.zeros((n, 1))
    return params


# ---------- forward ----------
def linear_forward(A, W, b):
    Z = W @ A + b
    return Z, (A, W, b)

def linear_activation_forward(A_prev, W, b, activation):
    Z, linear_cache = linear_forward(A_prev, W, b)
    A, activation_cache = sigmoid(Z) if activation == "sigmoid" else relu(Z)
    return A, (linear_cache, activation_cache)

def L_model_forward(X, params):
    caches, A = [], X
    L = len(params) // 2
    for l in range(1, L):
        A, cache = linear_activation_forward(A, params["W" + str(l)], params["b" + str(l)], "relu")
        caches.append(cache)
    AL, cache = linear_activation_forward(A, params["W" + str(L)], params["b" + str(L)], "sigmoid")
    caches.append(cache)
    return AL, caches


# ---------- cost ----------
def compute_cost(AL, Y):
    m = Y.shape[1]
    eps = 1e-12
    return float(-np.sum(Y * np.log(AL + eps) + (1 - Y) * np.log(1 - AL + eps)) / m)


# ---------- backward ----------
def linear_backward(dZ, cache):
    A_prev, W, b = cache
    m = A_prev.shape[1]
    dW = dZ @ A_prev.T / m
    db = dZ.sum(axis=1, keepdims=True) / m
    dA_prev = W.T @ dZ
    return dA_prev, dW, db

def linear_activation_backward(dA, cache, activation):
    linear_cache, Z = cache
    dZ = sigmoid_backward(dA, Z) if activation == "sigmoid" else relu_backward(dA, Z)
    return linear_backward(dZ, linear_cache)

def L_model_backward(AL, Y, caches):
    grads = {}
    L = len(caches)
    Y = Y.reshape(AL.shape)
    eps = 1e-12
    dAL = -(Y / (AL + eps) - (1 - Y) / (1 - AL + eps))
    dA, dW, db = linear_activation_backward(dAL, caches[L - 1], "sigmoid")
    grads["dW" + str(L)], grads["db" + str(L)] = dW, db
    for l in reversed(range(L - 1)):
        dA, dW, db = linear_activation_backward(dA, caches[l], "relu")
        grads["dW" + str(l + 1)], grads["db" + str(l + 1)] = dW, db
    return grads


# ---------- update and training ----------
def update_parameters(params, grads, lr):
    p = {k: v.copy() for k, v in params.items()}
    for l in range(1, len(p) // 2 + 1):
        p["W" + str(l)] -= lr * grads["dW" + str(l)]
        p["b" + str(l)] -= lr * grads["db" + str(l)]
    return p

def L_layer_model(X, Y, layer_dims, lr=0.01, iterations=1000, seed=1, scale="he", print_every=0, X_val=None, Y_val=None):
    params = initialize_parameters_deep(layer_dims, seed, scale)
    costs, val_costs = [], []
    for i in range(iterations):
        AL, caches = L_model_forward(X, params)
        costs.append(compute_cost(AL, Y))
        if X_val is not None:
            val_costs.append(compute_cost(L_model_forward(X_val, params)[0], Y_val))
        grads = L_model_backward(AL, Y, caches)
        params = update_parameters(params, grads, lr)
        if print_every and i % print_every == 0:
            print(f"iteration {i:5d}  cost {costs[-1]:.4f}")
    return params, costs, val_costs

def predict_proba(X, params):
    return L_model_forward(X, params)[0]

def predict(X, params, threshold=0.5):
    return (predict_proba(X, params) >= threshold).astype(int)


# ---------- a few metrics used in the notebooks ----------
def accuracy(Y, pred):
    return float(np.mean(Y == pred))

def auc(y, s):
    """Area under the ROC curve from ranks (average ranks for ties)."""
    y = np.asarray(y).ravel(); s = np.asarray(s).ravel()
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt)); np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    P = y.sum(); N = len(y) - P
    return float((ranks[y == 1].sum() - P * (P + 1) / 2) / (P * N))

def confusion(y, pred):
    y = np.asarray(y).ravel(); pred = np.asarray(pred).ravel()
    tp = int(np.sum((pred == 1) & (y == 1))); fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1))); tn = int(np.sum((pred == 0) & (y == 0)))
    return tp, fp, fn, tn

def report(y, pred):
    tp, fp, fn, tn = confusion(y, pred)
    return dict(accuracy=(tp + tn) / len(np.ravel(y)),
                sensitivity=tp / (tp + fn) if tp + fn else float("nan"),
                specificity=tn / (tn + fp) if tn + fp else float("nan"),
                precision=tp / (tp + fp) if tp + fp else float("nan"))
