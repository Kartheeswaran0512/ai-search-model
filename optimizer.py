"""
Optimizers: use the gradients to change the weights.

Both change the parameter arrays IN PLACE (the same arrays the model
uses), one named array at a time, and never change the gradients.

SGD (stochastic gradient descent)
    w = w - learning_rate * g
    Step downhill by a fixed fraction of the slope.

Adam
    Keeps two running averages for every single number in every weight:
        m = beta1 * m + (1 - beta1) * g        the average slope (direction)
        v = beta2 * v + (1 - beta2) * g^2      the average squared slope (size)
    m and v start at 0, so early on they are too small; dividing by
    (1 - beta^t) corrects that ("bias correction"):
        m_hat = m / (1 - beta1^t)
        v_hat = v / (1 - beta2^t)
        w = w - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
    Dividing by sqrt(v_hat) gives every weight a step of about
    learning_rate, whether its gradients are big or tiny, which is why Adam
    usually learns much faster than SGD on a small model like this.

A weight whose gradient is always 0 (the <PAD> embedding row) never moves
with either optimizer: SGD subtracts 0, and Adam's m stays 0.
"""

import numpy as np


def check_step(parameters, gradients):
    if set(parameters) != set(gradients):
        missing = sorted(set(parameters) - set(gradients))
        extra = sorted(set(gradients) - set(parameters))
        raise ValueError(f"Gradients do not match parameters (missing {missing}, extra {extra})")

    for name, array in parameters.items():
        if np.shape(gradients[name]) != array.shape:
            raise ValueError(f"{name}: gradient shape {np.shape(gradients[name])} != parameter shape {array.shape}")

        if not np.all(np.isfinite(gradients[name])):
            raise ValueError(f"{name}: gradient has NaN or infinity")


def check_learning_rate(learning_rate):
    if not isinstance(learning_rate, (int, float)) or isinstance(learning_rate, bool) or not learning_rate > 0:
        raise ValueError(f"learning_rate must be a number greater than 0; got {learning_rate!r}")


class SGD:

    def __init__(self, learning_rate=0.1):
        check_learning_rate(learning_rate)

        self.learning_rate = learning_rate
        self.steps = 0

    def step(self, parameters, gradients):
        check_step(parameters, gradients)

        for name, array in parameters.items():
            array -= self.learning_rate * gradients[name]

        self.steps += 1


class Adam:

    def __init__(self, learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        check_learning_rate(learning_rate)

        for name, beta in [("beta1", beta1), ("beta2", beta2)]:
            if not 0.0 <= beta < 1.0:
                raise ValueError(f"{name} must be at least 0 and below 1; got {beta!r}")

        if not epsilon > 0:
            raise ValueError("epsilon must be greater than 0")

        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.steps = 0
        self.m = {}
        self.v = {}

    def step(self, parameters, gradients):
        check_step(parameters, gradients)

        self.steps += 1
        t = self.steps

        for name, array in parameters.items():
            g = np.asarray(gradients[name], dtype=float)

            if name not in self.m:
                self.m[name] = np.zeros_like(array, dtype=float)
                self.v[name] = np.zeros_like(array, dtype=float)

            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * g ** 2

            m_hat = self.m[name] / (1.0 - self.beta1 ** t)
            v_hat = self.v[name] / (1.0 - self.beta2 ** t)

            array -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


def make_optimizer(name, learning_rate):
    if name == "adam":
        return Adam(learning_rate)

    if name == "sgd":
        return SGD(learning_rate)

    raise ValueError(f"Unknown optimizer {name!r}; use 'adam' or 'sgd'")
