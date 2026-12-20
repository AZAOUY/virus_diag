from abc import ABC, abstractmethod

import numpy as np


class OptimizerStrategy(ABC):
    """Strategy : interface commune à tous les algorithmes d'optimisation.

    Les modèles (LogisticRegression, NeuralNetwork) délèguent la mise à jour
    de leurs paramètres à une stratégie, sans connaître l'algorithme utilisé.
    On peut donc changer d'optimiseur sans modifier le code des modèles.
    """

    def __init__(self, lr=0.1):
        self.lr = lr

    @abstractmethod
    def update(self, params, grads):
        """Met à jour params (dict de tableaux numpy) en place."""
        ...

    def __repr__(self):
        return f"{type(self).__name__}(lr={self.lr})"


class GradientDescent(OptimizerStrategy):
    """Descente de gradient classique : w <- w - lr * g."""

    def update(self, params, grads):
        for key in params:
            params[key] -= self.lr * grads[key]


class Momentum(OptimizerStrategy):
    """Descente de gradient avec inertie (accumule une vitesse)."""

    def __init__(self, lr=0.1, beta=0.9):
        super().__init__(lr)
        self.beta = beta
        self._velocity = {}

    def update(self, params, grads):
        for key in params:
            v = self._velocity.get(key, np.zeros_like(params[key]))
            v = self.beta * v + grads[key]
            self._velocity[key] = v
            params[key] -= self.lr * v


class Adam(OptimizerStrategy):
    """Adam : pas adaptatif par paramètre (moyennes des gradients et de leurs carrés)."""

    def __init__(self, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self._m, self._v, self._t = {}, {}, 0

    def update(self, params, grads):
        self._t += 1
        for key in params:
            g = grads[key]
            m = self.beta1 * self._m.get(key, np.zeros_like(g)) + (1 - self.beta1) * g
            v = self.beta2 * self._v.get(key, np.zeros_like(g)) + (1 - self.beta2) * g ** 2
            self._m[key], self._v[key] = m, v
            m_hat = m / (1 - self.beta1 ** self._t)
            v_hat = v / (1 - self.beta2 ** self._t)
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
