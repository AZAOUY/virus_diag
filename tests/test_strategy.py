import numpy as np
import pytest

from core.logistic_regression import LogisticRegression
from core.naive_bayes import GaussianNaiveBayes
from core.neural_network import NeuralNetwork
from core.optimizer import Adam, GradientDescent, Momentum, OptimizerStrategy
from pipeline.builder import VirusModelBuilder


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    return X, (X[:, 0] > 0).astype(float)


@pytest.mark.parametrize("opt", [GradientDescent(0.1), Momentum(0.05), Adam(0.05)])
def test_chaque_strategie_fait_apprendre_le_modele(opt):
    X, y = _data()
    model = LogisticRegression(optimizer=opt, epochs=300).train(X, y)
    assert ((model.predict(X) >= 0.5) == y).mean() > 0.9


def test_strategies_interchangeables_reseau():
    X, y = _data()
    for opt in (GradientDescent(0.1), Adam(0.01)):
        model = NeuralNetwork(optimizer=opt, epochs=300).train(X, y)
        assert ((model.predict(X) >= 0.5) == y).mean() > 0.9


def test_interface_abstraite():
    with pytest.raises(TypeError):
        OptimizerStrategy()


def test_builder_set_optimizer():
    builder = VirusModelBuilder().set_model(LogisticRegression()).set_optimizer(Adam())
    assert isinstance(builder._model.optimizer, Adam)
    with pytest.raises(ValueError):
        VirusModelBuilder().set_model(GaussianNaiveBayes()).set_optimizer(Adam())
