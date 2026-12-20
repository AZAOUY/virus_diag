import os

from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from core.naive_bayes import GaussianNaiveBayes
from core.optimizer import GradientDescent, Momentum, Adam
from pipeline.trainer import Trainer

# Builder : Trainer construit chaque système étape par étape.
# Strategy : on choisit l'optimiseur sans toucher au code des modèles.
models = {
    "logistic_regression (GD)": (LogisticRegression(), GradientDescent(lr=0.1)),
    "logistic_regression (Momentum)": (LogisticRegression(), Momentum(lr=0.05)),
    "logistic_regression (Adam)": (LogisticRegression(), Adam(lr=0.05)),
    "neural_network (GD)": (NeuralNetwork(), GradientDescent(lr=0.1)),
    "neural_network (Adam)": (NeuralNetwork(), Adam(lr=0.01)),
    "naive_bayes": GaussianNaiveBayes(),          # pas d'optimiseur
}

best, systems = Trainer("data/patient_data.csv").run(models, metric="f1")

for name, system in systems.items():
    print(f"{name:32s}", {k: round(float(v), 3) for k, v in system.metrics.items()})
print("Meilleur modèle :", best.name)

os.makedirs("models", exist_ok=True)
best.save("models/best_model.pkl")
