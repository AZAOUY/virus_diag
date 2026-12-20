import os

from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from core.naive_bayes import GaussianNaiveBayes
from pipeline.trainer import Trainer

models = {"logistic_regression": LogisticRegression(),
          "neural_network": NeuralNetwork(),
          "naive_bayes": GaussianNaiveBayes()}

best, systems = Trainer("data/patient_data.csv").run(models, metric="f1")

for name, system in systems.items():
    print(name, {k: round(float(v), 3) for k, v in system.metrics.items()})
print("Meilleur modèle :", best.name)

os.makedirs("models", exist_ok=True)
best.save("models/best_model.pkl")
