import pickle

import numpy as np
import pandas as pd


class VirusDiagnosisSystem:
    """Objet final (le « produit ») construit par VirusModelBuilder.

    Il regroupe tout ce qu'il faut pour diagnostiquer un patient :
    le prétraitement appris, le modèle entraîné, le seuil de décision
    et les métriques obtenues sur le jeu de test.
    On ne le crée pas à la main : c'est le Builder qui l'assemble.
    """

    def __init__(self, model, preprocessor, threshold=0.5, metrics=None, name=None):
        self.model = model
        self.preprocessor = preprocessor
        self.threshold = threshold
        self.metrics = metrics or {}
        self.name = name or type(model).__name__

    # --- utilisation -------------------------------------------------------
    def predict_proba(self, patient_data):
        X = patient_data
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self.model.predict(X)

    def diagnose(self, patient_data):
        """Retourne "Infecté" ou "Sain" pour un patient (dict ou tableau)."""
        proba = float(self.predict_proba(patient_data)[0])
        return "Infecté" if proba >= self.threshold else "Sain"

    # --- persistance (même format qu'avant : l'API et l'interface marchent) --
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "preprocessor": self.preprocessor,
                         "threshold": self.threshold, "metrics": self.metrics,
                         "name": self.name}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        return cls(bundle["model"], bundle["preprocessor"],
                   bundle.get("threshold", 0.5), bundle.get("metrics"),
                   bundle.get("name"))

    def __repr__(self):
        scores = {k: round(float(v), 3) for k, v in self.metrics.items()}
        return f"VirusDiagnosisSystem(model={self.name}, threshold={self.threshold}, metrics={scores})"
