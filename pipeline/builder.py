from core.dataset import Dataset
from pipeline.diagnosis_system import VirusDiagnosisSystem
from pipeline.evaluator import Evaluator
from utils.preprocessing import Preprocessor


class VirusModelBuilder:
    """Builder : construit étape par étape un VirusDiagnosisSystem complet.

    Chaque méthode réalise UNE étape du pipeline et retourne self,
    ce qui permet d'enchaîner les appels (interface fluide) :

        system = (VirusModelBuilder()
                  .load_data("data/patient_data.csv")
                  .split_data(test_size=0.2)
                  .preprocess()
                  .set_model(LogisticRegression())
                  .set_optimizer(Adam(lr=0.05))   # Strategy (optionnel)
                  .train()
                  .evaluate()
                  .build())
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Remet le builder à zéro pour construire un nouveau système."""
        self._dataset = None
        self._X_train = self._X_test = self._y_train = self._y_test = None
        self._preprocessor = None
        self._model = None
        self._trained = False
        self._threshold = 0.5
        self._metrics = {}
        return self

    # --- étape 1 : données ---------------------------------------------------
    def load_data(self, path, target="infected"):
        self._dataset = Dataset(path, target=target).load()
        return self

    # --- étape 2 : découpage train / test ------------------------------------
    def split_data(self, test_size=0.2, seed=42):
        self._require(self._dataset, "load_data()")
        (self._X_train, self._X_test,
         self._y_train, self._y_test) = self._dataset.split(test_size, seed)
        return self

    # --- étape 3 : prétraitement (appris sur le train uniquement) ------------
    def preprocess(self, preprocessor=None):
        self._require(self._X_train, "split_data()")
        self._preprocessor = (preprocessor or Preprocessor()).fit(self._X_train)
        return self

    # --- étape 4 : choix du modèle -------------------------------------------
    def set_model(self, model):
        self._model = model
        self._trained = False
        return self

    def set_optimizer(self, optimizer):
        """Pattern Strategy : choisit l'algorithme d'optimisation du modèle."""
        self._require(self._model, "set_model()")
        if not hasattr(self._model, "optimizer"):
            raise ValueError(f"{type(self._model).__name__} n'utilise pas d'optimiseur.")
        self._model.optimizer = optimizer
        self._trained = False
        return self

    def set_threshold(self, threshold):
        if not 0 <= threshold <= 1:
            raise ValueError("Le seuil doit être compris entre 0 et 1.")
        self._threshold = threshold
        return self

    # --- étape 5 : entraînement ----------------------------------------------
    def train(self):
        self._require(self._preprocessor, "preprocess()")
        self._require(self._model, "set_model()")
        self._model.train(self._preprocessor.transform(self._X_train), self._y_train)
        self._trained = True
        return self

    # --- étape 6 : évaluation (optionnelle) ----------------------------------
    def evaluate(self):
        self._check_trained()
        X_test = self._preprocessor.transform(self._X_test)
        self._metrics = Evaluator(self._threshold).evaluate(self._model, X_test, self._y_test)
        return self

    # --- résultat final ------------------------------------------------------
    def build(self):
        """Vérifie que le pipeline est complet puis retourne l'objet final."""
        self._check_trained()
        system = VirusDiagnosisSystem(self._model, self._preprocessor,
                                      self._threshold, self._metrics)
        self.reset()  # le builder est prêt pour une nouvelle construction
        return system

    # --- contrôles d'ordre des étapes ----------------------------------------
    @staticmethod
    def _require(value, step):
        if value is None:
            raise RuntimeError(f"Étape manquante : appelez {step} avant.")

    def _check_trained(self):
        if not self._trained:
            raise RuntimeError("Étape manquante : appelez train() avant.")
