from pipeline.builder import VirusModelBuilder


class Trainer:
    """Pilote la construction des systèmes de diagnostic via le Builder.

    Trainer ne connaît plus le détail des étapes (chargement, split,
    prétraitement, évaluation...) : il se contente de dire au builder
    dans quel ordre les enchaîner (rôle de « Director » du pattern).
    """

    def __init__(self, data_path="data/patient_data.csv", target="infected",
                 test_size=0.2, seed=42, threshold=0.5):
        self.data_path = data_path
        self.target = target
        self.test_size = test_size
        self.seed = seed
        self.threshold = threshold
        self.builder = VirusModelBuilder()

    def build_system(self, model, name=None):
        """Construit un VirusDiagnosisSystem complet pour un modèle donné."""
        system = (self.builder
                  .load_data(self.data_path, target=self.target)
                  .split_data(test_size=self.test_size, seed=self.seed)
                  .preprocess()
                  .set_model(model)
                  .set_threshold(self.threshold)
                  .train()
                  .evaluate()
                  .build())
        if name:
            system.name = name
        return system

    def run(self, models, metric="f1"):
        """Construit un système par modèle et retourne (meilleur, tous)."""
        systems = {name: self.build_system(model, name) for name, model in models.items()}
        best = max(systems.values(), key=lambda s: s.metrics[metric])
        return best, systems
