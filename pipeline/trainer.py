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

    def build_system(self, model, name=None, optimizer=None):
        """Construit un VirusDiagnosisSystem complet pour un modèle donné.

        optimizer : stratégie d'optimisation (pattern Strategy), optionnelle.
        """
        self.builder = (self.builder
                        .load_data(self.data_path, target=self.target)
                        .split_data(test_size=self.test_size, seed=self.seed)
                        .preprocess()
                        .set_model(model))
        if optimizer is not None:
            self.builder.set_optimizer(optimizer)
        system = (self.builder
                  .set_threshold(self.threshold)
                  .train()
                  .evaluate()
                  .build())
        if name:
            system.name = name
        return system

    def run(self, models, metric="f1"):
        """Construit un système par modèle et retourne (meilleur, tous).

        models : {nom: modèle} ou {nom: (modèle, stratégie_d_optimisation)}
        """
        systems = {}
        for name, entry in models.items():
            model, optimizer = entry if isinstance(entry, tuple) else (entry, None)
            systems[name] = self.build_system(model, name, optimizer)
        best = max(systems.values(), key=lambda s: s.metrics[metric])
        return best, systems
