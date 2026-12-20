# virus_diag : diagnostic viral avec une architecture POO

Projet d'application du Chapitre 5 (POO adaptée à l'IA), Master IA, Génie Logiciel.

## Structure
```
virus_diag/
├── data/        patient_data.csv (données synthétiques)
├── core/        dataset, model (abstrait), logistic_regression, neural_network, optimizer
├── pipeline/    trainer, evaluator, predictor (ClinicalPredictor)
├── utils/       preprocessing, metrics
├── app/         api (Flask), interface_clinique
└── tests/       tests pytest
```

## Installation et lancement
```bash
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py           # crée data/patient_data.csv
python main.py                    # entraîne, évalue, sauvegarde le meilleur modèle
python -m app.interface_clinique  # interface console
python -m app.api                 # API : POST /diagnose
python -m pytest                  # tests
```

## Réponses à l'exercice
**1. ClinicalPredictor** : voir `pipeline/predictor.py`. Il reçoit un modèle déjà entraîné, expose `diagnose(patient_data)` et retourne "Infecté" si la prédiction est >= 0.5, "Sain" sinon.

**2. Concept POO** : le **polymorphisme**, rendu possible par l'**abstraction** (interface commune `predict()`). ClinicalPredictor appelle `model.predict()` sans connaître le type exact du modèle, donc les modèles sont interchangeables.

**3. Pourquoi séparer prédiction et entraînement ?** Principe de responsabilité unique (séparation des problèmes) :
- l'entraînement est lourd et ponctuel, la prédiction est légère et fréquente ;
- en production, le prédicteur n'a besoin que du modèle entraîné (pas des données d'apprentissage sensibles) ;
- on peut changer ou ré-entraîner le modèle sans toucher à la partie clinique ;
- on évite qu'une manipulation du prédicteur modifie les paramètres du modèle (encapsulation) ;
- chaque partie se teste séparément.

## Chapitre 9 : Design Patterns Builder et Strategy

### Pattern Builder

**Problème** : la construction du pipeline IA était écrite en procédural (chargement, split, prétraitement, entraînement, évaluation, sauvegarde enchaînés à la main) : couplage fort, étapes difficiles à tester séparément, code peu lisible et peu extensible.

**1. Builder `VirusModelBuilder`** (`pipeline/builder.py`) : une méthode par étape, chacune retourne `self` (interface fluide) :
`load_data()` → `split_data()` → `preprocess()` → `set_model()` → `set_threshold()` → `train()` → `evaluate()` → `build()`.
Le builder vérifie l'ordre des étapes (ex. `train()` sans `preprocess()` lève une erreur) et `build()` refuse de livrer un système non entraîné.

**2. Objet final `VirusDiagnosisSystem`** (`pipeline/diagnosis_system.py`) : regroupe préprocesseur, modèle entraîné, seuil et métriques ; expose `diagnose(patient)`, `save()` et `load()`.

**3. Implémentation** : voir les deux fichiers ci-dessus ; tests dans `tests/test_builder.py`.

**4. `trainer.py`** : `Trainer` joue le rôle de *Director* : il enchaîne les étapes du builder (`build_system(model)`) et compare plusieurs modèles (`run(models)`). `main.py` se réduit à quelques lignes.

```python
system = (VirusModelBuilder()
          .load_data("data/patient_data.csv")
          .split_data(test_size=0.2)
          .preprocess()
          .set_model(LogisticRegression())
          .train()
          .evaluate()
          .build())
print(system.diagnose({"age": 40, "temperature": 39.2, "cough": 1,
                       "fatigue": 1, "oxygen_saturation": 93, "crp": 40}))
```

**Bénéfices du Builder** : chaque étape est isolée et testable, ajouter une étape ou un modèle ne touche pas le reste, le code client se lit comme la description du pipeline.

### Pattern Strategy

**Problème** : l'algorithme d'optimisation (descente de gradient) était figé dans une seule classe ; essayer un autre algorithme aurait obligé à modifier les modèles.

**Mise en place** (`core/optimizer.py`) :
- **Stratégie abstraite** `OptimizerStrategy` : interface commune `update(params, grads)`.
- **Stratégies concrètes** : `GradientDescent`, `Momentum`, `Adam`.
- **Contexte** : `LogisticRegression` et `NeuralNetwork` reçoivent une stratégie (`optimizer=`) et lui délèguent la mise à jour de leurs poids, sans connaître l'algorithme.
- **Lien avec le Builder** : l'étape `set_optimizer()` de `VirusModelBuilder` permet de choisir la stratégie au moment de la construction ; `main.py` compare plusieurs couples modèle / optimiseur.

```python
system = (VirusModelBuilder()
          .load_data("data/patient_data.csv").split_data().preprocess()
          .set_model(NeuralNetwork())
          .set_optimizer(Adam(lr=0.01))     # on change de stratégie ici
          .train().evaluate().build())
```

**Bénéfices du Strategy** : ajouter un nouvel optimiseur = ajouter une classe, sans toucher aux modèles (principe ouvert/fermé) ; les stratégies sont interchangeables à l'exécution et testées séparément (`tests/test_strategy.py`).
