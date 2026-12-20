import pytest

from core.logistic_regression import LogisticRegression
from pipeline.builder import VirusModelBuilder
from pipeline.diagnosis_system import VirusDiagnosisSystem

DATA = "data/patient_data.csv"


def test_builder_construit_un_systeme_complet():
    system = (VirusModelBuilder()
              .load_data(DATA).split_data().preprocess()
              .set_model(LogisticRegression()).train().evaluate().build())
    assert isinstance(system, VirusDiagnosisSystem)
    assert {"accuracy", "f1", "auc"} <= set(system.metrics)
    patient = {c: 0.0 for c in system.preprocessor.columns}
    assert system.diagnose(patient) in ("Infecté", "Sain")


def test_ordre_des_etapes_verifie():
    with pytest.raises(RuntimeError):
        VirusModelBuilder().split_data()
    with pytest.raises(RuntimeError):
        VirusModelBuilder().load_data(DATA).split_data().set_model(LogisticRegression()).train()


def test_build_sans_entrainement_refuse():
    with pytest.raises(RuntimeError):
        VirusModelBuilder().load_data(DATA).split_data().preprocess().build()


def test_seuil_invalide():
    with pytest.raises(ValueError):
        VirusModelBuilder().set_threshold(1.5)
