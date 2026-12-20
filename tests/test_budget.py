import pytest

from budget_ia import db
from budget_ia.classifier import Classifier, classify_by_rules
from budget_ia.optimize import optimize_budget
from budget_ia.predict import predict_month_end, zscore_alert


def test_db_totaux(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    db.add_transaction(conn, "Taxi", 800, "Transport", "2026-12-01")
    db.add_transaction(conn, "Riz", 3000, "Alimentation", "2026-12-02")
    db.add_transaction(conn, "Bus", 500, "Transport", "2026-12-02")
    assert db.total_by_category(conn, "2026-12") == {"Alimentation": 3000, "Transport": 1300}


def test_regles():
    assert classify_by_rules("Taxi-be Analakely") == "Transport"
    assert classify_by_rules("Recharge crédit tel") == "Communication"
    assert classify_by_rules("Truc inconnu") is None


def test_classifier_ml():
    libs = ["taxi be", "bus ville", "taxi moto"] * 10 + ["riz marche", "dejeuner fac", "repas"] * 10
    cats = ["Transport"] * 30 + ["Alimentation"] * 30
    clf = Classifier().fit(libs, cats)
    cat, conf, methode = clf.predict("taxi be Analakely")
    assert (cat, methode) == ("Transport", "ml") and conf > 0.5


def test_projection_lineaire():
    daily = {"2026-12-01": 12000 * 15}
    assert predict_month_end(daily, "2026-12", 15) == pytest.approx(180000 / 15 * 31)


def test_zscore():
    hist = [1000, 1100, 900, 1000, 1050, 950]
    alerte, z, _, _ = zscore_alert(hist, 3000)
    assert alerte and z > 2
    assert zscore_alert(hist, 1000)[0] is False
    assert zscore_alert([1, 2], 100)[0] is False  # historique insuffisant


def test_optimisation_respecte_epargne():
    r = optimize_budget(200000, 15, 15 * 4000, 15 * 1500, 15 * 3000, epargne_cible=50000)
    assert r["faisable"]
    assert r["epargne"] >= 50000 - 1e-6
    total = r["total_alimentation"] + r["total_transport"] + r["total_loisirs"] + r["epargne"]
    assert total == pytest.approx(200000)
    assert r["loisirs_jour"] <= 3000 + 1e-6


def test_optimisation_infaisable():
    assert optimize_budget(50000, 15, 60000, 22500, 45000, 10000)["faisable"] is False
