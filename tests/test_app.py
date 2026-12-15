"""Test de fumée du tableau de bord : les 13 onglets s'exécutent sans exception (Streamlit AppTest)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
N_TABS = 13


def _run(configure=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    if configure is not None:
        configure(at)
        at.run()
    return at


def _assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert not at.warning, [w.value for w in at.warning]
    assert len(at.tabs) == N_TABS


@pytest.mark.slow
def test_dashboard_runs_on_snapshot_call():
    _assert_clean(_run())


@pytest.mark.slow
def test_dashboard_runs_for_a_put():
    _assert_clean(_run(lambda at: at.sidebar.radio[1].set_value("put")))


@pytest.mark.slow
def test_dashboard_runs_with_manual_parameters():
    _assert_clean(_run(lambda at: at.sidebar.radio[0].set_value("Paramètres manuels")))
