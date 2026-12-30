"""Smoke tests for the Streamlit analytical workbench entrypoint."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = Path(__file__).resolve().parents[2] / "app" / "dashboard" / "streamlit_app.py"


@pytest.mark.unit
def test_dashboard_renders_all_tabs_without_errors() -> None:
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.error) == 0
    assert len(at.warning) == 0

    tab_labels = [tab.label for tab in at.tabs]
    assert tab_labels == [
        "Ranking Workspace",
        "Product Comparison",
        "Model Performance",
        "Data Quality",
        "Experiments",
        "System Health",
    ]
    assert any(m.label == "Selected Model" for m in at.metric)
    assert len(at.dataframe) >= 1
