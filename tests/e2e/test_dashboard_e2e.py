"""Genuine Playwright headless Chromium E2E test for the Streamlit analytical workbench."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

pytestmark = pytest.mark.e2e


def test_streamlit_dashboard_renders_and_switches_tabs() -> None:
    pw = pytest.importorskip("playwright.sync_api")

    repo_root = Path(__file__).resolve().parent.parent.parent
    artifacts_dir = repo_root / "artifacts"
    if not (artifacts_dir / "manifest.json").exists():
        pytest.skip("Production artifact bundle not yet generated")

    port = 8519
    env = {
        **os.environ,
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/dashboard/streamlit_app.py",
            f"--server.port={port}",
            "--server.address=127.0.0.1",
            "--server.headless=true",
        ],
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    url = f"http://127.0.0.1:{port}"
    try:
        # Wait for Streamlit health endpoint
        ready = False
        for _ in range(40):
            try:
                r = requests.get(f"{url}/_stcore/health", timeout=2)
                if r.status_code == 200:
                    ready = True
                    break
            except requests.RequestException:
                time.sleep(0.5)
        assert ready, "Streamlit server did not become healthy in time"

        page_errors: list[str] = []
        exec_path = os.environ.get("PLAYWRIGHT_EXECUTABLE_PATH")
        launch_kwargs: dict[str, object] = {"headless": True}
        if exec_path:
            launch_kwargs["executable_path"] = exec_path
        with pw.sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            page.get_by_text("Ecommerce Review Ranker — Analytical Workbench").wait_for(
                timeout=30_000
            )
            page.get_by_text("Interactive Single-Product Ranking Workspace").wait_for(
                timeout=20_000
            )

            # Switch across key analytical tabs and verify real content loads
            for tab_name, expected_heading in [
                ("Model Performance", "Model Performance, Baselines & Bias Diagnostics"),
                ("Data Quality", "Data Provenance, Quality Profile & Gates"),
                ("Experiments", "Versioned Experiment Registry"),
                ("System Health", "System Health, Artifact Integrity & Latency Benchmarks"),
            ]:
                page.get_by_role("tab", name=tab_name).click()
                page.get_by_text(expected_heading).wait_for(timeout=15_000)

            browser.close()

        assert not page_errors, f"Unhandled browser page errors: {page_errors}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
