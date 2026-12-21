"""Optional browser check for the spectrum panel (requires the film extra and Chromium)."""

import shutil
from pathlib import Path

import pytest

from tools.render_film import serve


def test_spectrum_tracks_receiver_and_replay_time():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        executable = shutil.which("chromium") or p.chromium.executable_path
        if not Path(executable).exists():
            pytest.skip("Install Chromium with python -m playwright install chromium")
        browser = p.chromium.launch(executable_path=executable, args=["--enable-unsafe-swiftshader"])
        server = serve(Path(__file__).resolve().parents[1] / "docs" / "demo")
        try:
            page = browser.new_page(viewport={"width": 1100, "height": 800})
            page.goto(f"http://127.0.0.1:{server.server_port}/#still")
            page.evaluate("() => demo.ready")

            def level_without_sea():
                # carrier level with the sea's reflection put back, so the free-space and terrain numbers stay as they were
                sea = page.locator("#sea-loss").inner_text()
                return float(page.locator("#level").inner_text().split()[0]) + (float(sea.split()[0]) if "dB" in sea else 0.0)

            def frame(t):
                page.evaluate("t => { demo.pause(); demo.seek(t); demo.step(0); }", t)
                return page.locator("#trace").evaluate("el => el.toDataURL()")

            frame(0)
            assert page.locator("#scope").is_visible()
            page.get_by_role("button", name="Spectrum", exact=True).click()
            frame(0)
            assert page.locator("#trace").is_visible()
            assert level_without_sea() == pytest.approx(-10.90, abs=0.011)
            assert page.locator("#terrain-loss").inner_text() == "0.00 dB"
            frame(118)
            assert level_without_sea() == pytest.approx(-8.50, abs=0.011)
            page.check("#hold")
            early = frame(30)
            assert frame(100) != early
            assert frame(30) == early
            page.select_option("#receiver", "1")
            assert frame(30) != early
            page.get_by_role("button", name="Radio relay", exact=True).click()
            frame(0)
            assert page.locator("#rain").is_disabled()
            page.evaluate("() => demo.go('scan')")
            ship_a = frame(12)
            assert "MHz" in page.locator("#peak").inner_text()
            page.check("#rain")
            assert frame(12) != ship_a
            assert float(page.locator("#rain-loss").inner_text().split()[0]) == pytest.approx(5.34, abs=0.01)
            assert level_without_sea() == pytest.approx(-71.02, abs=0.011)
            page.uncheck("#rain")
            assert frame(12) == ship_a
            page.get_by_role("button", name="Ship B", exact=True).click()
            assert frame(12) != ship_a
            page.evaluate("() => demo.go('ops')")
            frame(0)
            assert not page.locator("#views").is_visible() and page.locator("#scope").is_visible()
            page.evaluate("() => { demo.go('hunt'); demo.step(0); demo.startFilm(1); demo.step(0.01); }")
            assert not page.locator("#trace").is_visible() and page.locator("#scope").is_visible()
        finally:
            browser.close()
            server.shutdown()
            server.server_close()
