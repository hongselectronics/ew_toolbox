"""Optional browser regression test for the bundled Operations replay (install the film extra and Chromium)."""

import shutil
from pathlib import Path

import pytest

from tools.render_film import serve


def test_battery_disappears_only_when_destroyed():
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
            page.evaluate("() => { demo.go('ops'); demo.pause(); demo.world.view(demo.state.now.near); }")
            page.locator('[data-k="sead"]').click()
            hit = page.evaluate("demo.state.now.V.dead_at.B2")
            page.evaluate("demo.state.now.sel = 'B2'")

            def frame(t):
                return page.evaluate("""t => {
                    demo.seek(t); demo.step(0);
                    const s = demo.state.now, b = s.units.B2;
                    return [b.m.visible, b.tag.seen, b.ring.visible, b.dome.visible, s.halo.visible,
                            s.segs['B2|E1']?.visible, s.units.B1.m.visible, s.shots[0].m.visible];
                }""", t)

            assert all(frame(hit - 0.1))
            assert frame(hit) == [False, False, False, False, False, False, True, False]
            assert page.evaluate("demo.state.now.sel") is None
            assert frame(hit - 1)[:4] == [True] * 4
            assert not frame(hit + 1)[0]
            page.locator('[data-k="protected"]').click()
            decoy = page.evaluate("demo.state.now.V.dead_at.D2")
            assert frame(decoy)[:3] == [True] * 3
            assert frame(1400)[:3] == [True] * 3
            assert "simulated plays" in page.locator("#extra").inner_text()
        finally:
            browser.close()
            server.shutdown()
            server.server_close()
