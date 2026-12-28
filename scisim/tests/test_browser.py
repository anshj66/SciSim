"""The explorer in a real browser. Needs ``pip install playwright`` and Chrome, Edge or Chromium.

Run with ``python -m pytest -m browser``. Skipped if no browser can be started.
"""

import shutil
import threading

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from scisim.app.server import make_server  # noqa: E402

pytestmark = pytest.mark.browser
READY = "() => / in [\\d.]+ s\\./.test(document.querySelector('#status')?.innerText ?? '')"


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    srv = make_server(port=0, home=tmp_path_factory.mktemp("home"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://localhost:{srv.server_address[1]}/"
    srv.RequestHandlerClass.app.jobs.shutdown()
    srv.shutdown()
    srv.server_close()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        options = [
            {"executable_path": path}
            for path in map(shutil.which, ("google-chrome", "chromium", "chrome", "msedge"))
            if path
        ] + [{"channel": "chrome"}, {"channel": "msedge"}, {}]
        for extra in options:
            try:
                b = p.chromium.launch(
                    args=["--no-sandbox", "--use-gl=swiftshader", "--enable-unsafe-swiftshader"], **extra
                )
                break
            except sync_api.Error:
                continue
        else:
            pytest.skip("no browser found")
        yield b
        b.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
    pg = ctx.new_page()
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(str(e)))
    pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
    yield pg
    assert not pg.problems
    ctx.close()


def test_every_quick_page_draws(page, site):
    """Opens every page that runs by itself and checks that something was drawn, without errors."""
    page.goto(site)
    tools = page.evaluate(
        "async () => (await (await fetch('/api/catalog')).json()).labs.flatMap(l => l.tools).filter(t => t.auto).map(t => t.id)"
    )
    assert len(tools) > 30
    for tid in tools:
        page.goto(f"{site}#/tool/{tid}")
        page.wait_for_function(f"() => document.querySelector('#index a[aria-current]')?.dataset.id === '{tid}'")
        page.wait_for_function(READY, timeout=60_000)
        page.wait_for_function(
            "() => document.querySelectorAll('.panel .main-svg, .panel canvas, .panel table').length > 0"
        )
        assert not page.locator(".status.error").count(), tid
        assert page.locator(".katex").count() > 0 and page.locator(".katex-error").count() == 0, tid
        assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth"), tid


def test_formulas_of_all_pages_render(page, site):
    """KaTeX accepts every equation, symbol and inline formula of the catalogue."""
    page.goto(site)
    page.wait_for_function(READY)
    bad = page.evaluate("""async () => {
        const out = [], tex = [];
        for (const lab of (await (await fetch('/api/catalog')).json()).labs) for (const t of lab.tools) {
            tex.push(...t.equations, ...t.params.map(p => p.symbol).filter(Boolean), ...(t.ode?.states ?? []).map(s => s.symbol).filter(Boolean));
            for (const text of [t.derivation, ...t.assumptions, ...t.limits]) tex.push(...text.split(/\\$([^$]+)\\$/).filter((_, i) => i % 2));
        }
        for (const s of tex) { try { katex.renderToString(s, {throwOnError: true, strict: false}); } catch (e) { out.push(s + ': ' + e.message); } }
        return tex.length > 200 ? out : ['too few formulas: ' + tex.length];
    }""")
    assert bad == []


def test_work_with_a_model(page, site):
    page.goto(f"{site}#/tool/double-pendulum")
    page.wait_for_function(READY)
    # an example, a parameter, a solver
    page.get_by_role("button", name="Regular, small angles", exact=True).click()
    page.wait_for_timeout(300)
    page.wait_for_function(READY)
    page.locator("#f-m1").fill("2.5")
    page.locator("#f-m1").press("Tab")
    page.locator("#f-solver").select_option("rk4")
    page.wait_for_timeout(500)
    page.wait_for_function(READY)
    assert page.locator("#f-solver option[value=verlet]").is_disabled()
    # a value outside the range is refused
    page.locator("#f-m1").fill("-3")
    page.locator("#f-m1").press("Tab")
    assert "enter a number" in page.locator("#status").inner_text()
    page.locator("#f-m1").fill("2.5")
    page.locator("#f-m1").press("Tab")
    page.wait_for_timeout(500)
    page.wait_for_function(READY)
    # an analysis
    page.get_by_role("button", name="Nearby start", exact=True).click()
    page.wait_for_function("() => document.querySelector('#analysis h2')?.innerText === 'Nearby start'")
    # playback
    page.get_by_role("button", name="Reset").click()
    assert page.locator(".transport input[type=range]").input_value() == "0"
    page.locator(".transport button").first.click()
    page.wait_for_timeout(700)
    assert int(page.locator(".transport input[type=range]").input_value()) > 0
    # save, reopen, delete
    page.get_by_role("button", name="Save experiment").click()
    page.get_by_label("Name").fill("Heavy upper bob")
    page.locator(".saver button[type=submit]").click()
    page.wait_for_selector("text=Saved. Find it")
    with page.expect_download() as d:
        page.get_by_role("link", name="CSV").click()
    assert open(d.value.path(), encoding="utf-8").readline().startswith("t [s],theta1")
    page.goto(f"{site}#/saved")
    page.get_by_role("link", name="Heavy upper bob").click()
    page.wait_for_function(READY)
    assert "saved numbers were reproduced" in page.locator("#notes").inner_text()
    page.goto(f"{site}#/saved")
    page.get_by_role("button", name="Delete").click()
    page.get_by_role("button", name="Delete for good?").click()
    page.wait_for_function("() => !document.querySelector('tbody tr')")


def test_saved_settings_are_those_of_the_shown_results(page, site):
    """On pages that wait for Run, a later change must not be stored with the old numbers."""
    page.goto(f"{site}#/tool/surrogate")
    page.locator("#f-samples").fill("40")
    page.locator("#f-samples").press("Tab")
    page.locator("#run").click()
    page.wait_for_function(READY, timeout=60_000)
    page.locator("#f-samples").fill("24")
    page.locator("#f-samples").press("Tab")
    assert "previous settings" in page.locator("#status").inner_text()
    page.get_by_role("button", name="Save experiment").click()
    page.locator(".saver button[type=submit]").click()
    page.wait_for_selector("text=Saved. Find it")
    saved = page.evaluate("async () => (await (await fetch('/api/experiments')).json())[0]")
    assert saved["request"]["params"]["samples"] == 40
    assert any(m["label"] == "Training simulations" and m["value"] == "40" for m in saved["summary"]["metrics"])


def test_theme_and_narrow_screen(browser, site):
    ctx = browser.new_context(
        viewport={"width": 390, "height": 844}, color_scheme="dark", is_mobile=True, has_touch=True
    )
    pg = ctx.new_page()
    pg.goto(f"{site}#/tool/kepler")
    pg.wait_for_function(READY)
    assert pg.evaluate("() => document.documentElement.dataset.theme") == "dark"
    pg.locator("#theme").click()
    assert pg.evaluate("() => document.documentElement.dataset.theme") == "light"
    assert pg.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    pg.locator("#settings").click()
    assert pg.locator("#f-mu").is_visible()
    pg.keyboard.press("Escape")
    pg.locator("#menu").click()
    pg.get_by_role("searchbox").fill("tunnel")
    assert pg.locator("#index li:visible").count() < 8
    ctx.close()
