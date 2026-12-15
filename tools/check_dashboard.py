"""Optional, self-contained touch and outage checks. Requires Playwright and a browser.

Runs in temporary directories against a local app on a loopback port. No external
URLs, hardware access, real mail or pre-existing server required.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SIZES = [(1600, 1000), (1024, 600), (800, 480), (390, 844)]


@contextmanager
def practice(shelf):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    command = [sys.executable, "tools/demo.py", "--port", str(port),
               "--shelf" if shelf else "--interruption"]
    origin = f"http://127.0.0.1:{port}"
    request = build_opener(ProxyHandler({}))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    with tempfile.TemporaryFile() as logs:
        app = subprocess.Popen(command, cwd=ROOT, env=env, stdout=logs, stderr=logs)
        try:
            until = time.monotonic() + 40
            while time.monotonic() < until and app.poll() is None:
                try:
                    with request.open(origin + "/api/overview", timeout=3) as reply:
                        data = json.loads(reply.read())
                        if data.get("demo") and data.get("email") == "off" and data.get("thumbnail"):
                            break
                except OSError:
                    pass
                time.sleep(.2)
            else:
                raise RuntimeError("The private demo did not start")
            yield origin
        finally:
            app.terminate()
            try:
                app.wait(25)
            except subprocess.TimeoutExpired:
                app.kill()
                app.wait()
                raise
            logs.seek(0)
            output = logs.read().decode(errors="replace")
            if "ERROR:" in output:
                raise RuntimeError(output[-1500:])


def run(browser, shelf, folder):
    errors = []
    shown = []
    name = "shelf" if shelf else "table"
    with practice(shelf) as origin:
        context = browser.new_context(has_touch=True, reduced_motion="reduce", timezone_id="Europe/Amsterdam",
                                      locale="en-GB", device_scale_factor=1.5)
        def local_only(route):
            if route.request.url.startswith(origin + "/"):
                route.continue_()
            else:
                errors.append("Unexpected remote request")
                route.abort()
        context.route("**/*", local_only)
        page = context.new_page()
        page.set_default_timeout(7000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("response", lambda r: errors.append(str(r.status) + " " + r.url) if r.status >= 400 else None)

        def shot(suffix):
            if folder:
                page.screenshot(path=folder / f"{name}-{suffix}.png")

        def geometry():
            checks = page.evaluate("""() => {
              const scroll = document.querySelector('.scroll');
              const buttons = [...document.querySelectorAll('.dashboard button, .monitor-link, .rig-banner, .case button')];
              return {overflow: Math.max(document.documentElement.scrollWidth - innerWidth,
                        scroll.scrollWidth - scroll.clientWidth), touch: buttons.filter(e=>e.offsetWidth)
                        .map(e=>[e.textContent.trim(),e.offsetWidth,e.offsetHeight])};
            }""")
            assert checks["overflow"] <= 1, (name, width, checks)
            for label, w, h in checks["touch"]:
                assert min(w, h) >= 64, (width, label, w, h)

        for width, height in SIZES:
            page.set_viewport_size({"width":width, "height":height})
            page.goto(origin + "/overview")
            page.wait_for_selector("[data-observation]:visible")
            page.wait_for_selector(".photo-preview img:visible")
            assert page.locator("[data-limits]").is_visible() == shelf
            assert page.locator("[data-demo]").is_visible()
            assert page.locator("[data-photo-time]").inner_text().startswith("Manual photo")
            assert ("Shelf view" if shelf else "Single table") in page.locator("[data-profile]").inner_text()
            if not shelf:
                assert "unconfirmed" in page.locator("[data-attention]").inner_text()
            geometry()
            shot(f"{width}-overview")
            if width <= 700:
                toggle = page.locator("#section-toggle")
                toggle.tap()
                page.wait_for_selector("#section-menu[open]")
                menu = page.locator("#section-menu a")
                assert {link.get_attribute("href") for link in menu.all()} == {
                    "/overview", "/setup", "/gallery", "/experiments", "/randomize", "/data", "/about"}
                assert all(link.is_visible() for link in menu.all())
                shot("sections")
                page.keyboard.press("Escape")
                page.wait_for_selector("#section-toggle:focus")
                page.keyboard.press("Enter")
                page.wait_for_selector("#section-menu[open]")
                page.locator("#section-close").tap()
                page.wait_for_selector("#section-toggle:focus")
            else:
                assert not page.locator("#section-toggle").is_visible()
            page.locator(".monitor-link").tap()
            page.wait_for_selector("[data-observation]:visible")
            assert page.locator("[data-email]").inner_text() == "Off"
            geometry()
            shot(f"{width}-alerts")
            if width == 1024:
                # The real browser must drop live values offline and fetch the
                # current server observation on reconnection without a reload.
                context.set_offline(True)
                page.wait_for_selector("[data-unavailable]:visible")
                assert not page.locator("[data-observation]").is_visible()
                assert not page.locator("[data-recent]").is_visible()
                shot("disconnected")
                context.set_offline(False)
                page.wait_for_selector("[data-observation]:visible")
                if not shelf:
                    page.locator(".case.critical button").first.tap()
                    page.wait_for_selector(".case.critical small:text('Seen')")
                    assert "Marked seen" in page.locator("[data-ack-result]").inner_text()
                    shot("seen")
            page.goto(origin + "/experiments")
            page.wait_for_selector("#experiment-rows [data-act='stop']")
            geometry()
            shot(f"{width}-experiments")
            shown.append(width)
        if shelf:
            page.goto(origin + "/gallery")
            page.wait_for_selector("[data-view-caution]:visible")
            assert "Photo and ID review only" in page.locator("[data-view-caution]").inner_text()
        context.close()
    assert not errors, errors
    return {"profile":name, "widths":shown, "offline_recovered":True, "errors":errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Installed Chrome channel, e.g. chrome. Default is Playwright Chromium.")
    parser.add_argument("--screens", type=Path, help="New folder for optional screenshots")
    args = parser.parse_args()
    if args.screens:
        args.screens.mkdir(parents=True)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel=args.channel, headless=True,
                                         args=["--disable-background-networking"])
        try:
            print(json.dumps({"browser":browser.version, "runs":[run(browser, shelf, args.screens)
                                                               for shelf in (False, True)]}, indent=2))
        finally:
            browser.close()


if __name__ == "__main__":
    main()
