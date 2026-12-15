"""Check the tray schematic offline with Playwright, synthetic suggestions and no running rig."""
import argparse
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

from npec_rig.randomization import table_places, tray_type
from npec_rig.routes.shared import templates

STATIC = Path(__file__).resolve().parents[1] / "src/npec_rig/static"
STAMP = "2026-01-01T10:00:00Z"


def scene() -> dict:
    # Centres closer than a nominal footprint used to produce overlapping rectangles.
    # Include two places at one crossing, six columns, an extra row and empty places.
    ids = [1, 2, 76, 77, 78, 79, 151, 226, 251, 3, 4, 5]
    centres = {t: (200 * (i % 6), 220 * (i // 6)) for i, t in enumerate(ids)}
    centres[4], centres[5] = (800, 440), (20, 20)
    places = table_places(centres, px_per_mm=1)
    original = {p.occupant: p for p in places}
    trays = []
    # One shared destination is occupied in the suggestion, its neighbour empty.
    for tray, target in zip(ids, [places[1], *reversed(places[2:])]):
        kind = tray_type(tray)
        heading = kind.headings[tray % 2] if kind.headings else None
        before = None if not heading or tray in (3, 78, 79) else kind.headings[0]
        trays.append({
            "tray_id": tray, "tray_type": kind.name, "place": target.name, "place_label": target.label,
            "heading": heading, "turn": None if before is None else before != heading,
            "breaks_rule": tray in (1, 76),
            "last": {"heading": before, "place": original[tray].name, "place_label": original[tray].label},
        })
    slots = [{"name": p.name, "label": p.label, "occupant": p.occupant,
              "px_per_mm": p.px_per_mm, "centre": p.centre} for p in places]
    issues = [{"tray_id": t["tray_id"], "status": status, "breaks_rule": status == "in place" and t["breaks_rule"],
               "wanted": {"place": t["place"], "label": t["place_label"], "heading": t["heading"]}}
              for t, status in zip(trays, ["missing", "wrong place, turned", "in place", "heading not read"])]
    issues.append({"tray_id": 152, "status": "not in layout", "wanted": None, "breaks_rule": False})
    return {
        "experiment": {"name": "Offline example"},
        "suggestion": {"trays": trays, "places": slots, "taken_at": STAMP, "made_at": STAMP},
        "check": {"id": 1, "trays": issues, "places": slots, "overlay": "/overlay", "taken_at": STAMP},
    }


def check(page, state: dict) -> None:
    html = templates.get_template("randomize.html").render(
        rig_name=lambda: "Demo", rig_tab_colour=lambda: "blue", rig_view=lambda: {"profile": "table"},
    )

    def reply(route):
        path = urlsplit(route.request.url).path
        if path == "/randomize":
            route.fulfill(body=html, content_type="text/html")
        elif path == "/api/randomize":
            route.fulfill(json=state)
        elif path == "/api/health":
            route.fulfill(json={"alerts": [], "history_ok": True, "checked_at": STAMP})
        elif path.startswith("/static/") and (asset := STATIC / Path(path).name).is_file():
            route.fulfill(path=asset)
        elif path in ("/overlay", "/favicon.svg"):
            route.fulfill(body='<svg xmlns="http://www.w3.org/2000/svg" width="12" height="1"/>',
                          content_type="image/svg+xml")
        else:
            route.abort()

    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.route("**/*", reply)
    page.goto("http://rig.invalid/randomize")
    page.locator("#rz-overlay-figure").wait_for(timeout=5000)
    suggestion = state["suggestion"]
    goals = {t["place"]: t for t in suggestion["trays"]}
    for p in suggestion["places"]:
        slot = page.locator(f'[data-place="{p["name"]}"]')
        assert slot.count() == 1, p
        text = " ".join(slot.inner_text().split())
        tray = goals.get(p["name"])
        if tray is None:
            assert "Empty" in text, p
        else:
            assert slot.locator(".tray").inner_text() == f"Tray {tray['tray_id']}"
            assert ("Edge again" in text) == tray["breaks_rule"]
            if tray["tray_type"] == "4x5":
                assert "A1 " + tray["heading"] in text
        if p["name"] in ("1-1", "1-1-2"):
            assert f"At tray {p['occupant']}" in text
    moves = page.locator("#rz-list").inner_text()
    for words in ("Turn round", "Keep as is", "Half turn from first photo", "As in first photo", "Place only"):
        assert words in moves, words
    issues = page.locator("#rz-problems").inner_text()
    for words in ("Missing", "at tray 5", "Wrong place, turned", "Heading not read", "Not in layout",
                  "Review the repeated edge row"):
        assert words in issues, words
    for width, height in ((1280, 800), (1024, 600), (800, 480), (390, 844), (320, 620)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("""() => {
            const box = document.querySelector('#rz-window');
            return (box.scrollWidth <= box.clientWidth) === document.querySelector('#rz-scroll-hint').hidden;
        }""", timeout=2500)
        faults = page.evaluate("""() => {
            const faults = [], cells = [...document.querySelectorAll('.rz-cell')];
            for (const b of document.querySelectorAll('.action-bar button:not([hidden])')) {
                if (Math.min(b.offsetWidth, b.offsetHeight) < 64) faults.push('touch size ' + b.innerText);
            }
            function overlap(elements) {
                const rects = elements.map(e => e.getBoundingClientRect());
                rects.forEach((a, i) => rects.slice(i+1).forEach(b => {
                    if (a.x < b.right && b.x < a.right && a.y < b.bottom && b.y < a.bottom)
                        faults.push('overlap ' + elements[i].innerText);
                }));
            }
            overlap(cells);
            const positions = new Map(cells.map(e => [e.dataset.place, e.getBoundingClientRect()]));
            for (const cell of cells) {
                const key = cell.dataset.place, pos = positions.get(key);
                const [r, c] = key.split('-').map(Number);
                if (c > 1 && positions.get(r+'-'+(c-1)).x >= pos.x) faults.push('wrong column ' + key);
                if (r > 1 && positions.get((r-1)+'-'+c).y >= pos.y) faults.push('wrong row ' + key);
                overlap([...cell.children]);
                for (const child of cell.children) {
                    const b = child.getBoundingClientRect();
                    if (b.left < pos.x || b.top < pos.y || b.bottom > pos.bottom || b.right > pos.right)
                        faults.push('label outside ' + key);
                }
                if (cell.scrollHeight > cell.clientHeight) faults.push('clipped ' + cell.innerText);
            }
            for (const e of document.querySelectorAll('.rz-cell, .scroll, #rz-problems td, #rz-list td')) {
                if (e.scrollWidth > e.clientWidth) faults.push('overflow ' + e.innerText);
            }
            return faults;
        }""")
        assert not faults, (width, faults)
        assert not errors, errors
        print(f"{width}×{height} passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Use e.g. chrome instead of Playwright's own Chromium")
    args = parser.parse_args()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel=args.channel, headless=True, args=["--disable-background-networking"])
        try:
            check(browser.new_page(), scene())
        finally:
            browser.close()
