"""The compact dialog and wide rail share the same seven links and live counter."""
import re

import pytest
from fastapi.testclient import TestClient

from npec_rig.app import app

pytestmark = pytest.mark.unit

SECTIONS = ["/overview", "/setup", "/gallery", "/experiments", "/randomize", "/data", "/about"]


@pytest.mark.parametrize(("path", "current"), [
    *((path, path) for path in SECTIONS),
    ("/alerts", "/overview"),
    ("/setup/validation", "/setup"),
])
def test_navigation_is_complete_before_scripting_and_has_one_current_link(path, current):
    page = TestClient(app).get(path)
    assert page.status_code == 200
    rail = page.text.split('<nav class="rail"', 1)[1].split("</nav>", 1)[0]
    # The unenhanced links are outside the closed dialog. The live badge must
    # stay with Overview while the same links move into and out of the dialog.
    links, dialog = rail.split('<dialog id="section-menu"', 1)
    assert re.findall(r'<a [^>]*href="([^"]+)"', links) == SECTIONS
    assert re.findall(r'href="([^"]+)" aria-current="page"', rail) == [current]
    assert rail.count('class="rail-alert"') == 1
    assert 'class="rail-alert"' in links.split('href="/overview"', 1)[1].split("</a>", 1)[0]
    assert rail.count('class="rail-name"') == 1
    assert 'id="rail-links"' in links and 'id="section-toggle"' in links
    assert 'aria-controls="section-menu"' in links and 'aria-haspopup="dialog"' in links
    assert 'aria-labelledby="section-title"' in dialog and 'id="section-title"' in dialog
    assert 'id="section-close"' in dialog and '<a ' not in dialog
    assert '/static/section-menu.js' in page.text
