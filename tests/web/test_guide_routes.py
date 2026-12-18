"""The operator guide page (#140): docs/operator-guide.md served by the rig, linked from every
About page.

Seams: GET /guide shows the guide in the site's layout, its headings carrying the ids GitHub gives
them, its lists nested as written; every About page links to a section that exists on /guide.
Misses the layout at 1024x600 and whether each link goes to the most fitting section."""

import re

import pytest
from fastapi.testclient import TestClient

from npec_rig.app import app

pytestmark = pytest.mark.unit


def test_guide_page_shows_the_guide_with_headings_that_can_be_linked_to():
    response = TestClient(app).get("/guide")

    assert response.status_code == 200
    page = response.text
    assert 'class="rail"' in page  # the site's layout
    # The ids GitHub gives these headings of docs/operator-guide.md.
    assert '<h2 id="the-three-steps">The three steps</h2>' in page
    assert 'id="why-validation-takes-20-minutes-with-the-door-closed"' in page
    assert 'id="reprocessing-areas-developers-and-scripts"' in page


def test_guide_page_nests_the_guide_lists_as_written():
    page = TestClient(app).get("/guide").text

    # In the guide, "Height." and "Segmentation." are bullets under "It covers a flat object at
    # tray-top height.", and the next top-level bullet is "The middle of the table ...".
    covers = page.index("It covers a flat object at tray-top height.")
    height = page.index("Height.", covers)
    middle = page.index("The middle of the table has wider numbers", covers)
    assert "<ul>" in page[covers:height]
    assert "</li>" not in page[covers:height]
    assert page[height:middle].count("<ul>") < page[height:middle].count("</ul>")  # back at the top level


@pytest.mark.parametrize("path", ["/setup/calibration", "/setup/focus", "/setup/calibration/diagnostics"])
def test_every_about_page_links_to_a_section_of_the_guide(path):
    client = TestClient(app)
    guide_ids = set(re.findall(r'<h2 id="([^"]+)"', client.get("/guide").text))
    page = client.get(path).text

    about_pages = re.findall(r'<template id="(about-[^"]+)".*?</template>', page, re.S)
    links = re.findall(r'<template id="about-[^"]+".*?href="/guide#([^"]+)".*?</template>', page, re.S)

    assert about_pages
    assert len(links) == len(about_pages)  # one link on each About page
    assert set(links) <= guide_ids
