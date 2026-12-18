"""The operator guide page (#140): docs/operator-guide.md, served by the rig in the site's layout.

The chamber PCs may not reach GitHub, so the rig renders the guide from its own checkout when the
page is opened: an edit to the guide shows after the next update, with no build step. Markdown is
read as CommonMark, the rules GitHub renders it by, and every heading gets the id GitHub gives it,
so `/guide#the-three-steps` and the same anchor on GitHub open the same section. The About pages
link here (`ui.about_page`, its `guide` argument)."""

import re
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from npec_rig.routes.shared import templates

router = APIRouter()

# The app runs from its git checkout (an editable install), so docs/ sits beside src/.
GUIDE_PATH = Path(__file__).resolve().parents[3] / "docs" / "operator-guide.md"


def _heading_id(title: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces as hyphens."""
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def _render(text: str) -> tuple[str, str]:
    """The guide's title (its first-level heading) and the rest as HTML, headings with ids."""
    # Imported here, not at the top: app.py imports every route, so a rig updated without
    # installing the new package would otherwise not start at all, for the sake of one help page.
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False})
    tokens = md.parse(text)
    title, body, seen = "", [], {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "heading_open":
            inline = tokens[i + 1]
            words = "".join(c.content for c in inline.children or [] if c.type in ("text", "code_inline"))
            if token.tag == "h1" and not title:
                title = words
                i += 3  # heading_open, inline, heading_close: the title goes in the page head
                continue
            base = _heading_id(words)
            count = seen.get(base, 0)
            seen[base] = count + 1
            token.attrSet("id", base if count == 0 else f"{base}-{count}")
        body.append(token)
        i += 1
    return title, md.renderer.render(body, md.options, {})


@router.get("/guide", response_class=HTMLResponse)
def guide_page(request: Request) -> HTMLResponse:
    """The operator guide, read from the rig's checkout when the page is opened."""
    try:
        title, html = _render(GUIDE_PATH.read_text(encoding="utf-8"))
    except OSError:
        return _no_guide(request, "docs/operator-guide.md is missing from this rig's checkout.", 404)
    except ImportError:
        return _no_guide(
            request, "This rig lacks the markdown-it-py package: run the app update again.", 503
        )
    return templates.TemplateResponse(request, "guide.html", {"title": title, "html": html})


def _no_guide(request: Request, reason: str, status_code: int) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "guide.html", {"title": "Operator guide", "html": None, "reason": reason},
        status_code=status_code,
    )
