"""What several route files use: the page templates and the derived-image response."""

import logging
import socket
from pathlib import Path

from fastapi.responses import Response
from fastapi.templating import Jinja2Templates

from npec_rig import images, settings, telemetry
from npec_rig.camera import AUTOFOCUS_TIMEOUT_S

log = logging.getLogger(__name__)
TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
# The focus controls tell the operator how long an autofocus may take (camera.py).
templates.env.globals["AUTOFOCUS_TIMEOUT_S"] = int(AUTOFOCUS_TIMEOUT_S)


def rig_name() -> str:
    """The rig's hostname, the title of its pages (#617): with several rigs open in one browser it
    is what tells the tabs apart, with the colour of the icon."""
    return socket.gethostname()


def rig_tab_colour() -> str:
    """The tab icon colour every page links. Pages that repair a rig whose rig.db cannot be read
    must still open, so a failed read shows the default."""
    try:
        return settings.tab_colour()
    except Exception:
        log.exception("The tab icon colour could not be read")
        return settings.DEFAULT_TAB_COLOUR


# Read on every page, so a colour chosen in Setup shows at once.
templates.env.globals["rig_name"] = rig_name
templates.env.globals["rig_view"] = telemetry.profile
templates.env.globals["rig_tab_colour"] = rig_tab_colour


def derived_response(recipe: str, source: str, inputs: dict) -> Response:
    """A derived image from the store. `no-cache`: the browser asks again every time (the URL
    stays the same while the session changes), and the store answers from disk."""
    content, media_type = images.get(recipe, source, inputs)
    return Response(content=content, media_type=media_type, headers={"Cache-Control": "no-cache"})
