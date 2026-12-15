"""Read-only rig health, local operator view and a scoped mark-as-seen action."""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from npec_rig.routes.shared import templates

router = APIRouter()


@router.get("/overview")
def overview(request: Request) -> Response:
    return templates.TemplateResponse(request, "overview.html")


@router.get("/alerts")
def alerts(request: Request) -> Response:
    return templates.TemplateResponse(request, "alerts.html")


def _status(request: Request, operator: bool):
    observer = getattr(request.app.state, "monitor", None)
    value = observer.status(operator=operator) if observer else {"stale": True, "checked_at": None}
    return JSONResponse(value, status_code=503 if value["stale"] else 200,
                        headers={"Cache-Control": "no-store"})


@router.get("/api/health")
def health(request: Request):
    return _status(request, False)


@router.get("/api/overview")
def details(request: Request):
    return _status(request, True)


@router.post("/api/alerts/{identity}/ack")
def acknowledge(identity: str, request: Request):
    # No CORS. A cross-site form submission cannot set this header.
    if request.headers.get("X-NPEC-Action") != "ack":
        raise HTTPException(403, "Use Alerts on the chamber screen.")
    observer = getattr(request.app.state, "monitor", None)
    if not observer or not observer.acknowledge(identity):
        raise HTTPException(409, "Check the latest status. This alert could not be marked seen.")
    return {"seen": True}
