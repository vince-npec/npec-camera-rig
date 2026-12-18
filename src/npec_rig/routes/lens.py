"""The lens correction of a wide-angle lens, read and chosen through the API (#599)."""

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from npec_rig import database, lens, settings

router = APIRouter()


def _summary(model: lens.LensModel) -> dict:
    return {"id": model.id, "measured_at": model.measured_at,
            "fit_rms_px": model.fit_rms_px, "held_out_rms_px": model.held_out_rms_px}


@router.get("/api/lens")
def get_lens() -> dict:
    """The installed lens models and the id of the one in use (None: a standard lens)."""
    return {"in_use": settings.lens_model_id(), "models": [_summary(m) for m in lens.installed_models()]}


class LensChoice(BaseModel):
    model: str | None  # required: null chooses a standard lens, so a missing field is not taken as one
    override_experiment_gate: bool = False


@router.put("/api/lens")
def put_lens(body: LensChoice) -> dict:
    """Choose the lens model for this rig's photos, or null for a standard lens. While an
    experiment runs, a change is confirmed first, as replacing its calibration is (#647)."""
    running = database.running_experiment()
    if running is not None and body.model != settings.lens_model_id() and not body.override_experiment_gate:
        if running.get("name"):
            label = f'"{running["name"]}"'
        else:  # named the way the calibration gate names it (#647)
            started = datetime.fromisoformat(running["periods"][-1]["started_at"])
            label = f"started {started.astimezone(UTC):%Y-%m-%d %H:%M} UTC"
        raise HTTPException(
            status_code=409,
            detail={
                "error": (f"Experiment {label} is running. Changing the lens correction changes the live "
                          "view and the level check on Focus & Square at once. Photos are not "
                          "straightened yet; once they are, a change during an experiment steps its "
                          "area series at this point."),
                "gate_failed": "experiment_running",
                "experiment_name": running["name"],
            },
        )
    try:
        settings.set_lens_model(body.model)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return get_lens()
