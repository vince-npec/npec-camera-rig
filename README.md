# NPEC Camera Rig

A Raspberry Pi chamber console for scheduled plant photographs, AprilTag tray
tracking, supported canopy-area readings, experiment exports and time lapses.

## Start here

This local engineering candidate targets the current camera-rig application at
`2003078ecd71d1c41b6a7e2e42c204f95e1726f5`. It keeps database schema 29.
It has not been commissioned on production hardware.

- **Operators** can open **Overview** on the chamber screen. Follow [a run from
  start to handover](docs/daily-use.md), including manual versus scheduled saves,
  storage checks, alerts and export verification.
- **Researchers** can check [tray and pot support](docs/tray-support.md) and
  [how calibration and validation work](docs/operator-guide.md). The single-table
  and wide-angle shelf views have different limits. Shelf photos and IDs need
  visual review. There is no validated shelf area or plant-height result.
- **Rig managers** should first [rehearse on a laptop](docs/field-release.md), then
  verify the approved spare, site configuration, backups and rollback path. Local
  alerts work without email. [Optional team email](docs/monitoring.md) is off by default.
- **Developers** can rerun the [verification suite](docs/verification.md),
  [archive benchmarks](docs/archive-performance.md) and
  [capture recovery checks](docs/capture-reliability.md).

## Practice on a Mac or Linux laptop

With `uv` installed, run the following in this checkout. The first install requires
cached packages or network access. The rehearsal clears inherited service settings
and binds only to this computer.

```sh
uv sync --frozen --extra dev --python 3.11
uv pip install --python .venv/bin/python opencv-python-headless==5.1.0.95
.venv/bin/python tools/preflight.py --demo
.venv/bin/python tools/demo.py
```

Open [the practice Overview](http://127.0.0.1:8765/overview). Control+C removes the
temporary practice data. Use `tools/demo.py --setup`, `--shelf` or `--interruption`
to practise other states. A rehearsal does not access the camera or send mail.

## On a Pi

Follow the [installation and rollback guide](docs/field-release.md) before changing
any system. The app uses the system Python with `--system-site-packages` for the
approved Pi camera stack, OpenCV, and optional FFmpeg. Use one worker and the
[existing service](deploy/README.md). Keep production and rehearsal data separate.
To avoid a second server competing for the camera, do not launch a development server
on a running chamber.

## Hardware

The rig's printed mounts and OpenSCAD models live in [`hardware/`](hardware/). See
[hardware/README.md](hardware/README.md) for printing the tray tags, the AprilTag corner mounts
(production's outer table edge) and how to export multi-color prints, and [hardware/Installation.md](hardware/Installation.md) for installing the
rig in the chamber.

## The one thing to read before contributing

This project has been attempted three times and collapsed into camera metrology each time — lens
models, distortion coefficients, uncertainty propagation — without ever producing a working
application.

The governing principle is in PLAN.md and it is short:

> **Certainty is measured, never derived.** If a number can't be demonstrated with a ruler, a
> printed target, or a repeated observation, it doesn't ship.

Techniques like intrinsic calibration and orthorectification aren't forbidden because they're
unsound. They're deferred behind **evidence gates** — each has a specific measurement that would
justify picking it up. Read that section before proposing one.

A worked example of why this matters, from the previous attempt's own calibration data:

| Error source | Magnitude in area |
|---|---|
| Believing the old rig's tags were the 30 mm printed on the box (they measured 29.31 mm) | **~4.7%** |
| Tag corner-finding precision | ~0.15% |
| Segmentation edge ambiguity | several % |

The largest geometric error in the system was solved with a pair of callipers. The lesson is
"measure each printed sheet", not "tags are 29.31 mm": the current sheets measure 30.0 mm.

## Testing

Run these commands only in an isolated development environment. The default
test selection is unit tests except timing. The integration tier includes full
resolution synthetic images. Use serial workers for that tier.

```sh
.venv/bin/python -m pytest -q -rs
.venv/bin/python -m pytest -q -rs -m integration -n 0
.venv/bin/python -m pytest -q -rs -m timing -n 0
```

The optional Playwright checks, elapsed-time rehearsal and larger benchmarks are
listed in [verification](docs/verification.md). Hardware tiers require an authorized
spare and a separate test plan. Never run them on a live study.

## License

MIT. See LICENSE.
