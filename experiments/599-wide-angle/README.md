# 599-wide-angle: the lens model of t2-extreme's wide-angle lens

Research scripts for issue #599, metrology log section 62. t2-extreme has a Raspberry Pi HQ
camera (IMX477, 4056 x 3040) with an M12 2.7 mm wide-angle lens (GJ-C2725-650 or similar).
These scripts measure its distortion from the printed calibration sheets in its own photos, fit
a lens model, and draw the figures in `docs/figures/62/`. Not app code: the app's version is
`src/npec_rig/lens.py`.

## Data

The photos are on t2-extreme (`/var/lib/npec-rig/`), copied to a folder named by
`T2_EXTREME_DATA`, keeping these paths below it:

- `exp/142825_886606.jpg`: experiment "wide angle first attempt", still of 2026-12-08 14:28:25
  UTC (`experiments/2026-12-08_7d295b0f/stills/2026-12-08/`)
- `exp/135125_893513.jpg`: the same experiment, 2026-12-11 13:51:25 UTC, the repeat photo
- `rig-1208/134319_026148.jpg`, `rig-1208/134604_553906.jpg`: rig photos of 2026-12-08
  (`rig/2026-12-08/`), sheets laid differently
- `current.json`: the rig's calibration of 2026-12-07 (`calibration/current.json`), made on a
  desk, used only by `run_baseline.py` to show what the app does today

## Run order

Run every step in one empty folder, with
`PYTHONPATH=<repo>/experiments/599-wide-angle:<repo>/src` and `T2_EXTREME_DATA` set.

```
K=exp/142825_886606,exp/135125_893513,rig-1208/134319_026148,rig-1208/134604_553906
python make_det_raw.py $K det_raw.pkl   # the app's detect_tags on each photo
python moredet.py $K det_more.pkl       # plus tags read on a sharpened 2x copy (research only)
python fit3.py > fit3-output.txt             # every model, fitted and tested on held-out sheets: fit3.json
python run_baseline.py $T2_EXTREME_DATA/exp/142825_886606.jpg   # the app today: 142825_886606.baseline.json
python measure.py 142825_886606.baseline.json 142825_886606.measure.json   # px/mm against radius
python draw_radial.py                   # radial-plot.png
```

Rerun from an empty folder on media-server, 2026-12-11: the fit gave the same parameters to every
printed digit and the same residuals as the first run; 8 min 43 s in all. `results/` holds that
run's `fit3.json`, `fit3-output.txt` (its printout) and `142825_886606.measure.json`.

`lens_model.json` is the chosen model (equisolid, fit C) in the research layout.
`t2-extreme-wide-2026-12-11.json` is the same model in the layout `npec_rig.lens.load_model`
reads, with the output frame used for the before/after figure (zoom 0.75, 5250 x 2850).

The figure scripts (`trays.py`, `draw.py`, `plotdata.py`, `plot.py`, with `undistort.py`) made
`b-before-after.jpg` and `b-residuals.png` on 2026-12-11; they read intermediate files
(`tr_z075.pkl`) that `trays.py lens_model.json equisolid 0.75 exp/142825_886606 tr_z075` writes.
They were not rerun from an empty folder.

`serve_photo.py PORT PHOTO` runs the app on 127.0.0.1 with a synthetic camera whose live frames
are a t2-extreme photo scaled to live size: for looking at the straightened live view (#599
part 2) without the rig. Set the `NPEC_RIG_*` folders to a scratch folder first; it made the
level-overlay figure of section 62.3.
