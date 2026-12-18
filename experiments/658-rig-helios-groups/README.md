# Rig ÷ Helios area by treatment group, experiment 18 (issue #658, task 1)

Do the rig's ArduCam (grow from leaf cores, `grown_area_mm2`) and the lab's Helios (the researcher's
own export, `AREA_MM`) disagree on plant area by treatment group, for the 60 CC plants on 6 and
12 Nov 2026? Development check. Written up in metrology log section 63.2.

- `method.md`: the method, written 2026-12-11 before the analysis ran.
- `code/map_helios.py`: Helios Position to rig cell for the 14 Helios pictures, with its checks
  -> `results/helios_map.csv`.
- `code/analysis.py`: the method -> `results/per_plant.csv` (120 plant-dates), `results/stats.txt`,
  `results/summary.json`.
- `code/helios_vs_hand.py`: **not in the method set before the run.** Helios export against log 61's
  hand outlines on the rig photo, 12 Nov -> `results/helios_vs_hand.txt`, `.csv`.
- `code/tray2694.py`: what the export's tray 2694 holds -> `results/tray2694.txt` and
  `docs/figures/63.2/rig_helios_tray2694.jpg`.
- `code/figures.py`: `docs/figures/63.2/rig_helios_by_group.png`, `rig_helios_movement.png`.
- `code/make_helios_pkg.py`: prepares (does not outline) 56 blind Helios crops for hand outlining:
  `~/temp.nobackup/scratch/658-analysis-followups/helios-outlines/` on media-server; key
  `~/temp.nobackup/tmp-658/helios_outline_key.csv` (kept out of the package).

Inputs on media-server (not in the repo): Helios export
`~/temp.nobackup/helios-658/export/ME_2026_000_Wout/` (`INVENTORY.md` beside it); rig data
`~/temp.nobackup/444-reprocess-app/rig.db`, opened read only. Also read: `../round3-helios/`
(`bracket.json`, `helios_grid.py`, `per_tray_scale.csv`) and `../645-exp18-group-bias/`
(`data/treatment.csv`, `results/results_60.csv`).

Run with a Python that has numpy, scipy, matplotlib, openpyxl, pillow and opencv-contrib
(media-server: `~/temp.nobackup/tmp-658/venv/bin/python`), in this order: `map_helios.py`,
`analysis.py`, `helios_vs_hand.py`, `tray2694.py`, `figures.py`.
