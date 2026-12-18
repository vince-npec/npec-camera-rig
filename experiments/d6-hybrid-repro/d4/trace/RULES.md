# Tracing instructions

You are given 36 photo crops, D01 to D36. Each shows one square cell of a growing tray seen from above, at
native camera resolution (about 0.2 mm per pixel; the crops are 420 to 432 px square). Each crop comes as
three files with one shared pixel frame (origin top-left, x to the right, y down, integer pixels):

- `Dnn.png`: the clean crop. Judge colours and edges on this one.
- `Dnn_outline.png`: the same pixels with the cell outline drawn as a thin magenta line.
- `Dnn_grid.png`: the outline copy with faint tick marks and numbers every 32 px along the four edges.
  Use it to read coordinates.

Task: trace the plant tissue inside the cell outline. Work on each crop alone, using only its three files.
Do not open any other file, and do not look for any information outside the crops.

## What to outline

- Every piece of living plant tissue that lies inside the magenta cell outline: leaf blades, stems and
  any other green tissue, whichever plant it belongs to. Leaves that reach in from a neighbouring cell are
  traced too, for the part inside the outline. Include pale or grey-green tissue where you can still see
  that it is plant.
- Tissue outside the outline is not needed. Where a leaf crosses the outline, your polygon may run a little
  past the outline instead of following the line exactly; whatever lies outside the outline is ignored.
- Where leaves overlap, outline the outside of the group once (overlap counts once).
- Where background is visible between leaves (a gap at least about 2 px wide), leave it out with a hole
  polygon. Narrower gaps are part of the plant.
- Trace the middle of the edge blur: the pixels halfway between plant colour and background. The edge is
  blurred over 3 to 4 px, so not the outer edge of the blur and not the inner edge.
- Exclude: soil and growing medium, tray plastic and cell walls, the table, labels, discs, sticks, tags,
  shadows (unless plant colour or texture is visible in them), moss, algae and specks.
- Dead brown or yellow tissue is not plant.
- If no living plant tissue lies inside the outline, return an empty polygon list. Empty cells are expected.

## How to work

Look at the crop at full size, then at enlarged views of the parts where the edge is hard to judge. The
magenta line covers one pixel of the photo; use the clean copy where a leaf edge runs along it. Place a
vertex at least every 2 px along curved edges. You may use code to enlarge a crop, raise its contrast and
draw your own polygons over it; no colour rule, edge detector or model may choose pixels for you. Check
your polygons by drawing them over the crop before you finish, and correct them once. Trace each crop once.

## Output

One JSON file per crop, named D01.json to D36.json, in the crop's pixel coordinates:

    {"code": "D01",
     "polygons": [{"points": [[x, y], [x, y], ...], "hole": false},
                  {"points": [[x, y], ...], "hole": true}],
     "confidence": "clear" or "uncertain",
     "notes": "one or two sentences on anything doubtful"}

Points are integer [x, y]. Each polygon is closed implicitly (do not repeat the first point). Several outer
polygons are allowed for separate pieces of plant. A hole lies inside an outer polygon. Use "uncertain" when
you are unsure which tissue is plant or where the edge runs, and say why in notes.
