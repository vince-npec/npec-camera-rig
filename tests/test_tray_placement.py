"""Tray placement from the cell A1 tag (#220), against stills of 20 October with a known layout.

The fixture holds the real tag detections of four stills of "tray tracking 26.10.20" (metrology
log 15.5l), their calibration's scale field and slot layout. The expected slots and corners are
the printed shuffle maps (`experiments/round1-trays/sessions/shuffle-maps-2026-10-20.json`) with
Aaron's corrections from the pictures (`shuffle-times-2026-10-20.csv`), not anything the code
works out.
"""

import json
from pathlib import Path

import math

import pytest

from npec_rig.calibration import scale_field_from_dict
from npec_rig.tags import TagDetection
from npec_rig.tray_placement import place_trays

pytestmark = pytest.mark.unit

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "trays" / "shuffles-2026-10-20.json").read_text())

# Tray ID: (slot, A1 corner), or (slot, None) where Aaron's note gives the slot only.
LAYOUTS = {
    # Layout 2, touching, as the map.
    "080357_563754": {
        3: ("North 1", "SW"), 10: ("North 2", "SW"), 6: ("North 3", "SW"), 1: ("North 4", "NE"),
        4: ("North 5", "SW"), 12: ("North 6", "NE"), 9: ("South 1", "NE"), 11: ("South 2", "SW"),
        7: ("South 3", "NE"), 8: ("South 4", "SW"), 5: ("South 5", "SW"), 2: ("South 6", "SW"),
    },
    # Layout 3, gaps: "Tray 1 was in North 4, not North 5", so tray 10 in North 5.
    "081557_536877": {
        5: ("North 1", "SW"), 8: ("North 2", "SW"), 3: ("North 3", "NE"), 1: ("North 4", None),
        10: ("North 5", None), 9: ("North 6", "SW"), 12: ("South 1", "NE"), 7: ("South 2", "NE"),
        11: ("South 3", "NE"), 4: ("South 4", "NE"), 2: ("South 5", "NE"), 6: ("South 6", "NE"),
    },
    # Layout 11, gaps: "Trays 4 and 10 were swapped. T4: South 6; T10: South 5".
    "100857_566810": {
        11: ("North 1", "SW"), 5: ("North 2", "NE"), 1: ("North 3", "NE"), 9: ("North 4", "SW"),
        7: ("North 5", "NE"), 8: ("North 6", "NE"), 3: ("South 1", "NE"), 6: ("South 2", "NE"),
        12: ("South 3", "NE"), 2: ("South 4", "NE"), 10: ("South 5", None), 4: ("South 6", None),
    },
    # Layout 12, touching: "Trays in correct order; T1, T4, T6, T8, T10 oriented NE instead of SW;
    # T9, T11 oriented SW instead of NE".
    "103957_586168": {
        1: ("North 1", "NE"), 7: ("North 2", "NE"), 6: ("North 3", "NE"), 11: ("North 4", "SW"),
        8: ("North 5", "NE"), 12: ("North 6", "NE"), 4: ("South 1", "NE"), 5: ("South 2", "NE"),
        9: ("South 3", "SW"), 3: ("South 4", "NE"), 10: ("South 5", "NE"), 2: ("South 6", "NE"),
    },
}


def _detections(still: str) -> list[TagDetection]:
    out = []
    for tag in FIXTURE["stills"][still]:
        corners = tuple(tuple(c) for c in tag["corners"])
        centre = (sum(c[0] for c in corners) / 4, sum(c[1] for c in corners) / 4)
        out.append(TagDetection(tag_id=tag["id"], corners=corners, centre=centre))
    return out


def _place(still: str):
    return place_trays(_detections(still), scale_field_from_dict(FIXTURE["scale_field"]), FIXTURE["slots"])


@pytest.mark.parametrize("still", sorted(LAYOUTS))
def test_every_tray_is_placed_in_the_slot_and_corner_it_was_laid_out_in(still: str) -> None:
    placed = {p.tray_id: (p.slot, p.a1_corner) for p in _place(still)}
    expected = LAYOUTS[still]
    assert sorted(placed) == sorted(expected)  # tray tags only, the corner tags left out
    for tray, (slot, corner) in expected.items():
        assert placed[tray][0] == slot, f"tray {tray}"
        if corner is not None:
            assert placed[tray][1] == corner, f"tray {tray}"


def _moved_copy(tag: TagDetection, tag_id: int, dx: float, dy: float) -> TagDetection:
    return TagDetection(
        tag_id=tag_id,
        corners=tuple((x + dx, y + dy) for x, y in tag.corners),
        centre=(tag.centre[0] + dx, tag.centre[1] + dy),
    )


def test_two_trays_placed_in_one_slot_both_say_so_and_the_others_are_placed() -> None:
    detections = _detections("080357_563754")
    tray3 = next(d for d in detections if d.tag_id == 3)
    # A 13th tag 30 mm (about 146 px at this calibration's 4.86 px/mm) beside tray 3's: a second
    # tray in tray 3's slot.
    detections.append(_moved_copy(tray3, 13, 146, 0))
    placed = place_trays(detections, scale_field_from_dict(FIXTURE["scale_field"]), FIXTURE["slots"])
    status = {p.tray_id: p.status for p in placed}
    assert status[3] == status[13] == "two trays in one slot"
    assert all(s == "placed" for tray, s in status.items() if tray not in (3, 13))


def test_a_tag_on_a_slot_centre_is_a_close_call() -> None:
    # The two candidate tray centres lie either side of the tag, so with the tag on a slot centre
    # they are the same distance from it and neither corner can be told apart.
    detections = [d for d in _detections("080357_563754") if d.tag_id != 6]
    tray6 = next(d for d in _detections("080357_563754") if d.tag_id == 6)
    slot = next(s for s in FIXTURE["slots"] if s["name"] == "North 3")
    detections.append(_moved_copy(tray6, 6, slot["centre"][0] - tray6.centre[0], slot["centre"][1] - tray6.centre[1]))
    placed = {p.tray_id: p for p in place_trays(detections, scale_field_from_dict(FIXTURE["scale_field"]), FIXTURE["slots"])}
    assert placed[6].status == "close call"


@pytest.mark.parametrize("still", sorted(LAYOUTS))
def test_each_outline_holds_its_own_tag_and_no_other_trays_tag(still: str) -> None:
    import cv2
    import numpy as np

    tags = {d.tag_id: d.centre for d in _detections(still) if d.tag_id <= 12}
    for p in _place(still):
        outline = np.array(p.outline, dtype=np.float32).reshape(-1, 1, 2)
        inside = {tray for tray, c in tags.items() if cv2.pointPolygonTest(outline, c, False) > 0}
        assert inside == {p.tray_id}, f"tray {p.tray_id}"


def _square_tag(tag_id: int, centre: tuple[float, float], side_px: float, turned_deg: float) -> TagDetection:
    """A tag with its top facing up, turned clockwise on the photo by `turned_deg`."""
    import math

    t = math.radians(turned_deg)
    h = side_px / 2
    corners = tuple(
        (centre[0] + x * math.cos(t) - y * math.sin(t), centre[1] + x * math.sin(t) + y * math.cos(t))
        for x, y in ((-h, -h), (h, -h), (h, h), (-h, h))  # top-left, top-right, bottom-right, bottom-left
    )
    return TagDetection(tag_id=tag_id, corners=corners, centre=centre)


@pytest.mark.parametrize("turned_deg, tilt_deg", [(5, 5), (-3, -3), (93, 3), (178, -2)])
def test_tilt_is_the_tags_turn_off_the_nearest_right_angle(turned_deg: float, tilt_deg: float) -> None:
    slot = next(s for s in FIXTURE["slots"] if s["name"] == "North 3")
    tag = _square_tag(6, (slot["centre"][0] + 600, slot["centre"][1] - 700), 194, turned_deg)
    [placed] = place_trays([tag], scale_field_from_dict(FIXTURE["scale_field"]), FIXTURE["slots"])
    assert placed.tilt_deg == pytest.approx(tilt_deg, abs=0.01)


def test_the_outline_is_the_trays_measured_size_at_the_tags_scale() -> None:
    import math

    scale = scale_field_from_dict(FIXTURE["scale_field"])
    tags = {d.tag_id: d for d in _detections("080357_563754")}
    for p in _place("080357_563754"):
        ppm = scale.px_per_mm(*tags[p.tray_id].centre)
        sides = [math.dist(p.outline[i], p.outline[(i + 1) % 4]) / ppm for i in range(4)]
        # Tape measure, reference/trays.md: 305.0 mm east-west, 366.0 mm north-south.
        assert sides == pytest.approx([305.0, 366.0, 305.0, 366.0], abs=0.01), f"tray {p.tray_id}"


# --- Naming outlines found in the photo from the tags inside them (#331) -------------------------
# Worked examples at an even 10 px/mm: a tray 305 x 366 mm is 3050 x 3660 px.

EVEN_10 = {"coeffs": [1.0, 0.0, 0.0], "mean_px_per_mm": 10.0, "residual_std_pct": 0.0}


def _box_outline(x0: float, y0: float, edge: bool = False, block: int = -1):
    from npec_rig.tray_placement import TrayOutline

    corners = ((x0, y0), (x0 + 3050, y0), (x0 + 3050, y0 + 3660), (x0, y0 + 3660))
    return TrayOutline(corners=corners, centre=(x0 + 1525, y0 + 1830), tilt_deg=0.0, edge=edge, block=block)


def _tag_at(tag_id: int, x: float, y: float) -> TagDetection:
    return TagDetection(tag_id, ((x - 200, y - 200), (x + 200, y - 200), (x + 200, y + 200), (x - 200, y + 200)), (x, y))


def test_a_tag_names_the_outline_its_centre_lies_inside_wherever_it_lies_in_the_tray() -> None:
    from npec_rig.tray_placement import name_trays

    # Tag 4 near the outline's north-east corner, not in cell A1: it still names the outline.
    outline = _box_outline(1000, 500)
    [tray] = name_trays([outline], [_tag_at(4, 3700, 900)])
    assert (tray.tray_id, tray.found, tray.warnings) == (4, "photo + tag", ())
    assert tray.outline == outline.corners
    assert (tray.centre, tray.slot) == ((2525, 2330), None)


def test_an_outline_with_no_tag_inside_keeps_its_outline_with_no_tray_id_and_says_no_tag() -> None:
    from npec_rig.tray_placement import name_trays

    outline = _box_outline(1000, 500)
    [tray] = name_trays([outline], [])
    assert (tray.tray_id, tray.found, tray.warnings, tray.slot) == (None, "photo, no tag", ("no tag",), None)
    assert tray.outline == outline.corners


def test_two_tags_in_one_outline_both_get_it_and_both_say_so() -> None:
    from npec_rig.tray_placement import name_trays

    outline = _box_outline(1000, 500)
    trays = name_trays([outline], [_tag_at(4, 1500, 3800), _tag_at(9, 3700, 900)])
    assert sorted((t.tray_id, t.found, t.warnings) for t in trays) == [
        (4, "photo + tag", ("two tags in one tray outline",)),
        (9, "photo + tag", ("two tags in one tray outline",)),
    ]
    assert all(t.outline == outline.corners for t in trays)


def test_a_tag_in_the_strip_two_outlines_share_names_only_the_one_whose_centre_is_nearer() -> None:
    """Review of #334: accepted outlines may overlap by up to a quarter (`MAX_OVERLAP`). Outlines
    at x 1000 to 4050 and 3550 to 6600 share x 3550 to 4050; tag 4 at x 3700 lies 1175 px from the
    first's centre (2525) and 1375 px from the second's (5075). It names the first only; the
    second is a tray with no tag, never a second tray 4."""
    from npec_rig.tray_placement import name_trays

    first, second = _box_outline(1000, 500), _box_outline(3550, 500)
    trays = name_trays([first, second], [_tag_at(4, 3700, 2000)])
    assert sorted(((t.tray_id or 0), t.outline == first.corners, t.found) for t in trays) == [
        (0, False, "photo, no tag"),
        (4, True, "photo + tag"),
    ]


def test_a_block_of_touching_trays_holding_an_untagged_outline_warns_every_tray_in_it() -> None:
    """Photo 319: eleven trays touch, eleven tags are read, and the grid cut returns twelve
    outlines. The untagged one already says "no tag"; the tagged tray whose plastic was cut in
    half says nothing at all. More outlines than tags in one block means the cut cannot be
    trusted for any tray in that block (#577)."""
    from npec_rig.tray_placement import BLOCK_SUSPECT, name_trays

    touching = [_box_outline(0, 500, block=0), _box_outline(3050, 500, block=0)]
    trays = name_trays(touching, [_tag_at(4, 1500, 3800)])
    assert sorted((t.tray_id or 0, t.warnings) for t in trays) == [
        (0, ("no tag", BLOCK_SUSPECT)),
        (4, (BLOCK_SUSPECT,)),
    ]


def test_touching_trays_with_no_tag_between_them_do_not_get_the_block_warning() -> None:
    """Development's 2 x 2 trays carry no tags at all. A block with no tag cannot be short of
    tags, so nothing there is suspect: only "no tag" on each (#577)."""
    from npec_rig.tray_placement import name_trays

    touching = [_box_outline(0, 500, block=0), _box_outline(3050, 500, block=0)]
    trays = name_trays(touching, [])
    assert [t.warnings for t in trays] == [("no tag",), ("no tag",)]


def test_a_lone_untagged_tray_says_no_tag_and_not_the_block_warning() -> None:
    """One tray on its own, nothing touching it: its tag may simply be hidden. Nothing says the
    outline is wrong, so only "no tag" (#577)."""
    from npec_rig.tray_placement import name_trays

    [tray] = name_trays([_box_outline(1000, 500, block=0)], [])
    assert tray.warnings == ("no tag",)


def test_a_tag_inside_no_outline_is_a_tag_seen_with_no_tray_outline_where_the_tag_lies() -> None:
    """No tray found in the photo around tag 4 (a black tray, one under a sheet, an edge tag on the
    rail): the tag is reported at its own centre, with no outline and no slot. Placing a tray from
    the tag assumed it lay in cell A1 and put outlines about 176 mm off (#331 edge-tag trial)."""
    from npec_rig.tray_placement import name_trays

    [tray] = name_trays([], [_tag_at(4, 4500, 900)])
    assert (tray.tray_id, tray.found, tray.warnings) == (4, "tag only", ("tag seen, tray not found in the photo",))
    assert (tray.centre, tray.outline, tray.slot) == ((4500, 900), None, None)


def test_an_outline_cut_from_blue_touching_the_photo_edge_says_partly_outside_the_photo() -> None:
    from npec_rig.tray_placement import name_trays

    tagged, untagged = _box_outline(0, 500, edge=True), _box_outline(3050, 500, edge=True)
    trays = name_trays([tagged, untagged], [_tag_at(4, 1500, 3800)])
    assert sorted((t.tray_id or 0, t.warnings) for t in trays) == [
        (0, ("no tag", "partly outside the photo")),
        (4, ("partly outside the photo",)),
    ]


# --- Trays found in the photo from their blue plastic (#331) -------------------------------------
# Drawn scenes, a quarter of full size: tray blue (RGB 40, 90, 200: OpenCV hue 110, saturation
# 204, value 200, inside the sampled tray plastic) on grey table. At an even 10 px/mm a tray is
# 3050 x 3660 full-size px, 762.5 x 915 at a quarter.

TRAY_BLUE = (40, 90, 200)


def _scene(size=(1100, 1300), boxes=()):
    """A grey quarter-size photo (width, height) with blue boxes given in FULL-size px
    (x0, y0, x1, y1)."""
    import numpy as np

    image = np.full((size[1], size[0], 3), 128, np.uint8)
    for x0, y0, x1, y1 in boxes:
        image[round(y0 / 4):round(y1 / 4), round(x0 / 4):round(x1 / 4)] = TRAY_BLUE
    return image


def _flat(corners) -> list[float]:
    return [v for corner in sorted(corners) for v in corner]


def test_one_blue_tray_is_found_where_it_was_drawn() -> None:
    from npec_rig.tray_placement import find_outlines

    [tray] = find_outlines(_scene(boxes=[(400, 400, 3450, 4060)]), scale_field_from_dict(EVEN_10), 4)
    assert tray.centre == pytest.approx((1925, 2230), abs=10)  # 1 mm
    assert _flat(tray.corners) == pytest.approx(_flat([(400, 400), (3450, 400), (3450, 4060), (400, 4060)]), abs=10)
    assert tray.edge is False


def test_two_touching_trays_in_one_blue_piece_are_cut_into_two_at_the_tray_size() -> None:
    """Two trays side by side with no gap, 6100 x 3660 px: the cut lies at x 400 + 3050 = 3450."""
    from npec_rig.tray_placement import find_outlines

    trays = find_outlines(_scene((1800, 1300), [(400, 400, 6500, 4060)]), scale_field_from_dict(EVEN_10), 4)
    assert sorted(t.centre for t in trays) == [pytest.approx((1925, 2230), abs=10), pytest.approx((4975, 2230), abs=10)]


def test_a_photo_with_no_blue_finds_no_trays() -> None:
    from npec_rig.tray_placement import find_outlines

    assert find_outlines(_scene(), scale_field_from_dict(EVEN_10), 4) == []


def test_a_tray_cut_off_by_the_photo_edge_is_cut_from_the_side_inside_the_photo() -> None:
    """A tray reaching 600 px past the west edge: 2450 px of it shows. Its outline is the tray's
    full 3050 px, measured from its east side (x 2450), so the centre is at x 2450 - 1525 = 925."""
    from npec_rig.tray_placement import find_outlines

    [tray] = find_outlines(_scene(boxes=[(0, 400, 2450, 4060)]), scale_field_from_dict(EVEN_10), 4)
    assert tray.centre == pytest.approx((925, 2230), abs=10)
    assert tray.edge is True


def test_only_the_tray_of_a_touching_block_that_reaches_the_photo_edge_is_marked_edge() -> None:
    """Two trays touching in one blue piece 5500 px wide, in a 7200 px photo, the west one running
    600 px off the west edge: the cut puts its outline at x -600 to 2450 and the east tray's at
    2450 to 5500, 1700 px clear of the east edge. The piece touches the edge, but only the west
    tray does. Marking the whole piece puts a false "partly outside the photo" on every tray of a
    touching block: all twelve on photo 319 carried it (#577)."""
    from npec_rig.tray_placement import find_outlines

    trays = find_outlines(_scene((1800, 1300), [(0, 400, 5500, 4060)]), scale_field_from_dict(EVEN_10), 4)
    assert sorted((round(t.centre[0], -2), t.edge) for t in trays) == [(900, True), (4000, False)]


def test_trays_cut_from_one_blue_piece_share_a_block_and_separate_pieces_do_not() -> None:
    """Two trays touching in one blue piece, and a third well away from them. The two share a
    block number; the lone one has its own. Which trays were cut from one piece is what says
    whether a grid cut can be trusted (#577)."""
    from npec_rig.tray_placement import find_outlines

    scene = _scene((2600, 1300), [(400, 400, 6500, 4060), (7400, 400, 10450, 4060)])
    trays = find_outlines(scene, scale_field_from_dict(EVEN_10), 4)
    blocks = {round(t.centre[0], -2): t.block for t in trays}
    assert len(blocks) == 3
    assert blocks[1900] == blocks[5000]
    assert blocks[8900] != blocks[1900]


# --- A block of touching trays re-cut from its tags (#577) ---------------------------------------
# One scene throughout: five trays at 10 px/mm, four of them touching in two rows of two, and a
# fifth to their left shifted down half a tray so it straddles the row boundary. This is the
# layout of production photo 319 (metrology log 55). The grid cut gives six cells for five trays
# and splits the odd one across two of them.

_OFF_GRID_TRAYS = [
    (0, 2230, 3050, 5890),      # the odd one, half a tray lower than the block beside it
    (3050, 400, 6100, 4060), (6100, 400, 9150, 4060),
    (3050, 4060, 6100, 7720), (6100, 4060, 9150, 7720),
]
_OFF_GRID_CENTRES = [(1525, 4060), (4575, 2230), (7625, 2230), (4575, 5890), (7625, 5890)]
# The tray wall, full-size px at 10 px/mm: 13 mm, the widest measured (review of #281).
_WALL_PX = 130


def _rim_scene(size, trays):
    """A grey quarter-size photo with each tray drawn as its lit rim, a band `_WALL_PX` wide
    inside its outline, as a real tray shows it. Trays drawn solid have no rim to settle on."""
    import numpy as np

    image = np.full((size[1], size[0], 3), 128, np.uint8)
    for x0, y0, x1, y1 in trays:
        image[round(y0 / 4):round(y1 / 4), round(x0 / 4):round(x1 / 4)] = TRAY_BLUE
    for x0, y0, x1, y1 in trays:
        image[round((y0 + _WALL_PX) / 4):round((y1 - _WALL_PX) / 4),
              round((x0 + _WALL_PX) / 4):round((x1 - _WALL_PX) / 4)] = (90, 70, 55)  # soil
    return image


def _off_grid_scene():
    return _rim_scene((2288, 2030), _OFF_GRID_TRAYS)


def _tag_in_cell_a1_of(centre):
    """The tag of a tray centred at `centre`, lying in its cell A1 at 10 px/mm: the offset
    `tray_placement.A1_TAG_TO_CENTRE_MM` read backwards for an untilted tray."""
    return centre[0] - 1040, centre[1] + 1416


def test_a_tray_off_the_grid_of_its_touching_neighbours_is_outlined_once_on_itself() -> None:
    """Production photo 319: the grid cut returns six outlines for five trays and splits the odd
    one across two of them, neither of which is the tray (metrology log 55). With a tag for every
    tray, the block is re-cut and each tray gets one outline on itself (#577)."""
    from npec_rig.tray_placement import find_outlines, recut_short_blocks

    scene, scale = _off_grid_scene(), scale_field_from_dict(EVEN_10)
    tags = [_tag_at(n, *_tag_in_cell_a1_of(c)) for n, c in enumerate(_OFF_GRID_CENTRES, start=1)]
    assert len(find_outlines(scene, scale, 4)) == 6  # the fault this fixes

    trays = recut_short_blocks(find_outlines(scene, scale, 4), tags, scene, scale, 4)
    assert len(trays) == 5
    # Found, as metrology log 20 scores it: one outline within 30 mm of the tray, 300 px here.
    assert [sum(math.dist(t.centre, c) <= 300 for t in trays) for c in _OFF_GRID_CENTRES] == [1] * 5


def test_a_tag_outside_the_block_makes_no_tray_there() -> None:
    """A tag that is not on a tray of the block -- lying on the table, or on a sheet -- must place
    nothing. Letting any tag place a tray put one in the gangway between two rows of trays, where
    the rims above and below made it score like a real tray (metrology log 56.8)."""
    from npec_rig.tray_placement import find_outlines, recut_short_blocks

    scene, scale = _rim_scene((2288, 2400), _OFF_GRID_TRAYS), scale_field_from_dict(EVEN_10)
    tags = [_tag_at(n, *_tag_in_cell_a1_of(c)) for n, c in enumerate(_OFF_GRID_CENTRES, start=1)]
    stray = _tag_at(99, 1000, 9000)  # bare table, well below the block and its slack

    without = recut_short_blocks(find_outlines(scene, scale, 4), tags, scene, scale, 4)
    with_stray = recut_short_blocks(find_outlines(scene, scale, 4), [*tags, stray], scene, scale, 4)
    assert len(with_stray) == len(without) == 5
    assert all(math.dist(t.centre, stray.centre) > 300 for t in with_stray)


def test_a_block_with_a_tag_for_every_outline_is_left_exactly_as_the_grid_cut_had_it() -> None:
    """The re-cut runs only where the grid cut cannot be trusted. Two touching trays with a tag in
    each are not short of tags, so nothing is touched (#577)."""
    from npec_rig.tray_placement import find_outlines, recut_short_blocks

    scene, scale = _rim_scene((1800, 1300), [(400, 400, 3450, 4060), (3450, 400, 6500, 4060)]), scale_field_from_dict(EVEN_10)
    outlines = find_outlines(scene, scale, 4)
    assert len(outlines) == 2
    tags = [_tag_at(n, *_tag_in_cell_a1_of(o.centre)) for n, o in enumerate(outlines, start=1)]
    assert recut_short_blocks(outlines, tags, scene, scale, 4) == outlines


def test_no_tray_tag_at_all_leaves_the_outlines_alone() -> None:
    """Trays under clear lids and calibration stills read no tray tag (metrology log 56.7). With
    nothing to re-cut from, the app's own outlines come back unchanged (#577)."""
    from npec_rig.tray_placement import find_outlines, recut_short_blocks

    scene, scale = _off_grid_scene(), scale_field_from_dict(EVEN_10)
    outlines = find_outlines(scene, scale, 4)
    assert recut_short_blocks(outlines, [], scene, scale, 4) == outlines


def test_a_second_tag_on_one_tray_does_not_make_a_second_tray_there() -> None:
    """Two tags inside one tray happen: a spare tag card laid on a tray, or a tray tagged twice
    (`name_trays` already handles it). Placing one tray per tag would put the same plants on two
    trays, which `find_outlines` guards against with `MAX_OVERLAP` (#577)."""
    from npec_rig.tray_placement import find_outlines, recut_short_blocks

    scene, scale = _off_grid_scene(), scale_field_from_dict(EVEN_10)
    tags = [_tag_at(n, *_tag_in_cell_a1_of(c)) for n, c in enumerate(_OFF_GRID_CENTRES, start=1)]
    spare = _tag_at(98, tags[0].centre[0] + 1000, tags[0].centre[1])  # 100 mm along the same tray

    assert len(recut_short_blocks(find_outlines(scene, scale, 4), [*tags, spare], scene, scale, 4)) == 5


@pytest.mark.parametrize("tag_id, centre", [
    (76, (3150, 3760)), (150, (1925, 2230)),  # corner bolt or legacy centre mounting
    (151, (3150, 3760)), (225, (3150, 3760)),  # one well, corner bolt
    (226, (1925, 2230)), (250, (1925, 2230)),  # disc in a pot
    (251, (3400, 2000)), (299, (3400, 2000)), (0, (1925, 2230)),  # edge tabs or legacy ID
])
def test_a_tag_without_an_a1_cell_cannot_displace_two_touching_trays(tag_id, centre) -> None:
    # The second tag is hidden. Neither tray provides a known offset from A1.
    from npec_rig.tray_placement import BLOCK_SUSPECT, find_outlines, name_trays, recut_short_blocks

    scene = _rim_scene((1800, 1300), [(400, 400, 3450, 4060), (3450, 400, 6500, 4060)])
    scale = scale_field_from_dict(EVEN_10)
    outlines = find_outlines(scene, scale, 4)
    tags = [_tag_at(tag_id, *centre)]
    trays = name_trays(recut_short_blocks(outlines, tags, scene, scale, 4), tags)

    [first, second] = sorted(trays, key=lambda t: t.centre[0])
    assert (first.tray_id, second.tray_id) == (tag_id, None)
    assert first.centre == pytest.approx((1925, 2230), abs=10)
    assert second.centre == pytest.approx((4975, 2230), abs=10)
    assert all(BLOCK_SUSPECT in t.warnings for t in trays)


def test_a_tray_is_found_at_the_calibrations_scale_where_it_lies() -> None:
    """At 5 px/mm a tray is 1525 x 1830 px. Drawn that size it is one tray; at 10 px/mm it would
    be under half a tray and not a tray at all."""
    from npec_rig.tray_placement import find_outlines

    small = _scene(boxes=[(400, 400, 1925, 2230)])
    assert len(find_outlines(small, scale_field_from_dict({**EVEN_10, "mean_px_per_mm": 5.0}), 4)) == 1
    assert find_outlines(small, scale_field_from_dict(EVEN_10), 4) == []


# Real stills at a quarter of full size, with answers from outside the finder: Aaron's held-out
# inspection, the rig's tag placement where he accepted it, corners marked by eye
# (tests/fixtures/trays/blue-finder/README.md).
BLUE_FIXTURES = Path(__file__).parent / "fixtures" / "trays" / "blue-finder"
BLUE_EXPECTED = json.loads((BLUE_FIXTURES / "expected.json").read_text())["fixtures"]


def _fixture_outlines(name: str):
    import numpy as np
    from PIL import Image

    from npec_rig.tray_placement import find_outlines

    fixture = BLUE_EXPECTED[name]
    with Image.open(BLUE_FIXTURES / f"{name}.jpg") as image:
        rgb = np.asarray(image.convert("RGB"))
    return find_outlines(rgb, scale_field_from_dict(fixture["scale_field"]), fixture["factor"])


# Fixtures the blue finder is expected to get right on its own. `off-grid-tray` is not one: its
# whole point is that the grid cut splits a tray, which the re-cut then puts right (#577).
BLUE_ONLY = sorted(n for n, f in BLUE_EXPECTED.items() if f.get("method") != "recut")


@pytest.mark.parametrize("name", BLUE_ONLY)
def test_every_tray_in_a_real_still_is_found_once(name: str) -> None:
    assert len(_fixture_outlines(name)) == BLUE_EXPECTED[name]["count"]


@pytest.mark.parametrize("name", sorted(n for n in BLUE_ONLY if BLUE_EXPECTED[n]["trays"]))
def test_each_tray_found_in_a_real_still_lies_within_30_mm_of_its_known_centre(name: str) -> None:
    """30 mm, as in #328. A tray only partly in the photo is left out: its outline is the tray's
    full size from its side inside the photo, not the visible part that was marked."""
    import math

    fixture = BLUE_EXPECTED[name]
    scale = scale_field_from_dict(fixture["scale_field"])
    found = [o.centre for o in _fixture_outlines(name)]
    for tray in fixture["trays"]:
        if tray.get("partial"):
            continue
        x, y = tray["centre_px"]
        nearest = min(math.dist((x, y), c) for c in found) / scale.px_per_mm(x, y)
        assert nearest <= fixture["centre_tolerance_mm"], f"{tray.get('tray_id', tray.get('name'))}: {nearest:.1f} mm"


@pytest.mark.parametrize("name", sorted(n for n in BLUE_ONLY if BLUE_EXPECTED[n]["trays"] and "tray_id" in BLUE_EXPECTED[n]["trays"][0]))
def test_each_tray_tag_in_a_real_still_names_the_tray_it_lies_on(name: str) -> None:
    import math

    from npec_rig.tray_placement import name_trays

    fixture = BLUE_EXPECTED[name]
    scale = scale_field_from_dict(fixture["scale_field"])
    tags = [TagDetection(t["tag_id"], tuple(tuple(c) for c in t["corners"]), tuple(t["centre"])) for t in fixture["tags"]]
    trays = name_trays(_fixture_outlines(name), tags)
    assert {t.found for t in trays} == {"photo + tag"}
    named = {t.tray_id: t for t in trays}
    assert sorted(named) == sorted(t["tray_id"] for t in fixture["trays"])
    for tray in fixture["trays"]:
        x, y = tray["centre_px"]
        assert math.dist((x, y), named[tray["tray_id"]].centre) / scale.px_per_mm(x, y) <= 30, f"tray {tray['tray_id']}"


# --- Cells placed from the tray's outline and tag (#364) ------------------------------------------
# Worked by hand at an even 10 px/mm, from reference/trays.md. 4 x 5: cell opening 59.5 mm
# (callipers), centres 69.7 mm apart (59.5 + a 10.2 mm wall), grid centred in the tray.
# The tray of `_box_outline(1000, 500)` is centred at (2525, 2330) px.


def _named(outline, tag):
    from npec_rig.tray_placement import name_trays

    [tray] = name_trays([outline], [tag])
    return tray


def test_a_4x5_tray_with_its_tag_at_the_south_west_has_a1_there_and_d5_at_the_north_east() -> None:
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import place_cells

    # A1's centre: 1.5 pitches west (1045.5 px) and 2 pitches south (1394 px) of the tray centre.
    tag = _tag_at(4, 1479.5, 3724.0)
    cells = {c.name: c for c in place_cells(_named(_box_outline(1000, 500), tag), tag, scale_field_from_dict(EVEN_10))}
    assert sorted(cells) == sorted(f"{col}{row}" for col in "ABCD" for row in range(1, 6))
    assert cells["A1"].centre == pytest.approx((1479.5, 3724.0))
    assert cells["D5"].centre == pytest.approx((3570.5, 936.0))
    assert cells["B3"].centre == pytest.approx((2176.5, 2330.0))
    assert cells["D1"].centre == pytest.approx((3570.5, 3724.0))
    # The opening, 595 px square, around A1's centre.
    assert _flat(cells["A1"].corners) == pytest.approx(_flat([(1182.0, 3426.5), (1777.0, 3426.5), (1777.0, 4021.5), (1182.0, 4021.5)]))
    assert cells["A1"].holds == "tag"
    assert {c.holds for n, c in cells.items() if n != "A1"} == {"plant"}


def test_a_4x5_tray_turned_round_has_a1_at_the_north_east_and_d5_at_the_south_west() -> None:
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import place_cells

    tag = _tag_at(4, 3570.5, 936.0)
    cells = {c.name: c for c in place_cells(_named(_box_outline(1000, 500), tag), tag, scale_field_from_dict(EVEN_10))}
    assert cells["A1"].centre == pytest.approx((3570.5, 936.0))
    assert cells["D5"].centre == pytest.approx((1479.5, 3724.0))
    # Column A runs along the east side when A1 is at the north-east.
    assert cells["A5"].centre == pytest.approx((3570.5, 3724.0))


def test_a_4x5_tray_tilted_10_degrees_has_its_cells_turned_with_it() -> None:
    import math

    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import TrayOutline, place_cells

    t = math.radians(10)
    turn = lambda dx, dy: (2525 + dx * math.cos(t) - dy * math.sin(t), 2330 + dx * math.sin(t) + dy * math.cos(t))  # noqa: E731
    outline = TrayOutline(
        corners=tuple(turn(a * 1525, b * 1830) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))),
        centre=(2525.0, 2330.0), tilt_deg=10.0, edge=False,
    )
    # A1's offset (-1045.5, 1394) px turned 10 degrees clockwise on the photo, worked by hand:
    # x = -1045.5 cos 10 - 1394 sin 10 = -1271.68, y = -1045.5 sin 10 + 1394 cos 10 = 1191.27.
    tag = _tag_at(4, 1253.32, 3521.27)
    cells = {c.name: c for c in place_cells(_named(outline, tag), tag, scale_field_from_dict(EVEN_10))}
    assert cells["A1"].centre == pytest.approx((1253.32, 3521.27), abs=0.01)
    assert cells["D5"].centre == pytest.approx((3796.68, 1138.73), abs=0.01)


# --- A tag that has left cell A1 (#391) -----------------------------------------------------------


def test_a_tag_in_cell_a1s_opening_is_not_outside_it() -> None:
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import place_cells, tag_inside_cell

    tag = _tag_at(5, 1479.5, 3724.0)  # A1's centre, as above
    cells = {c.name: c for c in place_cells(_named(_box_outline(1000, 500), tag), tag, scale_field_from_dict(EVEN_10))}
    assert tag_inside_cell(cells["A1"], tag) is True


def test_a_tag_past_cell_a1s_opening_is_outside_it() -> None:
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import place_cells, tag_inside_cell

    # A1's opening reaches 297.5 px either side of its centre (the test above): a tag 310 px east
    # of it has crossed the printed line, though still well short of the next cell.
    tag = _tag_at(5, 1479.5 + 310, 3724.0)
    cells = {c.name: c for c in place_cells(_named(_box_outline(1000, 500), tag), tag, scale_field_from_dict(EVEN_10))}
    assert tag_inside_cell(cells["A1"], tag) is False


def test_tag_corner_tells_apart_a_single_axis_move_but_not_the_opposite_corner() -> None:
    """A1, D1, A5 and D5's tag positions, worked by hand in the test above and in
    `test_a_4x5_tray_turned_round_has_a1_at_the_north_east_and_d5_at_the_south_west`. A move from
    A1 to D1 (across the short side) or to A5 (along the long side) changes one sign; a move to
    the diagonally opposite corner D5 changes both, the same as the whole tray turned round (#391)."""
    from npec_rig.tray_placement import tag_corner

    outline = _box_outline(1000, 500).corners
    a1, d1, a5, d5 = (tag_corner(outline, _tag_at(5, x, y)) for x, y in (
        (1479.5, 3724.0), (3570.5, 3724.0), (1479.5, 936.0), (3570.5, 936.0),
    ))
    assert d1 == (not a1[0], a1[1])
    assert a5 == (a1[0], not a1[1])
    assert d5 == (not a1[0], not a1[1])


def test_a_2x2_tray_has_four_pots_named_from_the_south_west_of_the_photo() -> None:
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import place_cells

    # Aaron, 2026-11-06: holes 106 mm (tape measure), central divisions 32 mm across the short side
    # and 58.5 mm along the long side, grid centred in the tray; pots 108.93 mm (callipers, mean of
    # 4). Cell centres 16 + 53 = 69 mm east-west and 29.25 + 53 = 82.25 mm north-south of the
    # tray centre. This test puts the tag in the middle (IDs 76 to 150); real 2x2 tags are bolted
    # to a corner (Aaron, 2026-11-29), which the placement does not use.
    tag = _tag_at(80, 2525.0, 2330.0)
    cells = {c.name: c for c in place_cells(_named(_box_outline(1000, 500), tag), tag, scale_field_from_dict(EVEN_10))}
    assert sorted(cells) == ["A1", "A2", "B1", "B2"]
    assert cells["A1"].centre == pytest.approx((1835.0, 3152.5))
    assert cells["B1"].centre == pytest.approx((3215.0, 3152.5))
    assert cells["A2"].centre == pytest.approx((1835.0, 1507.5))
    assert cells["B2"].centre == pytest.approx((3215.0, 1507.5))
    # The pot, 1089.3 px square.
    xs, ys = zip(*cells["A1"].corners, strict=True)
    assert (max(xs) - min(xs), max(ys) - min(ys)) == pytest.approx((1089.3, 1089.3))
    assert {c.holds for c in cells.values()} == {"plant"}


def test_a_1x1_tray_has_no_cells_placed() -> None:
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import place_cells

    tag = _tag_at(160, 1300.0, 900.0)
    assert place_cells(_named(_box_outline(1000, 500), tag), tag, scale_field_from_dict(EVEN_10)) == []


def _tag_turned(tag_id: int, x: float, y: float, deg: float) -> TagDetection:
    """A 400 px tag at (x, y), turned `deg` clockwise on the photo from lying with its top north;
    corners top-left, top-right, bottom-right, bottom-left in its own frame, as the detector gives."""
    import math

    t = math.radians(deg)
    corners = tuple(
        (x + dx * math.cos(t) - dy * math.sin(t), y + dx * math.sin(t) + dy * math.cos(t))
        for dx, dy in ((-200, -200), (200, -200), (200, 200), (-200, 200))
    )
    return TagDetection(tag_id, corners, (x, y))


@pytest.mark.parametrize("glued_deg", [0.0, 45.0, 100.0])
def test_a_2x2_trays_a1_is_its_south_west_pot_in_its_first_photo_and_follows_the_tray_when_turned(glued_deg: float) -> None:
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import a1_bearing_deg, place_cells

    scale = scale_field_from_dict(EVEN_10)
    # First photo: the tag glued at any angle; A1 is the pot at the photo's south-west.
    first_tag = _tag_turned(80, 2525.0, 2330.0, glued_deg)
    first_tray = _named(_box_outline(1000, 500), first_tag)
    first = place_cells(first_tray, first_tag, scale)
    assert {c.name: c.centre for c in first}["A1"] == pytest.approx((1835.0, 3152.5))
    bearing = a1_bearing_deg(first_tray, first_tag, first)
    # Later photo, tray not turned: A1 stays.
    cells = {c.name: c.centre for c in place_cells(first_tray, first_tag, scale, a1_bearing_deg=bearing)}
    assert cells["A1"] == pytest.approx((1835.0, 3152.5))
    # Later photo, the tray turned round (its tag with it): A1 is now the north-east pot.
    turned_tag = _tag_turned(80, 2525.0, 2330.0, glued_deg + 180)
    turned = {c.name: c.centre for c in place_cells(_named(_box_outline(1000, 500), turned_tag), turned_tag, scale, a1_bearing_deg=bearing)}
    assert turned["A1"] == pytest.approx((3215.0, 1507.5))
    assert turned["B2"] == pytest.approx((1835.0, 3152.5))
    assert turned["B1"] == pytest.approx((1835.0, 1507.5))


@pytest.mark.parametrize("tilt_deg", [-0.3, 0.3])
def test_a_2x2_tray_lying_landscape_in_its_first_photo_has_a1_at_the_south_west_pot(tilt_deg: float) -> None:
    """Review of #374: with the tray turned 90 degrees, a fraction of a degree of tilt must not
    decide which pot is A1. Tray 3660 x 3050 px centred at (2830, 2025): its long side runs east,
    so the pots lie 82.25 mm east and west and 69 mm north and south of the centre; the
    south-west pot is at (2007.5, 2715)."""
    import math

    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import TrayOutline, place_cells

    t = math.radians(tilt_deg)
    turn = lambda dx, dy: (2830 + dx * math.cos(t) - dy * math.sin(t), 2025 + dx * math.sin(t) + dy * math.cos(t))  # noqa: E731
    outline = TrayOutline(
        corners=tuple(turn(a * 1830, b * 1525) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))),
        centre=(2830.0, 2025.0), tilt_deg=tilt_deg, edge=False,
    )
    tag = _tag_turned(80, 2830.0, 2025.0, 30.0)
    cells = {c.name: c.centre for c in place_cells(_named(outline, tag), tag, scale_field_from_dict(EVEN_10))}
    assert cells["A1"] == pytest.approx((2007.5, 2715.0), abs=20)


def test_where_a_tag_lies_on_its_tray_reads_the_same_when_the_tray_is_turned_with_it() -> None:
    """#385: a tag glued to its tray keeps its place on the tray whichever way the tray is turned.
    Worked example, 10 px per mm: a portrait tray centred at (2525, 2330) with its tag 30 mm east
    of the centre and its top to the north. The tray's centre is 30 mm to the tag's left, and the
    tray's long side runs along the tag's top (0 degrees). Turned 90 degrees clockwise together,
    the tag lies 30 mm south of the centre with its top to the east, on a landscape tray."""
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import TrayOutline, tag_on_tray

    scale = scale_field_from_dict(EVEN_10)
    tag = _tag_turned(80, 2825.0, 2330.0, 0.0)
    placed = tag_on_tray(_named(_box_outline(1000, 500), tag), tag, scale)
    assert placed.centre_mm == pytest.approx((-30.0, 0.0), abs=1e-6)
    assert placed.long_side_deg == pytest.approx(0.0, abs=1e-6)

    landscape = TrayOutline(
        corners=((695.0, 805.0), (4355.0, 805.0), (4355.0, 3855.0), (695.0, 3855.0)),
        centre=(2525.0, 2330.0), tilt_deg=0.0, edge=False,
    )
    turned_tag = _tag_turned(80, 2525.0, 2630.0, 90.0)
    turned = tag_on_tray(_named(landscape, turned_tag), turned_tag, scale)
    assert turned.centre_mm == pytest.approx((-30.0, 0.0), abs=1e-6)
    assert turned.long_side_deg % 180 == pytest.approx(0.0, abs=1e-6)


def test_a_tag_turned_on_its_tray_reads_differently_on_it() -> None:
    """#385, tray 81 of development experiment 3: its tag turned about 83 degrees on the tray.
    Worked example, the tray of the test above standing still, 10 px per mm: the tray's centre lies
    30 mm from the tag at bearing 270 degrees. With the tag's top turned to 83 degrees, the centre
    is at 187 degrees from it: 30 sin 187 = -3.656 mm right, 30 cos 187 = -29.776 mm up, and the
    long side (0 or 180 degrees) at 180 - 83 = 97 degrees from its top. Turned 180 degrees in
    place, the tag reads the centre 30 mm to its right with the long side unchanged: a tag lying
    off the tray's centre shows a half turn by where the centre is, not by the long side."""
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import tag_on_tray

    scale = scale_field_from_dict(EVEN_10)
    tag = _tag_turned(80, 2825.0, 2330.0, 83.0)
    placed = tag_on_tray(_named(_box_outline(1000, 500), tag), tag, scale)
    assert placed.centre_mm == pytest.approx((-3.656, -29.776), abs=0.001)
    assert placed.long_side_deg == pytest.approx(97.0, abs=1e-6)

    half = _tag_turned(80, 2825.0, 2330.0, 180.0)
    turned = tag_on_tray(_named(_box_outline(1000, 500), half), half, scale)
    assert turned.centre_mm == pytest.approx((30.0, 0.0), abs=1e-6)
    assert turned.long_side_deg % 180 == pytest.approx(0.0, abs=1e-6)


def test_a_tray_with_no_outline_has_no_tag_place() -> None:
    from npec_rig.calibration import scale_field_from_dict
    from npec_rig.tray_placement import name_trays, tag_on_tray

    tag = _tag_turned(80, 2825.0, 2330.0, 0.0)
    [tray] = name_trays([], [tag])
    assert tray.outline is None
    assert tag_on_tray(tray, tag, scale_field_from_dict(EVEN_10)) is None


def _fixture_recut(name: str):
    import numpy as np
    from PIL import Image

    from npec_rig.tags import TagDetection
    from npec_rig.tray_placement import find_outlines, recut_short_blocks

    fixture = BLUE_EXPECTED[name]
    with Image.open(BLUE_FIXTURES / f"{name}.jpg") as image:
        rgb = np.asarray(image.convert("RGB"))
    scale = scale_field_from_dict(fixture["scale_field"])
    tags = [TagDetection(t["tag_id"], tuple(map(tuple, t["corners"])), tuple(t["centre"]))
            for t in fixture["tags"]]
    outlines = find_outlines(rgb, scale, fixture["factor"])
    return outlines, recut_short_blocks(outlines, tags, rgb, scale, fixture["factor"]), fixture, scale


def test_the_off_grid_tray_still_is_split_by_the_grid_cut_and_put_right_by_the_re_cut() -> None:
    """Production photo 319 of 2026-11-27: eleven trays, the grid cut returns twelve outlines and
    splits the one lying off the block's grid (metrology log 55). Expected centres come from
    production's own readings for the ten regular trays and from the tray marked by eye for the
    odd one, never from a finder (#577)."""
    outlines, trays, fixture, scale = _fixture_recut("off-grid-tray")
    assert len(outlines) == 12  # the fault
    assert len(trays) == fixture["count"] == 11

    for tray in fixture["trays"]:
        x, y = tray["centre_px"]
        nearest = min(math.dist((x, y), t.centre) for t in trays) / scale.px_per_mm(x, y)
        assert nearest <= fixture["centre_tolerance_mm"], f"tray {tray['tray_id']}: {nearest:.1f} mm"


def test_the_grid_cut_alone_puts_no_outline_on_the_off_grid_tray() -> None:
    """What the re-cut is for: the app's own outlines miss that tray by about 170 to 200 mm
    (metrology log 55), so this is not a tie the re-cut merely improves on."""
    outlines, _trays, fixture, scale = _fixture_recut("off-grid-tray")
    x, y = next(t["centre_px"] for t in fixture["trays"] if t["tray_id"] == 27)
    nearest = min(math.dist((x, y), o.centre) for o in outlines) / scale.px_per_mm(x, y)
    assert nearest > 150.0


def test_a_re_cut_tray_that_reaches_the_photo_edge_still_says_so() -> None:
    """Production photo 319: the block of trays meets the frame, and the grid cut marks the
    outlines there "partly outside the photo". A re-cut tray that loses the mark has its area
    reported as if the whole tray were in the picture, and the overlay and the time lapse stop
    saying otherwise (#577)."""
    outlines, trays, _fixture, _scale = _fixture_recut("off-grid-tray")
    assert sum(o.edge for o in outlines) > 0
    assert sum(t.edge for t in trays) > 0
