"""Per-frame drawing of the bird's-eye video (hand-placed tracks on a blank base map)."""

import cv2
import numpy as np

from safetrajai.collision.conflict.bev import CLASS_COLORS_BGR, BevTrack, bev_scale, draw_bev_frame

BLANK = np.zeros((300, 300, 3), dtype=np.uint8)


def track(class_name="car", track_id=1, frames=(1, 2, 3), xy=((120, 200), (160, 200), (200, 200)), speed=(np.nan,) * 3):
    return BevTrack(class_name, track_id, np.array(frames), np.array(xy, dtype=float), np.array(speed, dtype=float))


def draw(tracks, frame, scale=1.0, tail_frames=10, image=BLANK):
    return draw_bev_frame(image, scale, frame, tracks, tail_frames)


def test_every_class_has_its_own_colour() -> None:
    assert len(set(CLASS_COLORS_BGR.values())) == len(CLASS_COLORS_BGR) == 6


def test_scale_never_enlarges_and_fits_the_longest_side() -> None:
    assert bev_scale((1280, 1280), 960) == 0.75
    assert bev_scale((1280, 640), 640) == 0.5
    assert bev_scale((400, 300), 960) == 1.0


def test_current_position_trail_and_class_colour() -> None:
    image = draw([track()], frame=3)

    assert tuple(image[200, 200]) == CLASS_COLORS_BGR["car"]          # current position
    assert tuple(image[200, 180]) == CLASS_COLORS_BGR["car"]          # on the trail between frame 2 and 3
    assert tuple(image[200, 140]) == CLASS_COLORS_BGR["car"]          # on the trail between frame 1 and 2


def test_the_tail_only_reaches_back_tail_frames() -> None:
    image = draw([track()], frame=3, tail_frames=1)

    assert tuple(image[200, 180]) == CLASS_COLORS_BGR["car"]          # frame 2 -> 3 is inside the tail
    assert tuple(image[200, 140]) == (0, 0, 0)                        # frame 1 -> 2 is outside


def test_a_track_is_not_drawn_outside_its_frames() -> None:
    quiet = draw([], frame=9)

    assert np.array_equal(draw([track()], frame=9), quiet)
    assert np.array_equal(draw([track(frames=(5, 6, 7))], frame=3), draw([], frame=3))


def test_coordinates_are_scaled_with_the_image() -> None:
    small = np.zeros((150, 150, 3), dtype=np.uint8)

    image = draw([track(xy=((100, 200), (150, 200), (240, 160)))], frame=3, scale=0.5, image=small)

    assert tuple(image[80, 120]) == CLASS_COLORS_BGR["car"]
    assert tuple(image[100, 60]) == CLASS_COLORS_BGR["car"]          # trail segment (50,100)-(75,100) after scaling


def test_speed_is_written_only_when_known() -> None:
    known = draw([track(speed=(np.nan, np.nan, 36.0))], frame=3)
    unknown = draw([track()], frame=3)

    assert not np.array_equal(known, unknown)
    assert np.array_equal(known[:, :190], unknown[:, :190])           # text sits right of the marker, nothing else differs


def test_input_image_is_not_modified_and_the_legend_stays_in_the_corner() -> None:
    before = BLANK.copy()

    image = draw([], frame=1)

    assert np.array_equal(BLANK, before)
    assert image[:100, :100].any()                                    # legend, top-left
    assert not image[100:, 100:].any()


def _two_cars():
    upper = track(track_id=1)                                                 # y = 200
    lower = track(track_id=2, xy=((120, 250), (160, 250), (200, 250)))        # y = 250
    return [upper, lower]


def test_event_link_is_drawn_only_between_its_start_and_end_frame() -> None:
    from safetrajai.collision.conflict.bev import BevEvent

    cars = _two_cars()
    event = BevEvent(start_frame=2, end_frame=3, i=0, j=1)

    with_link = draw_bev_frame(BLANK, 1.0, 3, cars, 10, events=[event])
    before = draw_bev_frame(BLANK, 1.0, 1, cars, 10, events=[event])

    assert tuple(with_link[225, 200]) == (0, 0, 255)                          # between the two positions at frame 3
    assert np.array_equal(before, draw_bev_frame(BLANK, 1.0, 1, cars, 10))    # frame 1 is before the event
    assert np.array_equal(draw_bev_frame(BLANK, 1.0, 3, cars, 10, events=[BevEvent(1, 2, 0, 1)]),
                          draw_bev_frame(BLANK, 1.0, 3, cars, 10))             # frame 3 is after it


def _counting():
    from safetrajai.collision.conflict.bev import BevCounting, BevCountingLine
    from safetrajai.collision.counting.crossing import Crossing

    line = BevCountingLine("gate", (100.0, 100.0), (250.0, 100.0), "down", "up")
    crossings = (Crossing("gate", "forward", "car", 1, 2), Crossing("gate", "forward", "car", 2, 3),
                 Crossing("gate", "backward", "car", 3, 3))
    return BevCounting((line,), crossings)


def test_cumulative_counts_follow_the_frames() -> None:
    from safetrajai.collision.conflict.bev import cumulative_counts

    counting = _counting()

    assert cumulative_counts(counting, 1) == {("gate", "forward"): 0, ("gate", "backward"): 0}
    assert cumulative_counts(counting, 2) == {("gate", "forward"): 1, ("gate", "backward"): 0}
    assert cumulative_counts(counting, 3) == {("gate", "forward"): 2, ("gate", "backward"): 1}


def test_counting_lines_and_panel_are_drawn_only_with_counting() -> None:
    plain = draw_bev_frame(BLANK, 1.0, 1, [], 10)
    first = draw_bev_frame(BLANK, 1.0, 1, [], 10, counting=_counting())
    later = draw_bev_frame(BLANK, 1.0, 3, [], 10, counting=_counting())

    assert tuple(first[100, 200]) == (0, 255, 255)                            # the line itself, yellow
    assert not np.array_equal(first[:60, 150:], plain[:60, 150:])             # the panel, top-right
    assert not np.array_equal(first[:60, 150:], later[:60, 150:])             # its numbers changed
    assert np.array_equal(first[100:, :], later[100:, :])                      # nothing else moved
    assert np.array_equal(draw_bev_frame(BLANK, 1.0, 1, [], 10, counting=None), plain)


def test_counting_line_is_scaled_with_the_image() -> None:
    small = np.zeros((150, 150, 3), dtype=np.uint8)

    image = draw_bev_frame(small, 0.5, 1, [], 10, counting=_counting())

    assert tuple(image[50, 100]) == (0, 255, 255)


# --- blind area (F4d) --------------------------------------------------------------------------------------------

GRAY = np.full((300, 300, 3), 100, dtype=np.uint8)
SHADOW = np.array([(100, 150), (200, 150), (200, 250), (100, 250)], dtype=float)


def blind(frames_with_shadow=(3,)):
    from safetrajai.collision.conflict.bev import BevBlindArea

    roi = np.zeros((300, 300), dtype=bool)
    roi[:, 150:] = True                                   # the ROI is the right half of the map
    return BevBlindArea(viewpoint=(150.0, 280.0), roi=roi, shadows={f: (SHADOW,) for f in frames_with_shadow})


def test_blind_area_darkens_the_shadow_inside_the_roi_only() -> None:
    image = draw_bev_frame(GRAY, 1.0, 3, [], 10, blind=blind())

    assert image[200, 175].max() < 100                    # shadow and ROI
    assert tuple(image[200, 125]) == (100, 100, 100)      # shadow outside the ROI
    assert tuple(image[270, 250]) == (100, 100, 100)      # inside the ROI, no shadow


def test_blind_area_marks_the_viewpoint_on_every_frame() -> None:
    plain = draw_bev_frame(GRAY, 1.0, 9, [], 10)
    shown = draw_bev_frame(GRAY, 1.0, 9, [], 10, blind=blind())

    assert not np.array_equal(plain, shown)
    assert not np.array_equal(plain[270:, 140:160], shown[270:, 140:160])
    assert np.array_equal(plain[:260], shown[:260])       # no shadow at frame 9: only the marker differs


def test_without_blind_area_the_frame_is_unchanged() -> None:
    assert np.array_equal(draw_bev_frame(GRAY, 1.0, 3, [], 10), draw_bev_frame(GRAY, 1.0, 3, [], 10, blind=None))


def test_blind_area_is_scaled_with_the_video(tmp_path) -> None:
    from safetrajai.collision.conflict.bev import write_bev_video
    from safetrajai.collision.conflict.config import BevVideoConfig

    out_path = tmp_path / "bev.mp4"
    info = write_bev_video(out_path, GRAY, [track()], BevVideoConfig(enabled=True, max_side_px=150), 5.0, blind=blind())
    capture = cv2.VideoCapture(str(out_path))
    frames = [capture.read()[1] for _ in range(3)]
    capture.release()

    assert info["size"] == [150, 150]
    assert frames[2][120, 88].max() < 100                 # (175, 240) at half size is in the ROI and the shadow
    assert abs(int(frames[2][120, 62].mean()) - 100) < 12    # (125, 240) is outside the ROI (codec noise only)


# --- label placement -----------------------------------------------------------------------------------------

def test_a_free_label_stays_at_its_default_position() -> None:
    from safetrajai.collision.conflict.bev import place_label

    assert place_label((50, 100), (40, 10), [], (300, 300)) == (50, 100)


def test_a_label_over_another_moves_away_until_it_is_free() -> None:
    from safetrajai.collision.conflict.bev import place_label

    placed = []
    first = place_label((50, 100), (40, 10), placed, (300, 300))
    placed.append((first[0], first[1] - 10, first[0] + 40, first[1]))
    second = place_label((50, 100), (40, 10), placed, (300, 300))

    assert second != first
    assert second[1] - 10 >= first[1] or second[1] <= first[1] - 10      # the two boxes do not overlap vertically


def test_many_labels_at_one_spot_never_overlap_and_stay_inside_the_image() -> None:
    from safetrajai.collision.conflict.bev import place_label

    placed = []
    for _ in range(5):
        x, y = place_label((50, 100), (40, 10), placed, (300, 300))
        box = (x, y - 10, x + 40, y)
        assert all(box[2] <= p[0] or p[2] <= box[0] or box[3] <= p[1] or p[3] <= box[1] for p in placed)
        assert 0 <= box[1] and box[3] <= 300
        placed.append(box)


def test_two_vehicles_at_the_same_spot_both_keep_a_readable_label() -> None:
    def text_pixels(image, class_name):
        return int(np.count_nonzero(np.all(image[:, 215:] == CLASS_COLORS_BGR[class_name], axis=2)))   # right of the dots

    one = track("car", 1, speed=(36.0,) * 3)
    two = track("bus", 2, speed=(36.0,) * 3)
    alone = {c: text_pixels(draw([t], frame=3), c) for c, t in (("car", one), ("bus", two))}
    both = draw([one, two], frame=3)

    assert text_pixels(both, "car") >= 0.9 * alone["car"]
    assert text_pixels(both, "bus") >= 0.9 * alone["bus"]


def test_roi_outline_is_drawn_at_the_scaled_position() -> None:
    from safetrajai.collision.conflict.bev import ROI_OUTLINE_BGR

    outline = np.array([[40, 40], [240, 40], [240, 240], [40, 240]], dtype=float)
    image = draw_bev_frame(BLANK, 0.5, 1, [track()], 10, roi_outline=outline)

    assert tuple(image[120, 70]) == ROI_OUTLINE_BGR         # bottom edge (y=240 -> 120); the top edge sits under the legend
    assert tuple(image[70, 120]) == ROI_OUTLINE_BGR         # right edge (x=240 -> 120)
    assert tuple(image[110, 110]) == (0, 0, 0)              # inside stays untouched


def test_no_roi_outline_by_default() -> None:
    from safetrajai.collision.conflict.bev import ROI_OUTLINE_BGR

    image = draw([track()], frame=1)

    below_legend = image[100:]
    assert not (below_legend == np.array(ROI_OUTLINE_BGR, dtype=np.uint8)).all(axis=2).any()
