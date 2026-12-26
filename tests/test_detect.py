import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import detect  # noqa: E402
import utils  # noqa: E402


@pytest.fixture(scope="module")
def spots():
    mask = cv2.imread(str(ROOT / "mask_1920_1080.png"), cv2.IMREAD_GRAYSCALE)
    return utils.get_parking_spots_bboxes(cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S))


def test_mask_gives_396_spots(spots):
    # crop_cars.py slot numbers index this list; a different count means the labels point at the wrong spots
    assert len(spots) == 396


@pytest.mark.parametrize("folder, expected", [("empty", utils.EMPTY), ("non_empty", utils.NOT_EMPTY)])
def test_classifier_class_mapping(folder, expected):
    # Catches an inverted class index (train.py sorts folders: 0 = empty). One crop per slot, first frame.
    files = sorted((ROOT / "data" / folder).glob("*_frame_0.jpg"))
    assert files
    preds = [utils.empty_or_not(cv2.imread(str(f))) for f in files]
    assert np.mean([p == expected for p in preds]) > 0.9


@pytest.fixture(scope="module")
def first_frame():
    video = cv2.VideoCapture(str(ROOT / "parking_1920_1080.mp4"))
    ok, frame = video.read()
    video.release()
    assert ok
    return frame


def park(frame, spots, car, spot):
    """Copy the parked car in slot `car` into slot `spot`."""
    x, y, w, h = spots[spot]
    frame[y:y + h, x:x + w] = cv2.resize(detect.crop(frame, spots[car]), (w, h))


def test_change_filter_first_step_checks_everything(spots, first_frame):
    assert len(detect.spots_to_check(detect.thumbnails(first_frame, spots), None)) == len(spots)


def test_change_filter_picks_only_changed_spot(spots, first_frame):
    before = detect.thumbnails(first_frame, spots)
    after = first_frame.copy()
    park(after, spots, car=227, spot=334)
    assert detect.spots_to_check(detect.thumbnails(after, spots), before).tolist() == [334]
    assert detect.spots_to_check(before, before).size == 0  # nothing changed, nothing re-classified


def test_bright_car_does_not_hide_a_dark_one(spots, first_frame):
    # A white van (227) and a dark car (171) whose average brightness equals the pavement's arrive in the same step
    before = detect.thumbnails(first_frame, spots)
    after = first_frame.copy()
    park(after, spots, car=171, spot=334)
    park(after, spots, car=227, spot=338)
    assert detect.spots_to_check(detect.thumbnails(after, spots), before).tolist() == [334, 338]


def test_change_filter_matches_classify_everything(spots):
    # Real clip, first 10 classification steps: the filtered states must agree with classifying every spot
    video = cv2.VideoCapture(str(ROOT / "parking_1920_1080.mp4"))
    filtered = np.zeros(len(spots), int)
    checked, agree, calls = None, [], 0
    for frame_nmr in range(300):
        ok, frame = video.read()
        assert ok
        if frame_nmr % detect.STEP:
            continue
        thumbs = detect.thumbnails(frame, spots)
        idx = detect.spots_to_check(thumbs, checked)
        calls += len(idx)
        for i in idx:
            filtered[i] = utils.empty_or_not(detect.crop(frame, spots[i]))
        if checked is None:
            checked = thumbs
        checked[idx] = thumbs[idx]
        full = np.array([utils.empty_or_not(detect.crop(frame, s)) for s in spots], int)
        agree.append(np.mean(filtered == full))
    video.release()
    assert np.mean(agree) > 0.998  # never re-checking at all already scores about 0.99
    assert calls < 10 * len(spots) / 2  # filter must still cut model calls
