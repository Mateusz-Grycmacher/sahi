"""Tests for keypoints in annotations, predictions, postprocessing and Ultralytics pose models."""

import numpy as np
import pytest

from sahi.annotation import Keypoints
from sahi.postprocess.combine import GreedyNMMPostprocess, NMSPostprocess
from sahi.postprocess.utils import merge_object_prediction_pair
from sahi.prediction import ObjectPrediction
from sahi.utils.cv import visualize_object_predictions


def _prediction(keypoints: list | None, score: float = 0.5, bbox: tuple = (0, 0, 10, 10)) -> ObjectPrediction:
    return ObjectPrediction(
        bbox=list(bbox),
        category_id=0,
        category_name="person",
        score=score,
        shift_amount=[100, 200],
        full_shape=[500, 500],
        keypoints=keypoints,
    )


def test_keypoints_reject_a_wrong_shape() -> None:
    """Only (N, 2) and (N, 3) are keypoints."""
    with pytest.raises(ValueError, match="shape"):
        Keypoints([[1, 2, 3, 4]])


def test_shift_moves_points_but_not_scores() -> None:
    """Keypoints move with the slice and scores stay."""
    shifted = _prediction([[1, 2, 0.9], [3, 4, 0.1]]).get_shifted_object_prediction()
    assert shifted.keypoints is not None
    assert shifted.keypoints.points == [[101, 202], [103, 204]]
    assert shifted.keypoints.scores == [0.9, 0.1]
    assert shifted.keypoints.shift_amount == [0, 0]


def test_missing_keypoint_without_score_is_not_shifted() -> None:
    """(0, 0) marks a missing keypoint and must not become a point at the slice corner."""
    shifted = _prediction([[0, 0], [3, 4]]).get_shifted_object_prediction()
    assert shifted.keypoints is not None
    assert shifted.keypoints.points == [[0, 0], [103, 204]]
    assert not shifted.keypoints.is_visible(0)


def test_predictions_without_keypoints_are_unchanged() -> None:
    """Shift, merge, COCO export and drawing work without keypoints."""
    prediction = _prediction(None).get_shifted_object_prediction()
    assert prediction.keypoints is None
    assert merge_object_prediction_pair(prediction, prediction).keypoints is None
    assert "keypoints" not in prediction.to_coco_prediction().json
    visualize_object_predictions(np.zeros((500, 500, 3), np.uint8), [prediction])


@pytest.mark.parametrize("swap", [False, True])
def test_merge_keeps_the_more_complete_keypoints_whole(swap: bool) -> None:
    """The set with the higher mean score wins, even if its box score is lower."""
    cut = _prediction([[1, 1, 0.99], [2, 2, 0.05]], score=0.9)
    whole = _prediction([[5, 5, 0.8], [6, 6, 0.8]], score=0.6)
    merged = merge_object_prediction_pair(*((whole, cut) if swap else (cut, whole)))
    assert merged.keypoints is not None
    assert merged.keypoints.to_list() == [[5, 5, 0.8], [6, 6, 0.8]]
    assert merged.score.value == 0.9


@pytest.mark.parametrize("postprocess", [GreedyNMMPostprocess, NMSPostprocess])
def test_postprocess_keeps_keypoints(postprocess: type) -> None:
    """Keypoints survive merging and suppression."""
    predictions = [_prediction([[1, 1, 0.9]], score=0.9), _prediction([[2, 2, 0.5]], score=0.5)]
    kept = postprocess(match_threshold=0.5, match_metric="IOS")(predictions)
    assert len(kept) == 1
    assert kept[0].keypoints.points == [[1, 1]]


def test_coco_export() -> None:
    """COCO results hold flat keypoints."""
    assert _prediction([[1, 2, 0.5], [3, 4, 0.7]]).to_coco_prediction().json["keypoints"] == [1, 2, 0.5, 3, 4, 0.7]
    assert _prediction([[1, 2], [0, 0]]).to_coco_prediction().json["keypoints"] == [1, 2, 1, 0, 0, 0]


def test_drawing_skips_low_score_keypoints() -> None:
    """Only keypoints that were found are drawn."""
    prediction = _prediction([[300, 300, 0.9], [400, 400, 0.1]])
    image = visualize_object_predictions(np.zeros((500, 500, 3), np.uint8), [prediction])["image"]
    assert image[300, 300].any()
    assert not image[400, 400].any()


def test_ultralytics_pose_sliced_matches_the_full_image() -> None:
    """A sliced run gives keypoints in full image coordinates, close to those of the full image."""
    pytest.importorskip("ultralytics")
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.predict import get_prediction, get_sliced_prediction
    from sahi.utils.cv import read_image
    from sahi.utils.file import download_from_url

    model_path = "tests/data/models/yolo26/yolo26n-pose.pt"
    download_from_url("https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt", model_path)
    image_path = "tests/data/zidane.jpg"
    download_from_url("https://github.com/ultralytics/assets/releases/download/v0.0.0/zidane.jpg", image_path)
    image = read_image(image_path)
    model = UltralyticsDetectionModel(model_path=model_path, confidence_threshold=0.5, device="cpu", image_size=640)
    assert model.has_keypoints

    full = get_prediction(image, model).object_prediction_list
    sliced = get_sliced_prediction(
        image, model, slice_height=720, slice_width=800, overlap_width_ratio=0.4, perform_standard_pred=False, verbose=0
    ).object_prediction_list
    assert len(full) == len(sliced) == 2
    for expected in full:
        height = expected.bbox.maxy - expected.bbox.miny
        assert expected.keypoints is not None
        points = np.array(expected.keypoints.to_list())
        seen = points[:, 2] > 0.8
        distances = [
            np.linalg.norm(np.array(p.keypoints.points)[seen] - points[seen, :2], axis=1).mean()
            for p in sliced
            if p.keypoints is not None
        ]
        assert min(distances) < 0.1 * height

    # An image without people gives no predictions
    assert get_prediction(np.zeros((640, 640, 3), np.uint8), model).object_prediction_list == []
