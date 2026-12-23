---
tags:
  - api-reference
  - models
  - ultralytics
  - yolo
  - object-detection
  - instance-segmentation
---

# Ultralytics Models

SAHI integrates with [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26),
[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11), and
[Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8), along with all
other Ultralytics model variants (detection, segmentation, oriented bounding
boxes, and pose).

## Pose models

Pose models such as `yolo26n-pose.pt` work with `get_prediction` and
`get_sliced_prediction`. Every `ObjectPrediction` then has `keypoints`, in full
image coordinates:

```python
for prediction in result.object_prediction_list:
    print(prediction.keypoints.points)  # [[x, y], ...]
    print(prediction.keypoints.scores)  # [score, ...] or None
```

When predictions from overlapping slices are merged, the keypoints with the
higher mean score are kept as a whole.

::: sahi.models.ultralytics
