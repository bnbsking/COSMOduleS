from collections import Counter

import numpy as np

from cosmodules.segmentation.metrics.confusion_matrix import (
    SegmentationConfusionMatrix
)


class TestSegmentationConfusionMatrix:
    def test_run(self):
        num_classes = 3
        img_idx = 7
        detections = np.array([
            [50, 100, 100, 150, 0.85, 1],
            [150, 50, 190, 100, 0.8, 1]
        ])  # xmin, ymin, xmax, ymax, confidence, class_id
        labels = np.array([
            [1, 50, 100, 100, 150],
            [2, 150, 50, 190, 100],
            [1, 150, 175, 200, 200]
        ])  # class_id, x_min, y_min, x_max, y_max
        label_mask = np.load(
            "/app/tests/integration/input/segmentation/data/general/gt_filled_img1.npy",
            allow_pickle=True
        )
        prediction_mask = np.load(
            "/app/tests/integration/input/segmentation/prediction/instance/pd_filled_img1.npy",
            allow_pickle=True
        )
        
        cm = SegmentationConfusionMatrix(num_classes, img_idx=img_idx)
        cm.process_batch(
            detections,
            labels,
            prediction_mask,
            label_mask
        )

        confusion = cm.get_confusion().tolist()
        confusion_with_img_indices = cm.get_confusion_with_img_indices()
        # label 2 is box-matched to detection 1 but its mask IoU is too low -> FN + FP
        assert confusion == [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
        assert confusion_with_img_indices == [
            [Counter(), Counter({7: 1}), Counter()],
            [Counter({7: 1}), Counter({7: 1}), Counter()],
            [Counter({7: 1}), Counter(), Counter()]
        ]

    # masks are only read for box-matched pairs, so dummy masks are enough below
    MASK = np.zeros((3, 1000, 1000))

    def test_empty_labels(self):
        detections = np.array([[8, 15, 715, 630, 0.85, 1]])
        for labels in (np.array([]), np.zeros((0, 5)), []):
            cm = SegmentationConfusionMatrix(3, img_idx=7)
            cm.process_batch(detections, labels, self.MASK, self.MASK)
            assert cm.get_confusion().tolist() == [[0, 1, 0], [0, 0, 0], [0, 0, 0]]
            assert cm.get_confusion_with_img_indices()[0][1] == Counter({7: 1})

    def test_empty_detections(self):
        labels = np.array([[1, 8, 15, 715, 630]])
        for detections in (np.array([]), np.zeros((0, 6)), []):
            cm = SegmentationConfusionMatrix(3, img_idx=7)
            cm.process_batch(detections, labels, self.MASK, self.MASK)
            assert cm.get_confusion().tolist() == [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
            assert cm.get_confusion_with_img_indices()[1][0] == Counter({7: 1})

    def test_both_empty(self):
        cm = SegmentationConfusionMatrix(3)
        cm.process_batch(np.array([]), np.array([]), self.MASK, self.MASK)
        assert cm.get_confusion().tolist() == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]

    def test_unmatched_detection_is_fp(self):
        detections = np.array([[800, 800, 900, 900, 0.9, 2]])
        labels = np.array([[1, 8, 15, 715, 630]])
        cm = SegmentationConfusionMatrix(3)
        cm.process_batch(detections, labels, self.MASK, self.MASK)
        assert cm.get_confusion().tolist() == [[0, 0, 1], [1, 0, 0], [0, 0, 0]]

    def test_seg_iou_too_low_is_fn_and_fp(self):
        detections = np.array([[0, 0, 10, 10, 0.9, 1]])
        labels = np.array([[1, 0, 0, 10, 10]])
        label_mask = np.zeros((3, 20, 20))
        label_mask[1, 0:10, 0:5] = 1  # gt covers the left half of the box
        detection_mask = np.zeros((3, 20, 20))
        detection_mask[1, 0:10, 5:10] = 1  # prediction covers the right half
        cm = SegmentationConfusionMatrix(3, img_idx=7)
        cm.process_batch(detections, labels, detection_mask, label_mask)
        assert cm.get_confusion().tolist() == [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
        assert cm.get_confusion_with_img_indices()[1][0] == Counter({7: 1})
        assert cm.get_confusion_with_img_indices()[0][1] == Counter({7: 1})

    def test_seg_iou_both_masks_empty(self):
        cm = SegmentationConfusionMatrix(3)
        mask = np.zeros((3, 20, 20))
        assert cm.get_seg_iou(1, 0, 0, 10, 10, mask, mask) == 0.0


if __name__ == "__main__":
    obj = TestSegmentationConfusionMatrix()
    obj.test_run()
    obj.test_empty_labels()
    obj.test_empty_detections()
    obj.test_both_empty()
    obj.test_unmatched_detection_is_fp()
    obj.test_seg_iou_too_low_is_fn_and_fp()
    obj.test_seg_iou_both_masks_empty()
