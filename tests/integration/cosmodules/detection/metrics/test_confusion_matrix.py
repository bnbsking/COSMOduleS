from collections import Counter

import numpy as np

from cosmodules.detection.metrics.confusion_matrix import DetectionConfusionMatrix


class TestDetectionConfusionMatrix:
    def test_run(self):
        num_classes = 3
        detections = np.array([
            [8, 15, 715, 630, 0.85, 1],
            [733, 64, 1174, 588, 0.6, 1]
        ])  # xmin, ymin, xmax, ymax, confidence, class_id
        labels = np.array([
            [1, 8, 15, 715, 630],
            [2, 733, 64, 1174, 588]
        ])  # class_id, x_min, y_min, x_max, y_max
        img_idx = 7

        cm = DetectionConfusionMatrix(num_classes, img_idx=img_idx)
        cm.process_batch(detections, labels)

        confusion = cm.get_confusion().tolist()
        confusion_with_img_indices = cm.get_confusion_with_img_indices()
        assert confusion == [[0, 0, 0], [0, 1, 0], [0, 1, 0]]
        assert confusion_with_img_indices == [
            [Counter(), Counter(), Counter()],
            [Counter(), Counter({7: 1}), Counter()],
            [Counter(), Counter({7: 1}), Counter()]
        ]

    def test_empty_labels(self):
        detections = np.array([[8, 15, 715, 630, 0.85, 1]])
        for labels in (np.array([]), np.zeros((0, 5)), []):
            cm = DetectionConfusionMatrix(3, img_idx=7)
            cm.process_batch(detections, labels)
            assert cm.get_confusion().tolist() == [[0, 1, 0], [0, 0, 0], [0, 0, 0]]
            assert cm.get_confusion_with_img_indices()[0][1] == Counter({7: 1})

    def test_empty_detections(self):
        labels = np.array([[1, 8, 15, 715, 630]])
        for detections in (np.array([]), np.zeros((0, 6)), []):
            cm = DetectionConfusionMatrix(3, img_idx=7)
            cm.process_batch(detections, labels)
            assert cm.get_confusion().tolist() == [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
            assert cm.get_confusion_with_img_indices()[1][0] == Counter({7: 1})

    def test_both_empty(self):
        cm = DetectionConfusionMatrix(3)
        cm.process_batch(np.array([]), np.array([]))
        assert cm.get_confusion().tolist() == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]

    def test_unmatched_detection_is_fp(self):
        detections = np.array([[800, 800, 900, 900, 0.9, 2]])
        labels = np.array([[1, 8, 15, 715, 630]])
        cm = DetectionConfusionMatrix(3)
        cm.process_batch(detections, labels)
        assert cm.get_confusion().tolist() == [[0, 0, 1], [1, 0, 0], [0, 0, 0]]


if __name__ == "__main__":
    test_cm = TestDetectionConfusionMatrix()
    test_cm.test_run()
    test_cm.test_empty_labels()
    test_cm.test_empty_detections()
    test_cm.test_both_empty()
    test_cm.test_unmatched_detection_is_fp()
