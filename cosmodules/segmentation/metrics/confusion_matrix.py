"""
Reference: https://github.com/kaanakan/object_detection_confusion_matrix/blob/master/confusion_matrix.py
"""
from collections import Counter
from typing import List, Optional

import numpy as np

from cosmodules.utils.iou_utils import box_iou_calc


class SegmentationConfusionMatrix:
    def __init__(
            self,
            num_classes: int,  # includes background
            CONF_THRESHOLD: float = 0.3,
            IOU_THRESHOLD: float = 0.5,
            SEG_IOU_THRESHOLD: float = 0.3,
            img_idx: Optional[int] = None,
        ):
        self.confusion = np.zeros((num_classes, num_classes))
        self.confusion_with_img_indices = [
            [Counter() for _ in range(num_classes)] for _ in range(num_classes)
        ]
        self.CONF_THRESHOLD = CONF_THRESHOLD
        self.IOU_THRESHOLD = IOU_THRESHOLD
        self.SEG_IOU_THRESHOLD = SEG_IOU_THRESHOLD
        self.img_idx = img_idx

    def process_batch(
            self,
            detections: np.ndarray,
            labels: np.ndarray,
            detection_mask: np.ndarray,
            label_mask: np.ndarray
        ) -> None:
        """
        Match detections to ground-truth boxes of one image and accumulate the confusion matrix.
        Detections with conf <= CONF_THRESHOLD are ignored; matching is one-to-one by IoU > IOU_THRESHOLD.
        A box match also needs mask IoU >= SEG_IOU_THRESHOLD, otherwise the pair is rejected:
        the label is counted as FN and the detection as FP.
        Unmatched labels are counted as FN (column 0), unmatched detections as FP (row 0).
        Both sets of boxes are expected to be in (x1, y1, x2, y2) format.
        Arguments:
            detections: (Array[N, 6]), x1, y1, x2, y2, conf, class
            labels: (Array[M, 5]), class, x1, y1, x2, y2
            detection_mask: (Array[num_classes, H, W]), float
            label_mask: (Array[num_classes, H, W]), int
        Returns:
            None, updates confusion matrix accordingly
        """
        # normalize empty inputs (e.g. [], np.array([])) to 2-D arrays
        labels = np.asarray(labels, dtype=float).reshape(-1, 5)
        detections = np.asarray(detections, dtype=float).reshape(-1, 6)

        gt_classes = labels[:, 0].astype(np.int16)
        detections = detections[detections[:, 4] > self.CONF_THRESHOLD]
        detection_classes = detections[:, 5].astype(np.int16)

        all_ious = box_iou_calc(labels[:, 1:], detections[:, :4])
        want_idx = np.where(all_ious > self.IOU_THRESHOLD)

        all_matches = [[want_idx[0][i], want_idx[1][i], all_ious[want_idx[0][i], want_idx[1][i]]]
                       for i in range(want_idx[0].shape[0])]

        all_matches = np.array(all_matches)
        if all_matches.shape[0] > 0:  # if there is match
            all_matches = all_matches[all_matches[:, 2].argsort()[::-1]]

            all_matches = all_matches[np.unique(all_matches[:, 1], return_index=True)[1]]

            all_matches = all_matches[all_matches[:, 2].argsort()[::-1]]

            all_matches = all_matches[np.unique(all_matches[:, 0], return_index=True)[1]]

        seg_rejected_det_indices = set()  # box-matched but mask IoU too low
        for i in range(len(labels)):
            gt_class = gt_classes[i]
            if all_matches.shape[0] > 0 and all_matches[all_matches[:, 0] == i].shape[0] == 1:
                det_idx = int(all_matches[all_matches[:, 0] == i, 1][0])
                detection_class = detection_classes[det_idx]

                # difference block between segmentation and detection
                cid, xmin, ymin, xmax, ymax = map(int, labels[i].tolist())
                seg_iou = self.get_seg_iou(
                    cid, xmin, ymin, xmax, ymax, label_mask, detection_mask
                )
                if seg_iou >= self.SEG_IOU_THRESHOLD:
                    self.confusion[gt_class, detection_class] += 1
                    if self.img_idx is not None:
                        self.confusion_with_img_indices[gt_class][detection_class][self.img_idx] += 1  #
                else:  # mask mismatch: label as FN here, detection as FP in the loop below
                    seg_rejected_det_indices.add(det_idx)
                    self.confusion[gt_class, 0] += 1
                    if self.img_idx is not None:
                        self.confusion_with_img_indices[gt_class][0][self.img_idx] += 1

            else:
                self.confusion[gt_class, 0] += 1
                if self.img_idx is not None:
                    self.confusion_with_img_indices[gt_class][0][self.img_idx] += 1  #

        for i in range(len(detections)):
            is_unmatched = all_matches.shape[0] == 0 or all_matches[all_matches[:, 1] == i].shape[0] == 0
            if is_unmatched or i in seg_rejected_det_indices:
                detection_class = detection_classes[i]
                self.confusion[0, detection_class] += 1
                if self.img_idx is not None:
                    self.confusion_with_img_indices[0][detection_class][self.img_idx] += 1  #

    def get_seg_iou(self,
            cid: int,
            xmin: int,
            ymin: int,
            xmax: int,
            ymax: int,
            label_mask: np.ndarray,
            detection_mask: np.ndarray
        ) -> float:
        """
        Args:
            cid (int): class ID
            xmin (int): x-coordinate of the top-left corner
            ymin (int): y-coordinate of the top-left corner
            xmax (int): x-coordinate of the bottom-right corner
            ymax (int): y-coordinate of the bottom-right corner
            label_mask (np.ndarray): shape=(num_of_classes, H, W) and values are int in {0, 1}
            detection_mask (np.ndarray): shape=(num_of_classes, H, W) and values are float in [0, 1]
        Return:
            iou (float), 0.0 if both masks are empty inside the box
        """
        label_mask = label_mask.copy()[cid, ymin:ymax, xmin:xmax]

        detection_mask = detection_mask.copy()[:, ymin:ymax, xmin:xmax]
        detection_mask = detection_mask.argmax(axis=0)
        detection_mask = (detection_mask == cid).astype(np.uint8)

        union = np.sum(np.logical_or(label_mask, detection_mask))
        if union == 0:
            return 0.0
        return float(np.sum(np.logical_and(label_mask, detection_mask)) / union)

    def get_confusion(self) -> np.ndarray:
        return self.confusion

    def get_confusion_with_img_indices(self) -> List[List[Counter[int, int]]]:
        return self.confusion_with_img_indices
