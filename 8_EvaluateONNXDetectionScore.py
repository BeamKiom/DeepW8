#!/usr/bin/env python3
"""
Evaluate YOLO26 .ONNX Detection Score เทียบกับ Ground Truth Labels

ไฟล์นี้ใช้ .ONNX model โดยตรงผ่าน ONNX Runtime เพื่อ:
    1. อ่านรูปภาพจาก IMAGE_FOLDER
    2. Inference ด้วย ONNX_MODEL_PATH
    3. อ่านคำตอบจริงจาก LABEL_FOLDER ใน YOLO .txt format
    4. เทียบ box ด้วย IoU
    5. คำนวณ TP, FP, FN, Precision, Recall, F1-score ราย class และ overall

ไม่ใช้ Ultralytics สำหรับ inference หรือ scoring
ใช้ OpenCV เฉพาะอ่าน/resize/วาด/บันทึกภาพเท่านั้น

ติดตั้ง:
    pip install opencv-python onnxruntime numpy

โครงสร้าง label ที่คาดหวัง:
    images/image_009.jpg
    labels/image_009.txt

Format ใน .txt:
    class_id x_center y_center width height

โดย x_center, y_center, width, height เป็น normalized coordinates ช่วง 0-1
"""

from pathlib import Path
import csv
import time

import cv2
import numpy as np
import onnxruntime as ort


# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

ONNX_MODEL_PATH = r"myModel.onnx"
IMAGE_FOLDER = r"images"
LABEL_FOLDER = r"labels"
OUTPUT_DIR = r"evaluation_output_onnx"
CLASS_NAMES = None

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

CONFIDENCE_THRESHOLD = 0.70
DETECT_NMS_IOU_THRESHOLD = 0.45
MATCH_IOU_THRESHOLD = 0.5
IMGSZ = 640

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

SAVE_PREDICTED_IMAGES = True
SAVE_MATCH_IMAGES = True

class YOLO26ONNXDetector:
    """ONNX Runtime detector สำหรับ YOLO detection model"""

    def __init__(self, model_path, imgsz=640, conf_thres=0.1, nms_iou_thres=0.45, class_names=None):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.nms_iou_thres = nms_iou_thres
        self.class_names = class_names or []

        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]

        print(f"Loaded ONNX model: {self.model_path}")
        print(f"Input: {self.input_name}")
        print(f"Outputs: {self.output_names}")
        print(f"Providers: {self.session.get_providers()}")

    def letterbox(self, image):
        h, w = image.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.imgsz - new_w) // 2
        pad_y = (self.imgsz - new_h) // 2
        pad_right = self.imgsz - new_w - pad_x
        pad_bottom = self.imgsz - new_h - pad_y

        padded = cv2.copyMakeBorder(
            resized, pad_y, pad_bottom, pad_x, pad_right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return padded, scale, pad_x, pad_y

    def preprocess(self, image):
        padded, scale, pad_x, pad_y = self.letterbox(image)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0).astype(np.float32)
        meta = {
            "scale": scale,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "original_width": image.shape[1],
            "original_height": image.shape[0],
        }
        return tensor, meta

    @staticmethod
    def xywh_to_xyxy(boxes):
        result = np.empty_like(boxes)
        result[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        result[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        result[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        result[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
        return result

    @staticmethod
    def iou_one_to_many(box, boxes):
        if len(boxes) == 0:
            return np.array([], dtype=np.float32)

        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area1 = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
        area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
        union = area1 + area2 - inter + 1e-7
        return inter / union

    def nms(self, boxes, scores):
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            ious = self.iou_one_to_many(boxes[i], boxes[order[1:]])
            order = order[1:][ious < self.nms_iou_thres]
        return keep

    def postprocess(self, outputs, meta):
        pred = np.squeeze(outputs[0])
        if pred.ndim != 2:
            raise ValueError(f"Unsupported ONNX output shape: {outputs[0].shape}")

        # raw YOLO output อาจเป็น [84, 8400] ต้อง transpose เป็น [8400, 84]
        if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 300:
            pred = pred.T

        if pred.shape[1] < 5:
            raise ValueError(f"Output does not look like YOLO detection output: {pred.shape}")

        # Export ตัวนี้เป็น [300, 6] = [x1, y1, x2, y2, confidence, class_id]
        is_end2end_output = (
            pred.shape[1] == 6
            and np.nanmin(pred[:, 4]) >= 0.0
            and np.nanmax(pred[:, 4]) <= 1.0
            and np.allclose(pred[:, 5], np.round(pred[:, 5]), atol=1e-3)
        )

        if is_end2end_output:
            boxes = pred[:, :4]
            scores = pred[:, 4]
            class_ids = pred[:, 5].astype(int)
            mask = scores >= self.conf_thres
            boxes = boxes[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]
            if boxes.size == 0:
                return []
        else:
            boxes_xywh = pred[:, :4]
            class_scores = pred[:, 4:]
            class_ids = np.argmax(class_scores, axis=1)
            scores = np.max(class_scores, axis=1)
            mask = scores >= self.conf_thres
            boxes_xywh = boxes_xywh[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]
            if boxes_xywh.size == 0:
                return []

            boxes = self.xywh_to_xyxy(boxes_xywh)
            keep_all = []
            for cls in np.unique(class_ids):
                cls_mask = class_ids == cls
                original_indices = np.where(cls_mask)[0]
                keep = self.nms(boxes[cls_mask], scores[cls_mask])
                keep_all.extend(original_indices[keep])
            keep_all = np.array(keep_all, dtype=int)
            boxes = boxes[keep_all]
            scores = scores[keep_all]
            class_ids = class_ids[keep_all]

        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - meta["pad_x"]) / meta["scale"]
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - meta["pad_y"]) / meta["scale"]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, meta["original_width"])
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, meta["original_height"])

        detections = []
        for box, score, cls in zip(boxes, scores, class_ids):
            detections.append({
                "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                "score": float(score),
                "class_id": int(cls),
                "class_name": self.get_class_name(int(cls)),
            })
        detections.sort(key=lambda item: item["score"], reverse=True)
        return detections

    def get_class_name(self, class_id):
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"class_{class_id}"

    def predict_image(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")
        input_tensor, meta = self.preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        detections = self.postprocess(outputs, meta)
        return image, detections


def yolo_label_to_xyxy(label_line, image_width, image_height):
    parts = label_line.strip().split()
    if len(parts) < 5:
        raise ValueError(f"Invalid YOLO label line: {label_line!r}")

    class_id = int(float(parts[0]))
    x_center = float(parts[1]) * image_width
    y_center = float(parts[2]) * image_height
    width = float(parts[3]) * image_width
    height = float(parts[4]) * image_height

    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    return {
        "class_id": class_id,
        "box": [x1, y1, x2, y2],
    }


def load_ground_truth(label_path, image_width, image_height):
    if not label_path.exists():
        return []

    ground_truths = []
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            ground_truths.append(yolo_label_to_xyxy(line, image_width, image_height))
        except Exception as exc:
            raise ValueError(f"Invalid label file {label_path}, line {line_no}: {exc}") from exc
    return ground_truths


def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter + 1e-7
    return inter / union


def match_predictions_to_ground_truths(predictions, ground_truths, match_iou_threshold=0.5):
    """
    Greedy matching:
        - เรียง prediction ตาม confidence สูงไปต่ำ
        - 1 prediction จับคู่ ground truth ได้สูงสุด 1 อัน
        - class_id ต้องตรงกัน
        - IoU ต้อง >= threshold
    """
    matches = []
    used_gt_indices = set()

    predictions_sorted = sorted(enumerate(predictions), key=lambda item: item[1]["score"], reverse=True)

    for pred_index, pred in predictions_sorted:
        best_gt_index = None
        best_iou = 0.0

        for gt_index, gt in enumerate(ground_truths):
            if gt_index in used_gt_indices:
                continue
            if pred["class_id"] != gt["class_id"]:
                continue

            iou = box_iou(pred["box"], gt["box"])
            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index is not None and best_iou >= match_iou_threshold:
            used_gt_indices.add(best_gt_index)
            matches.append({
                "type": "TP",
                "pred_index": pred_index,
                "gt_index": best_gt_index,
                "iou": best_iou,
                "prediction": pred,
                "ground_truth": ground_truths[best_gt_index],
            })
        else:
            matches.append({
                "type": "FP",
                "pred_index": pred_index,
                "gt_index": "",
                "iou": best_iou,
                "prediction": pred,
                "ground_truth": None,
            })

    for gt_index, gt in enumerate(ground_truths):
        if gt_index not in used_gt_indices:
            matches.append({
                "type": "FN",
                "pred_index": "",
                "gt_index": gt_index,
                "iou": "",
                "prediction": None,
                "ground_truth": gt,
            })

    return matches


def class_name(class_id):
    if 0 <= class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id]
    return f"class_{class_id}"


def safe_div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def draw_evaluation(image, predictions, ground_truths, matches):
    """
    วาดผลประเมิน:
        - TP: เขียว
        - FP: แดง
        - FN: ส้ม
    """
    result = image.copy()
    green = (0, 200, 0)
    red = (0, 0, 255)
    orange = (0, 165, 255)

    for m in matches:
        if m["type"] == "TP":
            det = m["prediction"]
            x1, y1, x2, y2 = map(int, det["box"])
            label = f'TP {class_name(det["class_id"])} {det["score"]:.2f} IoU={m["iou"]:.2f}'
            cv2.rectangle(result, (x1, y1), (x2, y2), green, 2)
            cv2.putText(result, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, green, 2)
        elif m["type"] == "FP":
            det = m["prediction"]
            x1, y1, x2, y2 = map(int, det["box"])
            label = f'FP {class_name(det["class_id"])} {det["score"]:.2f}'
            cv2.rectangle(result, (x1, y1), (x2, y2), red, 2)
            cv2.putText(result, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, red, 2)
        elif m["type"] == "FN":
            gt = m["ground_truth"]
            x1, y1, x2, y2 = map(int, gt["box"])
            label = f'FN {class_name(gt["class_id"])}'
            cv2.rectangle(result, (x1, y1), (x2, y2), orange, 2)
            cv2.putText(result, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, orange, 2)

    return result


def collect_image_paths(image_folder):
    paths = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(image_folder.rglob(f"*{ext}"))
        paths.extend(image_folder.rglob(f"*{ext.upper()}"))
    return sorted(set(paths))


def evaluate():
    image_folder = Path(IMAGE_FOLDER)
    label_folder = Path(LABEL_FOLDER)
    output_dir = Path(OUTPUT_DIR)
    pred_image_dir = output_dir / "predicted_images"
    match_image_dir = output_dir / "match_images"

    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder not found: {image_folder}")
    if not label_folder.exists():
        raise FileNotFoundError(
            f"Label folder not found: {label_folder}\n"
            "กรุณาสร้าง folder labels ที่มีไฟล์ .txt ชื่อเดียวกับรูป เช่น image_009.txt"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_PREDICTED_IMAGES:
        pred_image_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_MATCH_IMAGES:
        match_image_dir.mkdir(parents=True, exist_ok=True)

    detector = YOLO26ONNXDetector(
        model_path=ONNX_MODEL_PATH,
        imgsz=IMGSZ,
        conf_thres=CONFIDENCE_THRESHOLD,
        nms_iou_thres=DETECT_NMS_IOU_THRESHOLD,
        class_names=CLASS_NAMES,
    )

    image_paths = collect_image_paths(image_folder)
    if not image_paths:
        raise RuntimeError(f"No image files found in: {image_folder}")

    detections_csv = output_dir / "onnx_detections.csv"
    matches_csv = output_dir / "evaluation_matches.csv"
    per_image_csv = output_dir / "evaluation_per_image.csv"
    per_class_csv = output_dir / "evaluation_per_class.csv"
    summary_txt = output_dir / "evaluation_summary.txt"

    stats_by_class = {i: {"TP": 0, "FP": 0, "FN": 0} for i in range(len(CLASS_NAMES))}
    overall = {"TP": 0, "FP": 0, "FN": 0}

    start_time = time.time()

    with detections_csv.open("w", newline="", encoding="utf-8-sig") as det_file, \
         matches_csv.open("w", newline="", encoding="utf-8-sig") as match_file, \
         per_image_csv.open("w", newline="", encoding="utf-8-sig") as img_file:

        det_writer = csv.writer(det_file)
        match_writer = csv.writer(match_file)
        img_writer = csv.writer(img_file)

        det_writer.writerow(["image_name", "class_id", "class_name", "score", "x1", "y1", "x2", "y2"])
        match_writer.writerow([
            "image_name", "result", "class_id", "class_name", "score", "iou",
            "pred_x1", "pred_y1", "pred_x2", "pred_y2",
            "gt_x1", "gt_y1", "gt_x2", "gt_y2",
        ])
        img_writer.writerow(["image_name", "gt_count", "pred_count", "TP", "FP", "FN", "precision", "recall", "f1"])

        for index, image_path in enumerate(image_paths, start=1):
            image, predictions = detector.predict_image(image_path)
            h, w = image.shape[:2]
            label_path = label_folder / f"{image_path.stem}.txt"
            ground_truths = load_ground_truth(label_path, w, h)
            matches = match_predictions_to_ground_truths(predictions, ground_truths, MATCH_IOU_THRESHOLD)

            image_stats = {"TP": 0, "FP": 0, "FN": 0}
            for m in matches:
                result_type = m["type"]
                image_stats[result_type] += 1
                overall[result_type] += 1

                obj = m["prediction"] if m["prediction"] is not None else m["ground_truth"]
                cls = obj["class_id"]
                stats_by_class.setdefault(cls, {"TP": 0, "FP": 0, "FN": 0})
                stats_by_class[cls][result_type] += 1

                pred = m["prediction"]
                gt = m["ground_truth"]
                pred_box = pred["box"] if pred else ["", "", "", ""]
                gt_box = gt["box"] if gt else ["", "", "", ""]
                score = pred["score"] if pred else ""
                iou = m["iou"] if isinstance(m["iou"], float) else ""

                match_writer.writerow([
                    image_path.name,
                    result_type,
                    cls,
                    class_name(cls),
                    f"{score:.6f}" if isinstance(score, float) else "",
                    f"{iou:.6f}" if isinstance(iou, float) else "",
                    *(f"{v:.2f}" if isinstance(v, float) else "" for v in pred_box),
                    *(f"{v:.2f}" if isinstance(v, float) else "" for v in gt_box),
                ])

            for det in predictions:
                x1, y1, x2, y2 = det["box"]
                det_writer.writerow([
                    image_path.name,
                    det["class_id"],
                    class_name(det["class_id"]),
                    f'{det["score"]:.6f}',
                    f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                ])

            precision = safe_div(image_stats["TP"], image_stats["TP"] + image_stats["FP"])
            recall = safe_div(image_stats["TP"], image_stats["TP"] + image_stats["FN"])
            f1 = safe_div(2 * precision * recall, precision + recall)
            img_writer.writerow([
                image_path.name,
                len(ground_truths),
                len(predictions),
                image_stats["TP"],
                image_stats["FP"],
                image_stats["FN"],
                f"{precision:.6f}",
                f"{recall:.6f}",
                f"{f1:.6f}",
            ])

            if SAVE_PREDICTED_IMAGES:
                pred_img = draw_evaluation(image, predictions, [], [
                    {"type": "TP", "prediction": p, "ground_truth": None, "iou": 0.0} for p in predictions
                ])
                cv2.imwrite(str(pred_image_dir / image_path.name), pred_img)

            if SAVE_MATCH_IMAGES:
                match_img = draw_evaluation(image, predictions, ground_truths, matches)
                cv2.imwrite(str(match_image_dir / image_path.name), match_img)

            print(
                f"[{index}/{len(image_paths)}] {image_path.name}: "
                f"GT={len(ground_truths)}, Pred={len(predictions)}, "
                f"TP={image_stats['TP']}, FP={image_stats['FP']}, FN={image_stats['FN']}"
            )

    with per_class_csv.open("w", newline="", encoding="utf-8-sig") as cls_file:
        writer = csv.writer(cls_file)
        writer.writerow(["class_id", "class_name", "TP", "FP", "FN", "precision", "recall", "f1"])
        for cls in sorted(stats_by_class):
            s = stats_by_class[cls]
            precision = safe_div(s["TP"], s["TP"] + s["FP"])
            recall = safe_div(s["TP"], s["TP"] + s["FN"])
            f1 = safe_div(2 * precision * recall, precision + recall)
            writer.writerow([cls, class_name(cls), s["TP"], s["FP"], s["FN"], f"{precision:.6f}", f"{recall:.6f}", f"{f1:.6f}"])

    precision = safe_div(overall["TP"], overall["TP"] + overall["FP"])
    recall = safe_div(overall["TP"], overall["TP"] + overall["FN"])
    f1 = safe_div(2 * precision * recall, precision + recall)
    elapsed = time.time() - start_time

    summary = f"""ONNX Detection Evaluation Summary
============================================================
ONNX model: {ONNX_MODEL_PATH}
Image folder: {IMAGE_FOLDER}
Label folder: {LABEL_FOLDER}
Images evaluated: {len(image_paths)}
Confidence threshold: {CONFIDENCE_THRESHOLD}
Detection NMS IoU threshold: {DETECT_NMS_IOU_THRESHOLD}
Match IoU threshold: {MATCH_IOU_THRESHOLD}

Overall:
TP: {overall['TP']}
FP: {overall['FP']}
FN: {overall['FN']}
Precision: {precision:.6f}
Recall: {recall:.6f}
F1-score: {f1:.6f}

Output files:
- {detections_csv}
- {matches_csv}
- {per_image_csv}
- {per_class_csv}
- {summary_txt}
Elapsed: {elapsed:.2f} sec
"""

    summary_txt.write_text(summary, encoding="utf-8")
    print("\n" + summary)

    return {
        "overall": overall,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "output_dir": str(output_dir),
    }


def main():
    try:
        evaluate()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
