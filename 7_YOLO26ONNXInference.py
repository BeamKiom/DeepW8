#!/usr/bin/env python3
"""
YOLO26 ONNX Inference กับชุดข้อมูลรูปภาพใน Folder

แนวคิด:
    - ใช้ ONNX Runtime สำหรับ inference model โดยตรง
    - ใช้ OpenCV เฉพาะงานภาพ เช่น อ่านภาพ, resize, วาดกรอบ, บันทึกภาพ
    - ไม่ใช้ cv2.dnn.readNetFromONNX()

ติดตั้ง:
    pip install opencv-python onnxruntime numpy

การใช้งาน:
    1. แก้ไข ONNX_MODEL_PATH, IMAGE_FOLDER, OUTPUT_DIR ด้านล่าง
    2. รันไฟล์:
       python 8_YOLO26ONNXInference_ImageFolder.py

ผลลัพธ์:
    - ภาพที่วาด bounding box แล้ว จะถูกบันทึกใน OUTPUT_DIR/images
    - detection ทั้งหมด จะถูกบันทึกใน OUTPUT_DIR/detections.csv
    - summary รายภาพ จะถูกบันทึกใน OUTPUT_DIR/summary.csv
"""

from pathlib import Path
import csv
import time

import cv2
import numpy as np
import onnxruntime as ort


# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

ONNX_MODEL_PATH = r"model.onnx"
IMAGE_FOLDER = r"images"
OUTPUT_DIR = r"inference_output_images"

# ถ้าเป็น custom dataset ให้แก้ชื่อ class ตรงนี้ เช่น ["defect", "normal"]
# ถ้าไม่ใส่ จะใช้ชื่อ class_0, class_1, ...
CLASS_NAMES = None

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

# ==================== ลองปรับแก้ได้ ====================

CONFIDENCE_THRESHOLD = 0.85     # ตอนแข่งจะใช้ค่าแบบสุ่มในช่วง 0.90 - 0.95
IOU_THRESHOLD = 0.50            # ตอนแข่งจะใช้ค่าแบบสุ่มในช่วง 0.50 - 0.60
IMGSZ = 640

# ==================== ลองปรับแก้ได้ ====================


IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


class YOLO26ONNXImageFolderInference:
    """Inference รูปภาพทั้ง folder ด้วย ONNX Runtime"""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 640,
        confidence_threshold: float = 0.85,
        iou_threshold: float = 0.45,
        class_names=None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.imgsz = imgsz
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.class_names = class_names

        print(f"Loading ONNX model with ONNX Runtime from: {self.model_path}")
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

        print("✓ ONNX model loaded successfully")
        print(f"  - Input name: {self.input_name}")
        print(f"  - Output names: {self.output_names}")
        print(f"  - Providers: {self.session.get_providers()}")

    def letterbox(self, image):
        """Resize แบบคงอัตราส่วน แล้วเติม padding ให้เป็น imgsz x imgsz"""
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
            resized,
            pad_y,
            pad_bottom,
            pad_x,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        return padded, scale, pad_x, pad_y

    def preprocess(self, image):
        """OpenCV BGR image -> ONNX input tensor [1, 3, imgsz, imgsz]"""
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

    def infer(self, input_tensor):
        """Inference ด้วย ONNX Runtime ไม่ใช้ OpenCV DNN"""
        return self.session.run(self.output_names, {self.input_name: input_tensor})

    @staticmethod
    def xywh_to_xyxy(boxes):
        result = np.empty_like(boxes)
        result[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        result[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        result[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        result[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
        return result

    @staticmethod
    def box_iou(box, boxes):
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        inter_w = np.maximum(0, x2 - x1)
        inter_h = np.maximum(0, y2 - y1)
        inter = inter_w * inter_h

        area1 = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
        area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
        union = area1 + area2 - inter + 1e-7
        return inter / union

    def nms(self, boxes, scores):
        """Non-Maximum Suppression ด้วย numpy"""
        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(i)

            if order.size == 1:
                break

            ious = self.box_iou(boxes[i], boxes[order[1:]])
            order = order[1:][ious < self.iou_threshold]

        return keep

    def postprocess(self, outputs, meta):
        """
        แปลง output จาก ONNX เป็น detections

        รองรับ shape ที่พบบ่อย:
            [1, 84, 8400]
            [1, 8400, 84]
            [8400, 84]
        """
        pred = outputs[0]
        pred = np.squeeze(pred)

        if pred.ndim != 2:
            raise ValueError(f"Unsupported ONNX output shape: {outputs[0].shape}")

        # ถ้าเป็น [84, 8400] ให้ transpose เป็น [8400, 84]
        if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 300:
            pred = pred.T

        if pred.shape[1] < 5:
            raise ValueError(f"Output does not look like YOLO detection output: {pred.shape}")

        # กรณี model export แบบ end-to-end / NMS แล้ว มักได้ shape [300, 6]
        # format คือ [x1, y1, x2, y2, confidence, class_id]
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

            mask = scores >= self.confidence_threshold
            boxes = boxes[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

            if boxes.size == 0:
                return []
        else:
            # กรณี raw YOLO output เช่น [8400, 4 + num_classes]
            # 4 ค่าแรกคือ xywh และค่าหลังจากนั้นคือ class scores
            boxes_xywh = pred[:, :4]
            class_scores = pred[:, 4:]

            class_ids = np.argmax(class_scores, axis=1)
            scores = np.max(class_scores, axis=1)

            mask = scores >= self.confidence_threshold
            boxes_xywh = boxes_xywh[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

            if boxes_xywh.size == 0:
                return []

            boxes = self.xywh_to_xyxy(boxes_xywh)

            # raw output ยังไม่ได้ NMS จึงทำ NMS แยกตาม class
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

        # แปลงพิกัดจากภาพ letterbox กลับไปยังภาพต้นฉบับ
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
        if self.class_names and class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"class_{class_id}"

    @staticmethod
    def color_for_class(class_id):
        rng = np.random.default_rng(seed=class_id + 12345)
        return tuple(int(v) for v in rng.integers(40, 230, size=3))

    def draw_detections(self, image, detections):
        """วาด bounding boxes และ labels บนภาพ"""
        result = image.copy()

        for det in detections:
            x1, y1, x2, y2 = map(int, det["box"])
            score = det["score"]
            class_id = det["class_id"]
            class_name = det["class_name"]

            color = self.color_for_class(class_id)
            label = f"{class_name}: {score:.2f}"

            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

            (label_width, label_height), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                1,
            )

            text_y = y1 - 10 if y1 - 10 > label_height else y1 + label_height + 10
            cv2.rectangle(
                result,
                (x1, text_y - label_height - baseline),
                (x1 + label_width, text_y + baseline),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                result,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return result

    def predict_image(self, image_path):
        image_path = Path(image_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")

        input_tensor, meta = self.preprocess(image)
        outputs = self.infer(input_tensor)
        detections = self.postprocess(outputs, meta)
        return image, detections

    def predict_folder(self, image_folder, output_dir, save_images=True):
        image_folder = Path(image_folder)
        output_dir = Path(output_dir)
        output_image_dir = output_dir / "images"

        if not image_folder.exists():
            raise FileNotFoundError(f"Image folder not found: {image_folder}")
        if not image_folder.is_dir():
            raise NotADirectoryError(f"Not a folder: {image_folder}")

        output_dir.mkdir(parents=True, exist_ok=True)
        if save_images:
            output_image_dir.mkdir(parents=True, exist_ok=True)

        image_paths = []
        for ext in IMAGE_EXTENSIONS:
            image_paths.extend(image_folder.rglob(f"*{ext}"))
            image_paths.extend(image_folder.rglob(f"*{ext.upper()}"))
        image_paths = sorted(set(image_paths))

        if not image_paths:
            print(f"No image files found in: {image_folder}")
            return []

        detections_csv = output_dir / "detections.csv"
        summary_csv = output_dir / "summary.csv"

        all_results = []
        start_time = time.time()

        with detections_csv.open("w", newline="", encoding="utf-8-sig") as det_file, \
             summary_csv.open("w", newline="", encoding="utf-8-sig") as sum_file:

            det_writer = csv.writer(det_file)
            sum_writer = csv.writer(sum_file)

            det_writer.writerow([
                "image_path",
                "image_name",
                "class_id",
                "class_name",
                "score",
                "x1",
                "y1",
                "x2",
                "y2",
            ])
            sum_writer.writerow([
                "image_path",
                "image_name",
                "detection_count",
                "output_image_path",
            ])

            for index, image_path in enumerate(image_paths, start=1):
                image, detections = self.predict_image(image_path)

                output_image_path = ""
                if save_images:
                    drawn = self.draw_detections(image, detections)
                    output_image_path = output_image_dir / image_path.name
                    cv2.imwrite(str(output_image_path), drawn)

                for det in detections:
                    x1, y1, x2, y2 = det["box"]
                    det_writer.writerow([
                        str(image_path),
                        image_path.name,
                        det["class_id"],
                        det["class_name"],
                        f'{det["score"]:.6f}',
                        f"{x1:.2f}",
                        f"{y1:.2f}",
                        f"{x2:.2f}",
                        f"{y2:.2f}",
                    ])

                sum_writer.writerow([
                    str(image_path),
                    image_path.name,
                    len(detections),
                    str(output_image_path),
                ])

                all_results.append({
                    "image_path": str(image_path),
                    "image_name": image_path.name,
                    "detection_count": len(detections),
                    "detections": detections,
                    "output_image_path": str(output_image_path),
                })

                print(f"[{index}/{len(image_paths)}] {image_path.name}: {len(detections)} detections")

        elapsed = time.time() - start_time
        total_detections = sum(item["detection_count"] for item in all_results)

        print("\n" + "=" * 60)
        print("Image folder inference completed!")
        print("=" * 60)
        print(f"Image folder: {image_folder}")
        print(f"Images processed: {len(image_paths)}")
        print(f"Total detections: {total_detections}")
        print(f"Elapsed: {elapsed:.2f} sec")
        print(f"Average time/image: {elapsed / len(image_paths):.3f} sec")
        print(f"Detections CSV: {detections_csv}")
        print(f"Summary CSV: {summary_csv}")
        if save_images:
            print(f"Output images: {output_image_dir}")

        return all_results


def main():
    try:
        detector = YOLO26ONNXImageFolderInference(
            model_path=ONNX_MODEL_PATH,
            imgsz=IMGSZ,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            iou_threshold=IOU_THRESHOLD,
            class_names=CLASS_NAMES,
        )

        detector.predict_folder(
            image_folder=IMAGE_FOLDER,
            output_dir=OUTPUT_DIR,
            save_images=True,
        )

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
