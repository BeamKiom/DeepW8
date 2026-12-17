from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs


# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
JSON_FILE = r"C:\Users\HP\Desktop\Deep\เรียนในห้อง\W9\OneDrive_1_14-12-2569\project-4-at-2026-12-14-18-23-d0bcb657.json"
IMAGES_ROOT = r"C:\Users\HP\Desktop\Deep\เรียนในห้อง\W9\OneDrive_1_14-12-2569\MicrocontrollerDetection"
OUTPUT_DIR = r"labels"
CREATE_EMPTY_LABEL_FILES = True

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

def clean_image_path(value: str) -> str:
    """Extract a usable relative/local path from Label Studio image fields."""
    value = value.replace("\\/", "/")
    value = unquote(value)

    parsed = urlparse(value)
    if parsed.query:
        query = parse_qs(parsed.query)
        if "d" in query and query["d"]:
            value = query["d"][0]
        else:
            value = parsed.path
    elif parsed.scheme in {"http", "https"}:
        value = parsed.path

    value = value.replace("\\", "/")
    value = value.lstrip("/")
    return value


def label_from_result(result: dict) -> str | None:
    value = result.get("value") or {}
    for key in ("rectanglelabels", "labels", "polygonlabels", "brushlabels", "keypointlabels"):
        labels = value.get(key)
        if isinstance(labels, list) and labels:
            return str(labels[0])
    return None


def collect_rectangle_results(task: dict) -> list[dict]:
    results: list[dict] = []
    annotations = task.get("annotations") or []
    predictions = task.get("predictions") or []

    for item in annotations + predictions:
        for result in item.get("result") or []:
            if result.get("type") == "rectanglelabels":
                results.append(result)

    return results


def yolo_line(result: dict, label_to_id: dict[str, int]) -> str | None:
    value = result.get("value") or {}
    label = label_from_result(result)
    if label is None:
        return None

    x = float(value["x"]) / 100.0
    y = float(value["y"]) / 100.0
    w = float(value["width"]) / 100.0
    h = float(value["height"]) / 100.0

    x_center = x + (w / 2.0)
    y_center = y + (h / 2.0)

    return f"{label_to_id[label]} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"


def safe_stem(image_path: str) -> str:
    name = Path(image_path).name
    stem = Path(name).stem
    return re.sub(r'[<>:"/\\\\|?*]+', "_", stem)


def load_tasks(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("tasks"), list):
        return data["tasks"]
    if isinstance(data, dict):
        return [data]
    raise ValueError("Unsupported Label Studio JSON shape")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, help="Label Studio JSON export file")
    parser.add_argument("--images-root", type=Path, help="Optional root used only for missing-image warnings")
    parser.add_argument("--out", type=Path, help="Output directory for YOLO .txt labels")
    parser.add_argument("--empty", action="store_true", help="Create empty .txt files for images with no boxes")
    args = parser.parse_args()

    args.json = args.json or Path(JSON_FILE)
    args.images_root = args.images_root or Path(IMAGES_ROOT) if IMAGES_ROOT else None
    args.out = args.out or Path(OUTPUT_DIR)
    args.empty = args.empty or CREATE_EMPTY_LABEL_FILES

    return args


def main() -> int:
    args = parse_args()

    if not args.json:
        raise ValueError("Set JSON_FILE in CONFIG or pass --json")
    if not args.out:
        raise ValueError("Set OUTPUT_DIR in CONFIG or pass --out")

    tasks = load_tasks(args.json)
    args.out.mkdir(parents=True, exist_ok=True)

    labels = sorted(
        {
            label
            for task in tasks
            for result in collect_rectangle_results(task)
            for label in [label_from_result(result)]
            if label is not None
        }
    )
    label_to_id = {label: index for index, label in enumerate(labels)}

    written = 0
    skipped = 0
    missing_images = 0

    for task in tasks:
        image_value = str((task.get("data") or {}).get("image") or "")
        if not image_value:
            skipped += 1
            continue

        image_path = clean_image_path(image_value)
        if args.images_root:
            candidate = args.images_root / Path(image_path)
            if not candidate.exists() and Path(image_path).suffix.lower() in IMAGE_EXTS:
                missing_images += 1

        lines = []
        for result in collect_rectangle_results(task):
            try:
                line = yolo_line(result, label_to_id)
            except KeyError:
                line = None
            if line:
                lines.append(line)

        if not lines and not args.empty:
            skipped += 1
            continue

        out_path = args.out / f"{safe_stem(image_path)}.txt"
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1

    (args.out / "classes.txt").write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")

    print(f"tasks: {len(tasks)}")
    print(f"classes: {len(labels)}")
    print(f"label files written: {written}")
    print(f"tasks skipped: {skipped}")
    if args.images_root:
        print(f"missing image path warnings: {missing_images}")
    print(f"output: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
