import csv
from pathlib import Path
import xml.etree.ElementTree as ET
import shutil

ROOT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT_DIR / "datasets" / "NEU-DET" / "IMAGES"
ANNOTATION_DIR = ROOT_DIR / "datasets" / "NEU-DET" / "ANNOTATIONS"

OUTPUT_DIR = ROOT_DIR / "datasets" / "NEU-YOLO"
OUTPUT_IMAGE_DIR = OUTPUT_DIR / "images" / "all"
OUTPUT_LABEL_DIR = OUTPUT_DIR / "labels" / "all"

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

CLASS_TO_ID = {
    name: index for index, name in enumerate(CLASSES)
}


def voc_to_yolo(xmin, ymin, xmax, ymax, image_width, image_height):
    """将 VOC 像素坐标转换为 YOLO 归一化坐标。"""

    x_center = (xmin + xmax) / 2 / image_width
    y_center = (ymin + ymax) / 2 / image_height

    box_width = (xmax - xmin) / image_width
    box_height = (ymax - ymin) / image_height

    return x_center, y_center, box_width, box_height


def main():
    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(ANNOTATION_DIR.glob("*.xml"))

    converted_images = 0
    converted_objects = 0
    duplicate_objects = 0
    duplicate_records = []

    for xml_path in xml_files:
        root = ET.parse(xml_path).getroot()

        filename = root.find("filename").text.strip()
        image_path = IMAGE_DIR / filename

        if not image_path.exists():
            image_path = image_path.with_suffix(".jpg")

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image_width = int(root.find("size/width").text)
        image_height = int(root.find("size/height").text)

        yolo_lines = []
        seen_annotations = set()

        for obj in root.findall("object"):
            class_name = obj.find("name").text.strip()

            if class_name not in CLASS_TO_ID:
                raise ValueError(
                    f"未知类别：{class_name}, 文件：{xml_path.name}"
                )

            box = obj.find("bndbox")

            xmin = float(box.find("xmin").text)
            ymin = float(box.find("ymin").text)
            xmax = float(box.find("xmax").text)
            ymax = float(box.find("ymax").text)

            # 使用原始类别和坐标作为唯一标识
            annotation_key = (
                class_name, xmin, ymin, xmax, ymax
            )

            # 检查是否存在完全重复的标注
            if annotation_key in seen_annotations:
                duplicate_objects += 1

                duplicate_records.append({
                    "image": xml_path.name,
                    "class": class_name,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                })

                continue

            seen_annotations.add(annotation_key)

            class_id = CLASS_TO_ID[class_name]

            x_center, y_center, width, height = voc_to_yolo(
                xmin, ymin, xmax, ymax,
                image_width, image_height
            )

            values = [
                x_center, y_center, width, height
            ]

            if not all(0 <= value <= 1 for value in values):
                raise ValueError(
                    f"归一化坐标越界：{xml_path.name}, {values}"
                )

            yolo_lines.append(
                f"{class_id} "
                + " ".join(f"{value:.6f}" for value in values)
            )

            converted_objects += 1

        label_path = OUTPUT_LABEL_DIR / f"{xml_path.stem}.txt"

        label_path.write_text(
            "\n".join(yolo_lines) + "\n",
            encoding="utf-8"
        )

        target_image = OUTPUT_IMAGE_DIR / image_path.name
        shutil.copy2(image_path, target_image)

        converted_images += 1

    # 保存重复标注清洗报告
    report_dir = ROOT_DIR / "outputs" / "data_quality"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / "duplicate_annotation_report.csv"

    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "image", "class",
            "xmin", "ymin", "xmax", "ymax"
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(duplicate_records)

    print("========== VOC → YOLO 转换结果 ==========")
    print("转换图片数量：", converted_images)
    print("生成标签数量：", len(list(OUTPUT_LABEL_DIR.glob("*.txt"))))
    print("去重后目标数量：", converted_objects)
    print("过滤重复目标数量：", duplicate_objects)
    print("重复标注报告：", report_path)
    print("输出目录：", OUTPUT_DIR)


if __name__ == "__main__":
    main()
