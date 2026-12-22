from pathlib import Path
import argparse
import csv

from ultralytics import YOLO


# =========================
# 1. 项目路径与默认配置
# =========================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT_DIR
    / "runs"
    / "industrial_defect"
    / "yolo26n_no_mosaic_640"
    / "weights"
    / "best.pt"
)

OUTPUT_DIR = ROOT_DIR / "outputs" / "predictions"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.7
DEVICE = "mps"


# =========================
# 2. 获取待检测图片
# =========================

def collect_images(source: Path):
    if not source.exists():
        raise FileNotFoundError(f"输入路径不存在：{source}")

    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"不支持的图片格式：{source.suffix}")

        return [source]

    if source.is_dir():
        images = [
            path
            for path in source.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        images.sort()

        if not images:
            raise ValueError(f"文件夹中没有找到图片：{source}")

        return images

    raise ValueError("输入路径既不是文件，也不是文件夹")


# =========================
# 3. 执行模型推理
# =========================

def predict(source: Path):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"模型权重不存在：{MODEL_PATH}"
        )

    image_paths = collect_images(source)

    print("\n========== 推理任务 ==========")
    print(f"模型权重：{MODEL_PATH}")
    print(f"待检测图片数量：{len(image_paths)}")
    print(f"输入尺寸：{IMG_SIZE}")
    print(f"置信度阈值：{CONF_THRESHOLD}")
    print(f"NMS IoU阈值：{IOU_THRESHOLD}")
    print(f"运行设备：{DEVICE}")

    # 加载模型
    model = YOLO(str(MODEL_PATH))

    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 执行推理，同时保存带检测框的图片
    results = model.predict(
        source=[str(path) for path in image_paths],
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        device=DEVICE,
        save=True,
        project=str(OUTPUT_DIR),
        name="inference",
        exist_ok=True,
        verbose=False
    )

    # =========================
    # 4. 整理检测结果
    # =========================

    csv_path = OUTPUT_DIR / "inference" / "predictions.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    total_detections = 0
    image_summary = []

    with open(
        csv_path,
        mode="w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image",
            "class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2"
        ])

        for result in results:

            image_name = Path(result.path).name
            boxes = result.boxes

            detection_count = 0 if boxes is None else len(boxes)

            image_summary.append({
                "image": image_name,
                "detection_count": detection_count,
                "status": "detected" if detection_count > 0 else "no_detection"
            })

            if detection_count == 0:
                print(f"{image_name}：未检测到缺陷")
                continue


            xyxy = boxes.xyxy.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            class_ids = boxes.cls.cpu().tolist()

            image_detections = len(boxes)
            total_detections += image_detections

            print(
                f"{image_name}：检测到 "
                f"{image_detections} 个目标"
            )

            for box, confidence, class_id in zip(
                xyxy,
                confidences,
                class_ids
            ):

                class_id = int(class_id)
                class_name = model.names[class_id]

                x1, y1, x2, y2 = box

                writer.writerow([
                    image_name,
                    class_id,
                    class_name,
                    round(confidence, 4),
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2)
                ])

    # 保存图片级检测汇总
    summary_path = OUTPUT_DIR / "inference" / "image_summary.csv"

    with open(
            summary_path,
            mode="w",
            newline="",
            encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["image", "detection_count", "status"]
        )

        writer.writeheader()
        writer.writerows(image_summary)

    print(f"图片级统计记录：{summary_path}")

    # =========================
    # 5. 输出推理总结
    # =========================

    print("\n========== 推理完成 ==========")
    print(f"处理图片数量：{len(results)}")
    print(f"检测目标总数：{total_detections}")
    print(f"结果图片目录：{OUTPUT_DIR / 'inference'}")
    print(f"CSV检测记录：{csv_path}")


# =========================
# 6. 命令行入口
# =========================

def main():

    parser = argparse.ArgumentParser(
        description="NEU-DET工业表面缺陷检测推理系统"
    )

    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="待检测图片路径或图片文件夹路径"
    )

    args = parser.parse_args()

    source = Path(args.source).expanduser()

    predict(source)


if __name__ == "__main__":
    main()