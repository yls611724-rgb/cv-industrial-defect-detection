import numpy as np
from pathlib import Path
from ultralytics import YOLO

fn_details = []

# 1. 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 2. 最佳权重路径
#WEIGHTS_PATH = PROJECT_ROOT / "runs/industrial_defect/yolo26n_baseline/weights/best.pt"
# #WEIGHTS_PATH = (
#     PROJECT_ROOT
#     / "runs/industrial_defect/yolo26n_no_mosaic/weights/best.pt"
# )
WEIGHTS_PATH = (
    PROJECT_ROOT
    / "runs/industrial_defect/"
    / "yolo26n_no_mosaic_640/weights/best.pt"
)
# 3. 加载模型
model = YOLO(str(WEIGHTS_PATH))

# 4. 打印模型类别
print("模型类别：", model.names)

# 验证集图片目录
VAL_IMAGES = PROJECT_ROOT / "datasets/NEU-YOLO/images/val"

# 预测结果保存目录
#OUTPUT_DIR = PROJECT_ROOT / "outputs/error_analysis"
#OUTPUT_DIR = PROJECT_ROOT / "outputs/error_analysis_no_mosaic"
OUTPUT_DIR = PROJECT_ROOT / "outputs/error_analysis_640"
# 执行预测
results = model.predict(
    source=str(VAL_IMAGES),
    imgsz=640,
    conf=0.001,  #置信度低于0.25的预测框不保留
    iou=0.7,
    device="mps",
    save=True,
    project=str(OUTPUT_DIR),
    #name="baseline_predictions",
    name="low_conf_predictions",
    exist_ok=True
)

print("预测完成！")
print("处理图片数量：", len(results))
#print("预测结果目录：", OUTPUT_DIR / "baseline_predictions")
print("预测结果目录：", OUTPUT_DIR / "low_conf_predictions")

# ==============================
# 真实标注与预测结果匹配
# ==============================

LABEL_DIR = PROJECT_ROOT / "datasets/NEU-YOLO/labels/val"

IOU_THRESHOLD = 0.5

# 每个类别的统计结果
stats = {
    class_id: {"TP": 0, "FP": 0, "FN": 0}
    for class_id in model.names
}


def calculate_iou(box1, box2):
    """计算两个 XYXY 边界框的 IoU"""

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0

# ==========================================
# 1. 缓存每张图片的 GT 和低阈值预测框
# ==========================================

samples = []

for result in results:

    height, width = result.orig_shape

    image_path = Path(result.path)
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    # 读取真实框
    gt_boxes = []

    with open(label_path, "r") as f:
        for line in f:
            values = list(map(float, line.strip().split()))

            class_id = int(values[0])
            cx, cy, w, h = values[1:]

            xmin = (cx - w / 2) * width
            ymin = (cy - h / 2) * height
            xmax = (cx + w / 2) * width
            ymax = (cy + h / 2) * height

            gt_boxes.append({
                "class_id": class_id,
                "box": [xmin, ymin, xmax, ymax]
            })

    # 读取预测框，保留置信度
    pred_boxes = []

    if result.boxes is not None and len(result.boxes) > 0:

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()

        for box, class_id, confidence in zip(
            boxes, classes, confidences
        ):
            pred_boxes.append({
                "class_id": int(class_id),
                "box": box.tolist(),
                "confidence": float(confidence)
            })

    samples.append({
        "image": image_path.name,
        "gt_boxes": gt_boxes,
        "pred_boxes": pred_boxes
    })


# ==========================================
# 2. 离线扫描不同置信度阈值
# ==========================================

CONF_THRESHOLDS = [
    0.05, 0.06, 0.07, 0.08, 0.09,
    0.10, 0.11, 0.12, 0.13, 0.14,
    0.15, 0.16, 0.17, 0.18, 0.19,
    0.20, 0.21, 0.22, 0.23, 0.24, 0.25
]

threshold_results = {}

for conf_threshold in CONF_THRESHOLDS:

    current_stats = {
        class_id: {"TP": 0, "FP": 0, "FN": 0}
        for class_id in model.names
    }

    current_error_records = []
    current_fn_details = []

    # 遍历每张图片
    for sample in samples:

        image_name = sample["image"]
        gt_boxes = sample["gt_boxes"]

        # 根据当前阈值过滤预测框
        pred_boxes = [
            item for item in sample["pred_boxes"]
            if item["confidence"] >= conf_threshold
        ]

        # 逐类别匹配
        for class_id in model.names:

            class_gt = [
                item for item in gt_boxes
                if item["class_id"] == class_id
            ]

            class_pred = [
                item for item in pred_boxes
                if item["class_id"] == class_id
            ]

            # 按置信度从高到低排序
            class_pred.sort(
                key=lambda x: x["confidence"],
                reverse=True
            )

            matched_gt = set()

            tp = 0
            fp = 0

            # 一对一贪心匹配
            for pred in class_pred:

                best_iou = 0
                best_gt_index = -1

                for gt_index, gt in enumerate(class_gt):

                    if gt_index in matched_gt:
                        continue

                    iou = calculate_iou(
                        pred["box"],
                        gt["box"]
                    )

                    if iou > best_iou:
                        best_iou = iou
                        best_gt_index = gt_index

                if best_iou >= IOU_THRESHOLD:
                    tp += 1
                    matched_gt.add(best_gt_index)
                else:
                    fp += 1

            fn = len(class_gt) - len(matched_gt)

            current_stats[class_id]["TP"] += tp
            current_stats[class_id]["FP"] += fp
            current_stats[class_id]["FN"] += fn

            current_error_records.append({
                "image": image_name,
                "class": model.names[class_id],
                "GT": len(class_gt),
                "Pred": len(class_pred),
                "TP": tp,
                "FP": fp,
                "FN": fn
            })

            # 记录未匹配的真实框，供后续 FN 分析
            for gt_index, gt in enumerate(class_gt):

                if gt_index in matched_gt:
                    continue

                max_same_iou = 0.0
                max_any_iou = 0.0
                best_any_class = None

                for pred in pred_boxes:

                    iou = calculate_iou(
                        gt["box"],
                        pred["box"]
                    )

                    if iou > max_any_iou:
                        max_any_iou = iou
                        best_any_class = pred["class_id"]

                    if pred["class_id"] == class_id:
                        max_same_iou = max(max_same_iou, iou)

                current_fn_details.append({
                    "image": image_name,
                    "class": model.names[class_id],
                    "max_same_iou": max_same_iou,
                    "max_any_iou": max_any_iou,
                    "best_any_class": (
                        model.names[best_any_class]
                        if best_any_class is not None
                        else "None"
                    )
                })

    threshold_results[conf_threshold] = {
        "stats": current_stats,
        "error_records": current_error_records,
        "fn_details": current_fn_details
    }


# ==========================================
# 3. 输出阈值扫描结果
# ==========================================

print("\n========== 置信度阈值扫描结果 ==========")

for conf_threshold, data in threshold_results.items():

    stats_now = data["stats"]

    print(f"\n置信度阈值：{conf_threshold}")

    total_tp = sum(v["TP"] for v in stats_now.values())
    total_fp = sum(v["FP"] for v in stats_now.values())
    total_fn = sum(v["FN"] for v in stats_now.values())

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    crazing = stats_now[0]

    c_tp = crazing["TP"]
    c_fp = crazing["FP"]
    c_fn = crazing["FN"]

    c_precision = c_tp / (c_tp + c_fp) if c_tp + c_fp > 0 else 0
    c_recall = c_tp / (c_tp + c_fn) if c_tp + c_fn > 0 else 0

    c_f1 = (
        2 * c_precision * c_recall / (c_precision + c_recall)
        if c_precision + c_recall > 0 else 0
    )

    print(
        f"整体：TP={total_tp}, FP={total_fp}, FN={total_fn} | "
        f"P={precision:.4f}, R={recall:.4f}, F1={f1:.4f}"
    )

    print(
        f"crazing：TP={c_tp}, FP={c_fp}, FN={c_fn} | "
        f"P={c_precision:.4f}, R={c_recall:.4f}, F1={c_f1:.4f}"
    )


# ==========================================
# 4. 选择 0.25 阈值作为原 Baseline 对照
# ==========================================

SELECTED_THRESHOLD = 0.25

stats = threshold_results[SELECTED_THRESHOLD]["stats"]
error_records = threshold_results[SELECTED_THRESHOLD]["error_records"]
fn_details = threshold_results[SELECTED_THRESHOLD]["fn_details"]
# ==============================
# 输出统计结果
# ==============================

print("\n========== 验证集错误分析 ==========")

for class_id, values in stats.items():

    tp = values["TP"]
    fp = values["FP"]
    fn = values["FN"]

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    print(f"\n类别：{model.names[class_id]}")
    print(f"TP：{tp}")
    print(f"FP：{fp}")
    print(f"FN：{fn}")
    print(f"Precision：{precision:.4f}")
    print(f"Recall：{recall:.4f}")

import csv

csv_path = OUTPUT_DIR / "error_report.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image", "class", "GT",
            "Pred", "TP", "FP", "FN"
        ]
    )

    writer.writeheader()
    writer.writerows(error_records)

print("\n错误分析报告已保存：", csv_path)

# 找出 crazing 漏检最多的10张图片
crazing_errors = [
    item for item in error_records
    if item["class"] == "crazing"
]

crazing_errors.sort(
    key=lambda x: x["FN"],
    reverse=True
)

print("\n========== crazing 漏检最多的10张图片 ==========")

for item in crazing_errors[:10]:
    print(
        f'{item["image"]} | '
        f'GT={item["GT"]} | '
        f'Pred={item["Pred"]} | '
        f'TP={item["TP"]} | '
        f'FN={item["FN"]}'
    )

import cv2

# 选择漏检严重的图片
TARGET_IMAGES = [
    "crazing_114.jpg",
    "crazing_118.jpg",
    "crazing_13.jpg",
    "crazing_183.jpg",
    "crazing_216.jpg",
    "crazing_267.jpg"
]

VIS_DIR = OUTPUT_DIR / "gt_vs_prediction"
VIS_DIR.mkdir(parents=True, exist_ok=True)

for result in results:

    image_name = Path(result.path).name

    if image_name not in TARGET_IMAGES:
        continue

    height, width = result.orig_shape

    # 复制原图
    image = result.orig_img.copy()

    # 读取真实标签
    label_path = LABEL_DIR / f"{Path(image_name).stem}.txt"

    with open(label_path, "r") as f:
        for line in f:

            values = list(map(float, line.strip().split()))
            class_id = int(values[0])
            cx, cy, w, h = values[1:]

            x1 = int((cx - w / 2) * width)
            y1 = int((cy - h / 2) * height)
            x2 = int((cx + w / 2) * width)
            y2 = int((cy + h / 2) * height)

            # 黄色框：真实标注 GT
            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 255), 1
            )

            cv2.putText(
                image,
                f"GT:{model.names[class_id]}",
                (x1, max(y1 - 3, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 255),
                1
            )

    # 绿色框：模型预测
    if result.boxes is not None:

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].cpu().numpy()
            )

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 1
            )

            cv2.putText(
                image,
                f"Pred:{model.names[class_id]} {confidence:.2f}",
                (x1, min(y2 + 12, height - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 0),
                1
            )

    save_path = VIS_DIR / image_name
    cv2.imwrite(str(save_path), image)

print("\nGT与预测框对比图已保存：", VIS_DIR)

from collections import defaultdict

# 统计每个类别的框尺寸
box_stats = defaultdict(list)

for result in results:

    image_name = Path(result.path).name
    label_path = LABEL_DIR / f"{Path(image_name).stem}.txt"

    height, width = result.orig_shape

    with open(label_path, "r") as f:

        for line in f:

            values = list(map(float, line.strip().split()))
            class_id = int(values[0])

            cx, cy, w, h = values[1:]

            box_width = w * width
            box_height = h * height
            box_area = box_width * box_height

            box_stats[class_id].append({
                "width": box_width,
                "height": box_height,
                "area": box_area,
                "ratio": box_width / max(box_height, 1e-6)
            })


print("\n========== 各类别真实框尺寸统计 ==========")

for class_id, boxes in box_stats.items():

    widths = np.array([b["width"] for b in boxes])
    heights = np.array([b["height"] for b in boxes])
    areas = np.array([b["area"] for b in boxes])
    ratios = np.array([b["ratio"] for b in boxes])

    print(f"\n类别：{model.names[class_id]}")
    print(f"目标数量：{len(boxes)}")
    print(f"平均宽度：{widths.mean():.2f}px")
    print(f"平均高度：{heights.mean():.2f}px")
    print(f"平均面积：{areas.mean():.2f}px²")
    print(f"平均宽高比：{ratios.mean():.2f}")

print("\n========== crazing 漏检原因分析 ==========")

crazing_fn = [
    item for item in fn_details
    if item["class"] == "crazing"
]

crazing_fn.sort(
    key=lambda x: x["max_any_iou"],
    reverse=True
)

for item in crazing_fn:

    print(
        f'{item["image"]} | '
        f'same_IoU={item["max_same_iou"]:.3f} | '
        f'any_IoU={item["max_any_iou"]:.3f} | '
        f'best_class={item["best_any_class"]}'
    )

# 统计 crazing 漏检目标的 IoU 分布
ious = np.array([
    item["max_any_iou"]
    for item in fn_details
    if item["class"] == "crazing"
])

print("\n========== crazing 漏检类型统计 ==========")
print("漏检总数：", len(ious))
print("存在预测框重叠（IoU > 0）：", np.sum(ious > 0))
print("完全没有重叠（IoU = 0）：", np.sum(ious == 0))
print("有一定重叠（0.1 ≤ IoU < 0.5）：",
      np.sum((ious >= 0.1) & (ious < 0.5)))
print("接近匹配阈值（0.4 ≤ IoU < 0.5）：",
      np.sum((ious >= 0.4) & (ious < 0.5)))
print("达到 IoU 0.5：", np.sum(ious >= 0.5))
