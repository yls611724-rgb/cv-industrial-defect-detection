
from pathlib import Path
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT_DIR / "datasets" / "NEU-YOLO" / "images" / "all"
LABEL_DIR = ROOT_DIR / "datasets" / "NEU-YOLO" / "labels" / "all"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

# 选择刚才检查过的同一张图片
image_path = IMAGE_DIR / "scratches_225.jpg"
label_path = LABEL_DIR / "scratches_225.txt"

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

image_width, image_height = image.size

with open(label_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

for line in lines:
    class_id, xc, yc, width, height = map(
        float, line.strip().split()
    )

    # YOLO归一化坐标 → 像素坐标
    xc *= image_width
    yc *= image_height
    width *= image_width
    height *= image_height

    xmin = xc - width / 2
    ymin = yc - height / 2
    xmax = xc + width / 2
    ymax = yc + height / 2

    class_name = CLASSES[int(class_id)]

    draw.rectangle(
        (xmin, ymin, xmax, ymax),
        outline="red",
        width=2
    )

    draw.text(
        (xmin, max(0, ymin - 12)),
        class_name,
        fill="yellow"
    )

output_path = OUTPUT_DIR / "yolo_verify.jpg"
image.save(output_path)

print("原图尺寸：", image.size)
print("标签目标数量：", len(lines))
print("验证图片保存位置：", output_path)
