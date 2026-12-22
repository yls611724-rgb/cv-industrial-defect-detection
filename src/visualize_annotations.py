from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT_DIR / "datasets" / "NEU-DET" / "IMAGES"
ANNOTATION_DIR = ROOT_DIR / "datasets" / "NEU-DET" / "ANNOTATIONS"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# 选择一个包含缺陷的样本
xml_path = ANNOTATION_DIR / "scratches_225.xml"

root = ET.parse(xml_path).getroot()

filename = root.find("filename").text.strip()
image_path = IMAGE_DIR / filename

if not image_path.exists():
    image_path = image_path.with_suffix(".jpg")

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

print("图片尺寸：", image.size)

for obj in root.findall("object"):
    class_name = obj.find("name").text
    box = obj.find("bndbox")

    xmin = int(box.find("xmin").text)
    ymin = int(box.find("ymin").text)
    xmax = int(box.find("xmax").text)
    ymax = int(box.find("ymax").text)

    print(
        f"类别：{class_name}, "
        f"Bounding Box：{xmin, ymin, xmax, ymax}"
    )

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

output_path = OUTPUT_DIR / "annotation_preview.jpg"
image.save(output_path)

print("可视化结果保存至：", output_path)