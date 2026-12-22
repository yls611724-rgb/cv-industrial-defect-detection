from PIL import Image
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter


# =========================
# 1. 定义数据集路径
# =========================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "datasets" / "NEU-DET"

IMAGE_DIR = DATASET_DIR / "IMAGES"
ANNOTATION_DIR = DATASET_DIR / "ANNOTATIONS"


# =========================
# 2. 获取图片和 XML 文件
# =========================

image_files = list(IMAGE_DIR.glob("*.jpg"))
xml_files = list(ANNOTATION_DIR.glob("*.xml"))

print("========== 文件数量检查 ==========")
print("图片数量：", len(image_files))
print("XML数量：", len(xml_files))


# =========================
# 3. 检查图片和 XML 是否匹配
# =========================

image_stems = {path.stem for path in image_files}
xml_stems = {path.stem for path in xml_files}

missing_xml = image_stems - xml_stems
missing_image = xml_stems - image_stems

print("\n========== 文件匹配检查 ==========")
print("缺少 XML 的图片数量：", len(missing_xml))
print("缺少图片的 XML 数量：", len(missing_image))


# =========================
# 4. 统计缺陷类别和目标数量
# =========================

class_counter = Counter()
total_objects = 0

for xml_path in xml_files:

    tree = ET.parse(xml_path)
    root = tree.getroot()

    objects = root.findall("object")

    for obj in objects:

        class_name = obj.find("name").text

        class_counter[class_name] += 1
        total_objects += 1


print("\n========== 缺陷类别统计 ==========")
print("缺陷目标总数量：", total_objects)

# =========================
# 5. Bounding Box 坐标检查
# =========================

invalid_boxes = []
invalid_xml = []
size_mismatch = []

for xml_path in xml_files:

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # 获取图片文件名
        # filename = root.find("filename").text
        # image_path = IMAGE_DIR / filename
        filename = root.find("filename").text.strip()

        image_path = IMAGE_DIR / filename

        # XML中的filename可能没有图片扩展名
        if not image_path.exists():
            image_path = image_path.with_suffix(".jpg")

        # 读取图片实际尺寸
        with Image.open(image_path) as img:
            actual_width, actual_height = img.size

        # 获取 XML 声明的图片尺寸
        xml_width = int(root.find("size/width").text)
        xml_height = int(root.find("size/height").text)

        # 检查 XML 与实际图片尺寸
        if (actual_width, actual_height) != (xml_width, xml_height):
            size_mismatch.append(xml_path.name)

        # 遍历每个缺陷目标
        for obj in root.findall("object"):

            box = obj.find("bndbox")

            xmin = float(box.find("xmin").text)
            ymin = float(box.find("ymin").text)
            xmax = float(box.find("xmax").text)
            ymax = float(box.find("ymax").text)

            # 判断边界框是否合法
            if (
                xmin < 0 or ymin < 0
                or xmax > actual_width
                or ymax > actual_height
                or xmax <= xmin
                or ymax <= ymin
            ):
                invalid_boxes.append({
                    "xml": xml_path.name,
                    "class": obj.find("name").text,
                    "box": (xmin, ymin, xmax, ymax)
                })

    except Exception as e:
        invalid_xml.append({
            "xml": xml_path.name,
            "error": str(e)
        })
    print("\n========== 异常样本详情 ==========")

    for item in invalid_xml[:10]:
        print("文件：", item["xml"])
        print("原因：", item["error"])
        print("-" * 40)


print("\n========== Bounding Box 检查 ==========")
print("非法边界框数量：", len(invalid_boxes))
print("尺寸不匹配图片数量：", len(size_mismatch))
print("解析异常 XML 数量：", len(invalid_xml))

for class_name, count in sorted(class_counter.items()):
    print(f"{class_name}: {count}")

print("缺陷类别总数：", len(class_counter))
import xml.etree.ElementTree as ET

xml_path = ANNOTATION_DIR / "patches_177.xml"
root = ET.parse(xml_path).getroot()

filename = root.find("filename").text

print("XML记录的文件名：", repr(filename))
print("按XML文件名拼接的路径：", IMAGE_DIR / filename)
print("实际存在的同名图片：", list(IMAGE_DIR.glob("patches_177.*")))