from pathlib import Path
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_DIR = PROJECT_ROOT / "datasets/NEU-DET/ANNOTATIONS"


def main():
    xml_files = sorted(ANNOTATIONS_DIR.glob("*.xml"))

    total_objects = 0
    total_duplicate_objects = 0
    affected_images = []

    for xml_path in xml_files:
        root = ET.parse(xml_path).getroot()

        seen = set()
        duplicates = []

        for obj in root.findall("object"):
            name = obj.findtext("name")

            box = obj.find("bndbox")

            xmin = int(float(box.findtext("xmin")))
            ymin = int(float(box.findtext("ymin")))
            xmax = int(float(box.findtext("xmax")))
            ymax = int(float(box.findtext("ymax")))

            annotation = (name, xmin, ymin, xmax, ymax)
            total_objects += 1

            if annotation in seen:
                duplicates.append(annotation)
                total_duplicate_objects += 1
            else:
                seen.add(annotation)

        if duplicates:
            affected_images.append({
                "image": xml_path.name,
                "duplicate_count": len(duplicates),
                "duplicates": duplicates
            })

    print("========== VOC 重复标注审计 ==========")
    print("XML 文件数量：", len(xml_files))
    print("目标框总数：", total_objects)
    print("存在重复标注的图片数量：", len(affected_images))
    print("重复目标框总数：", total_duplicate_objects)

    print("\n========== 重复标注明细 ==========")

    for item in affected_images:
        print(
            f"\n{item['image']} | "
            f"重复数量：{item['duplicate_count']}"
        )

        for annotation in item["duplicates"]:
            print("  ", annotation)


if __name__ == "__main__":
    main()