
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets" / "NEU-YOLO"

splits = ["train", "val", "test"]

image_stems = {}
errors = []

for split in splits:
    image_dir = DATA_DIR / "images" / split
    label_dir = DATA_DIR / "labels" / split

    images = list(image_dir.glob("*.jpg"))
    labels = list(label_dir.glob("*.txt"))

    image_names = {p.stem for p in images}
    label_names = {p.stem for p in labels}

    print(f"\n{split}:")
    print("图片数量：", len(images))
    print("标签数量：", len(labels))

    missing_labels = image_names - label_names
    missing_images = label_names - image_names

    print("缺少标签：", len(missing_labels))
    print("缺少图片：", len(missing_images))

    image_stems[split] = image_names

    if missing_labels or missing_images:
        errors.append(f"{split} 图片标签不匹配")

# 检查不同集合之间是否有重复图片
print("\n========== 数据泄漏检查 ==========")

for i in range(len(splits)):
    for j in range(i + 1, len(splits)):
        a = splits[i]
        b = splits[j]

        overlap = image_stems[a] & image_stems[b]

        print(f"{a} 与 {b} 重复图片数量：", len(overlap))

        if overlap:
            errors.append(f"{a} 与 {b} 存在重复图片")

if errors:
    print("\n检查未通过：")
    for error in errors:
        print(error)
else:
    print("\n所有检查通过！")
