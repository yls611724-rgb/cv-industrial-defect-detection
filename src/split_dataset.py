
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

ROOT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT_DIR / "datasets" / "NEU-YOLO" / "images" / "all"
LABEL_DIR = ROOT_DIR / "datasets" / "NEU-YOLO" / "labels" / "all"
ANNOTATION_DIR = ROOT_DIR / "datasets" / "NEU-DET" / "ANNOTATIONS"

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

SEED = 42


def main():
    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

    # 每一行代表一张图片，每一列代表一个类别
    labels = np.zeros(
        (len(image_paths), len(CLASSES)),
        dtype=int
    )

    for i, image_path in enumerate(image_paths):
        xml_path = ANNOTATION_DIR / f"{image_path.stem}.xml"
        root = ET.parse(xml_path).getroot()

        for obj in root.findall("object"):
            class_name = obj.find("name").text.strip()
            class_id = CLASS_TO_ID[class_name]
            labels[i, class_id] = 1

    indices = np.arange(len(image_paths)).reshape(-1, 1)

    # 第一次：70%训练集，30%临时集
    splitter_1 = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=SEED
    )

    train_idx, temp_idx = next(
        splitter_1.split(indices, labels)
    )

    # 第二次：临时集平分为验证集和测试集
    splitter_2 = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=SEED
    )

    val_relative_idx, test_relative_idx = next(
        splitter_2.split(
            indices[temp_idx],
            labels[temp_idx]
        )
    )

    val_idx = temp_idx[val_relative_idx]
    test_idx = temp_idx[test_relative_idx]

    train_images = [image_paths[i] for i in train_idx]
    val_images = [image_paths[i] for i in val_idx]
    test_images = [image_paths[i] for i in test_idx]

    # 输出目录
    for split in ["train", "val", "test"]:
        (ROOT_DIR / "datasets" / "NEU-YOLO" / "images" / split).mkdir(
            parents=True, exist_ok=True
        )
        (ROOT_DIR / "datasets" / "NEU-YOLO" / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

    def copy_split(paths, split):
        import shutil

        for image_path in paths:
            label_path = LABEL_DIR / f"{image_path.stem}.txt"

            shutil.copy2(
                image_path,
                ROOT_DIR / "datasets" / "NEU-YOLO" / "images" / split / image_path.name
            )

            shutil.copy2(
                label_path,
                ROOT_DIR / "datasets" / "NEU-YOLO" / "labels" / split / label_path.name
            )

    copy_split(train_images, "train")
    copy_split(val_images, "val")
    copy_split(test_images, "test")

    print("========== 数据集划分结果 ==========")
    print("Train:", len(train_images))
    print("Val:", len(val_images))
    print("Test:", len(test_images))
    print("Total:", len(train_images) + len(val_images) + len(test_images))

    # 检查三个集合的类别图片分布
    print("\n========== 各集合类别图片数量 ==========")

    for split_name, split_idx in [
        ("Train", train_idx),
        ("Val", val_idx),
        ("Test", test_idx)
    ]:
        counts = labels[split_idx].sum(axis=0)

        print(f"\n{split_name}:")
        for class_name, count in zip(CLASSES, counts):
            print(f"{class_name}: {count}")


if __name__ == "__main__":
    main()
