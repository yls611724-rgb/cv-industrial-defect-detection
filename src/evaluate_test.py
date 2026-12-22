from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

WEIGHTS_PATH = (
    PROJECT_ROOT
    / "runs/industrial_defect/"
    / "yolo26n_no_mosaic_640/weights/best.pt"
)

DATA_YAML = PROJECT_ROOT / "datasets/NEU-YOLO/neu.yaml"


def main():
    model = YOLO(str(WEIGHTS_PATH))

    print("========== 独立测试集评估 ==========")
    print("模型权重：", WEIGHTS_PATH)
    print("数据配置：", DATA_YAML)

    results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=8,
        conf=0.001,
        iou=0.7,
        device="mps",
        plots=True,
        project=str(PROJECT_ROOT / "runs/industrial_defect"),
        name="final_test_640",
        exist_ok=True,
    )

    print("\n========== Test 最终指标 ==========")
    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall: {results.box.mr:.4f}")
    print(f"mAP50: {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")


if __name__ == "__main__":
    main()