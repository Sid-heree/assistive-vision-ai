from ultralytics import YOLO

model = YOLO("models/custom/stairs_v1.pt")

for split in ("val", "test"):
    m = model.val(
        data="eval_data.yaml",
        split=split,
        device="cpu",
        plots=True,
        project="eval_runs",
        name=f"stairs_{split}",
        exist_ok=True,
    )
    print(f"\n=== {split.upper()} ===")
    print(f"mAP50:     {m.box.map50:.3f}")
    print(f"mAP50-95:  {m.box.map:.3f}")
    print(f"Precision: {m.box.mp:.3f}")
    print(f"Recall:    {m.box.mr:.3f}")