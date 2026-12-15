"""
Dataset audit utility for data quality / retraining planning.

Outputs:
- class counts
- tiny class warning
- duplicate filename collisions
- simple image readability stats
"""

import os
import json
from collections import defaultdict

import cv2


def audit_dataset(root="data/train", min_images_per_class=100):
    report = {
        "root": root,
        "classes": {},
        "summary": {},
    }

    if not os.path.exists(root):
        raise FileNotFoundError(f"Dataset path not found: {root}")

    total_images = 0
    unreadable = 0
    tiny_classes = []
    name_collisions = defaultdict(list)

    class_dirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    for cls in sorted(class_dirs):
        cls_path = os.path.join(root, cls)
        images = [
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]

        total_images += len(images)
        if len(images) < min_images_per_class:
            tiny_classes.append({"class": cls, "count": len(images)})

        bad = 0
        for fn in images:
            img_path = os.path.join(cls_path, fn)
            if cv2.imread(img_path) is None:
                bad += 1
            name_collisions[fn].append(cls)
        unreadable += bad

        report["classes"][cls] = {
            "count": len(images),
            "unreadable": bad,
        }

    collisions = [
        {"filename": fn, "classes": sorted(list(set(classes))), "class_count": len(set(classes))}
        for fn, classes in name_collisions.items()
        if len(set(classes)) > 1
    ]

    report["summary"] = {
        "class_count": len(class_dirs),
        "total_images": total_images,
        "unreadable_images": unreadable,
        "tiny_classes": tiny_classes,
        "cross_class_filename_collisions": sorted(collisions, key=lambda x: x["class_count"], reverse=True)[:100],
    }
    return report


if __name__ == "__main__":
    out = audit_dataset()
    os.makedirs("models", exist_ok=True)
    out_path = os.path.join("models", "dataset_audit_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Audit report written: {out_path}")
    print(
        f"Classes: {out['summary']['class_count']}, "
        f"Images: {out['summary']['total_images']}, "
        f"Unreadable: {out['summary']['unreadable_images']}"
    )
