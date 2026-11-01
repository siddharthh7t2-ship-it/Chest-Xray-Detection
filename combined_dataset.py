from pathlib import Path
from collections import defaultdict
import random
import shutil
import hashlib

# Original dataset locations
PNEUMONIA_DIR = Path("dataset/chestxray/chest_xray/chest_xray")
TB_DIR = Path("tb_split")
OUTPUT_DIR = Path("chest_xray_dataset")

random.seed(42)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASSES = ["Normal", "Pneumonia", "Tuberculosis"]
SPLITS = ["train", "val", "test"]


def get_images(folder):
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder.resolve()}")

    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def image_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_images(images, split, class_name):
    destination = OUTPUT_DIR / split / class_name
    destination.mkdir(parents=True, exist_ok=True)

    for i, image in enumerate(images, start=1):
        # Use unique names to avoid filename collisions
        target = destination / f"{class_name}_{i:06d}{image.suffix.lower()}"
        shutil.copy2(image, target)


# Stop if output already exists, so existing results aren't overwritten.
if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"{OUTPUT_DIR.resolve()} already exists. "
        "Rename it or move it before running this script again."
    )

# 1. Normal and Tuberculosis come from tb_split.
for split in SPLITS:
    for class_name in ["Normal", "Tuberculosis"]:
        source = TB_DIR / split / class_name
        images = get_images(source)
        copy_images(images, split, class_name)
        print(f"{split}/{class_name}: {len(images)} images")

# 2. Combine Pneumonia train + val, then create a fresh 85/15 split.
pneumonia_train = get_images(PNEUMONIA_DIR / "train" / "PNEUMONIA")
pneumonia_val = get_images(PNEUMONIA_DIR / "val" / "PNEUMONIA")

pneumonia_trainval = pneumonia_train + pneumonia_val
random.shuffle(pneumonia_trainval)

cutoff = int(len(pneumonia_trainval) * 0.85)
new_train = pneumonia_trainval[:cutoff]
new_val = pneumonia_trainval[cutoff:]

copy_images(new_train, "train", "Pneumonia")
copy_images(new_val, "val", "Pneumonia")

# 3. Keep the original Pneumonia test set separate.
pneumonia_test = get_images(PNEUMONIA_DIR / "test" / "PNEUMONIA")
copy_images(pneumonia_test, "test", "Pneumonia")

print(f"train/Pneumonia: {len(new_train)} images")
print(f"val/Pneumonia: {len(new_val)} images")
print(f"test/Pneumonia: {len(pneumonia_test)} images")

# 4. Print final counts for all classes.
print("\nFINAL DATASET COUNTS")
print("=" * 45)

for split in SPLITS:
    print(f"\n{split.upper()}")
    for class_name in CLASSES:
        folder = OUTPUT_DIR / split / class_name
        count = sum(
            1 for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )
        print(f"{class_name}: {count}")

print("\nDataset preparation completed.")
print("Original datasets were not changed.")