
from pathlib import Path
from PIL import Image

# Dataset location
DATASET_DIR = Path("tb_split")

SPLITS = ["train", "val", "test"]
CLASSES = ["Normal", "Tuberculosis"]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

print("=" * 50)
print("CHEST X-RAY DATASET VERIFICATION")
print("=" * 50)

all_ok = True
total_images = 0

for split in SPLITS:
    print(f"\n{split.upper()} DATASET")
    split_count = 0

    for category in CLASSES:
        folder = DATASET_DIR / split / category

        if not folder.is_dir():
            print(f"  MISSING FOLDER: {folder}")
            all_ok = False
            continue

        images = [
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
            and not p.name.startswith("._")
        ]

        valid_count = 0
        invalid_files = []

        for image_path in images:
            try:
                with Image.open(image_path) as img:
                    img.verify()
                valid_count += 1
            except Exception:
                invalid_files.append(image_path.name)

        split_count += len(images)
        total_images += len(images)

        print(f"  {category}: {len(images)} images")
        print(f"    Valid: {valid_count}")
        print(f"    Corrupted/unreadable: {len(invalid_files)}")

        if len(images) == 0 or invalid_files:
            all_ok = False

    print(f"  Total files in {split}: {split_count}")

print("\n" + "=" * 50)
print(f"TOTAL IMAGE FILES: {total_images}")

if all_ok:
    print("RESULT: BASIC DATASET CHECK PASSED")
else:
    print("RESULT: CHECK FAILED — REVIEW THE MESSAGES ABOVE")

print("=" * 50)