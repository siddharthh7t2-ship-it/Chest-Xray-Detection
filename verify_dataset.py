
import os

# Dataset location
DATASET_PATH = "chest_xray_dataset"

splits = ["train", "val", "test"]
classes = ["Normal", "Pneumonia", "Tuberculosis"]

image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

print("\n========== DATASET VERIFICATION ==========\n")

total_images = 0

for split in splits:
    print(f"\n{split.upper()} DATASET")
    print("-" * 40)

    split_total = 0

    for class_name in classes:
        folder_path = os.path.join(
            DATASET_PATH, split, class_name
        )

        if not os.path.isdir(folder_path):
            print(f"{class_name}: FOLDER MISSING")
            continue

        images = [
            file for file in os.listdir(folder_path)
            if file.lower().endswith(image_extensions)
        ]

        count = len(images)
        split_total += count

        print(f"{class_name}: {count} images")

    print(f"Total {split}: {split_total}")
    total_images += split_total

print("\n" + "=" * 40)
print(f"TOTAL IMAGES: {total_images}")
print("DATASET VERIFICATION COMPLETED")
print("=" * 40)
