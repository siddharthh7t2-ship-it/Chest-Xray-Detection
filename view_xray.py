from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

dataset_path = Path("dataset/chestxray")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

images = [
    file for file in dataset_path.rglob("*")
    if file.is_file()
    and file.suffix.lower() in extensions
    and not file.name.startswith("._")
    and "__MACOSX" not in file.parts
]

print("Dataset folder exists:", dataset_path.exists())
print("Valid image candidates:", len(images))

if images:
    image_path = images[0]
    print("First image:", image_path)

    with Image.open(image_path) as image:
        print("Image size:", image.size)
        print("Image mode:", image.mode)

        plt.figure(figsize=(6, 6))
        plt.imshow(image.convert("L"), cmap="gray")
        plt.title(image_path.name)
        plt.axis("off")
        plt.show()
else:
    print("No valid image candidates found.")