
import os
import torch
import matplotlib.pyplot as plt

from PIL import Image
from tkinter import Tk, filedialog, Text, Scrollbar, RIGHT, Y, BOTH, END
from torchvision import transforms


# ==================================================
# STEP 1: SELECT INPUT X-RAY IMAGE
# ==================================================

root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select Chest X-ray Image",
    filetypes=[
        ("Image Files", "*.png *.jpg *.jpeg *.bmp")
    ]
)

root.destroy()

if not image_path:
    print("No image selected!")
    raise SystemExit


# ==================================================
# STEP 2: LOAD ORIGINAL IMAGE
# ==================================================

raw_image = Image.open(image_path)
original_image = raw_image.convert("RGB")

original_width, original_height = original_image.size


# ==================================================
# STEP 3: DEFINE PREPROCESSING
# ==================================================

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# STEP 4: APPLY PREPROCESSING
# ==================================================

processed_image = preprocess(original_image)


# ==================================================
# STEP 5: PREPARE IMAGES FOR DISPLAY
# ==================================================

resized_image = original_image.resize((224, 224))

display_transform = transforms.Normalize(
    mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
    std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
)

display_image = display_transform(processed_image)
display_image = torch.clamp(display_image, 0, 1)


# ==================================================
# STEP 6: DISPLAY IMAGE WINDOW
# ==================================================

image_fig, axes = plt.subplots(1, 3, figsize=(16, 6))

image_fig.canvas.manager.set_window_title(
    "Chest X-ray Image Preprocessing"
)

image_fig.suptitle(
    "CHEST X-RAY IMAGE PREPROCESSING",
    fontsize=17,
    fontweight="bold"
)

axes[0].imshow(raw_image, cmap="gray")
axes[0].set_title("1. Original Uploaded X-ray")
axes[0].axis("off")

axes[1].imshow(resized_image)
axes[1].set_title("2. Before Normalization (224 × 224)")
axes[1].axis("off")

axes[2].imshow(display_image.permute(1, 2, 0).numpy())
axes[2].set_title("3. After Preprocessing")
axes[2].axis("off")

image_fig.tight_layout(rect=[0, 0, 1, 0.91])


# ==================================================
# STEP 7: CREATE PREPROCESSING INFORMATION
# ==================================================

info_text = f"""
                 PREPROCESSING INFORMATION REPORT

================================================================

IMAGE DETAILS
================================================================

Image name       : {os.path.basename(image_path)}
Original width   : {original_width} pixels
Original height  : {original_height} pixels
Original mode    : {raw_image.mode}
Converted mode   : {original_image.mode}


1. IMAGE LOADING
================================================================

• User selected a chest X-ray image.
• Image loaded successfully.
• Image converted into RGB format.


2. IMAGE RESIZING
================================================================

• Original dimensions : {original_width} × {original_height}
• New dimensions      : 224 × 224 pixels
• Resize transformation applied.


3. TENSOR CONVERSION
================================================================

• Image converted into a PyTorch tensor.
• Pixel values converted into floating-point values.
• Pixel values scaled from 0–255 to 0–1.


4. IMAGE NORMALIZATION
================================================================

• Mean : [0.485, 0.456, 0.406]
• Std  : [0.229, 0.224, 0.225]
• Channel-wise normalization applied.


5. FINAL PROCESSED IMAGE
================================================================

• Tensor shape : {tuple(processed_image.shape)}
• Data type    : {processed_image.dtype}
• Image size   : 224 × 224 pixels
• Framework    : PyTorch


6. OUTPUT FILE
================================================================

• Processed image saved as: input_processed.pt
• Format: PyTorch tensor
• Ready for model input.


================================================================

          PREPROCESSING COMPLETED SUCCESSFULLY

================================================================
"""


# ==================================================
# STEP 8: SAVE PROCESSED IMAGE
# ==================================================

save_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "input_processed.pt"
)

torch.save(processed_image, save_path)


# ==================================================
# STEP 9: CREATE SCROLLABLE INFORMATION WINDOW
# ==================================================

report_window = Tk()

report_window.title("Preprocessing Information Report")
report_window.geometry("950x750")
report_window.minsize(650, 450)

# Create text area
text_area = Text(
    report_window,
    wrap="none",
    font=("Consolas", 11),
    padx=20,
    pady=20,
    bg="white",
    fg="black"
)

# Create vertical scrollbar
scrollbar = Scrollbar(
    report_window,
    orient="vertical",
    command=text_area.yview
)

text_area.configure(
    yscrollcommand=scrollbar.set
)

scrollbar.pack(side=RIGHT, fill=Y)
text_area.pack(side="left", fill=BOTH, expand=True)

# Insert report
text_area.insert(END, info_text)

# Make report read-only
text_area.configure(state="disabled")


# ==================================================
# STEP 10: DISPLAY WINDOWS
# ==================================================

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
print("Processed image saved at:", save_path)
print("Tensor shape:", processed_image.shape)

# Show image window without blocking
plt.show(block=False)

# Start Tkinter event loop
report_window.mainloop()
