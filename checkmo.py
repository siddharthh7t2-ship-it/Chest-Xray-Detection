
import os
import hashlib

path = "models/efficientnet_b0_best.pth"

print("File exists:", os.path.exists(path))

if os.path.exists(path):
    print("File size:", os.path.getsize(path), "bytes")

    with open(path, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    print("Checkpoint hash:", file_hash)
