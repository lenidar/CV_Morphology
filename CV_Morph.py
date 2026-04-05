from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# --- Ask user for image path ---
img_path = input("Enter the path to your binary image: ")

# --- Load image and convert to binary (0 and 255) ---
img = Image.open(img_path).convert("L")
img_array = np.array(img)
binary = (img_array > 128).astype(np.uint8)  # 0 or 1

# --- Define a 3x3 structuring element ---
kernel = np.ones((3, 3), dtype=np.uint8)

def erode(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    output = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = 1 if np.all(region >= kernel) else 0

    return output

def dilate(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    output = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = 1 if np.any(region >= kernel) else 0

    return output

# --- Opening and Closing ---
opened = dilate(erode(binary, kernel), kernel)
closed = erode(dilate(binary, kernel), kernel)

# --- Display results ---
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.title("Original Binary")
plt.imshow(binary, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Opening (Remove Noise)")
plt.imshow(opened, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Closing (Fill Gaps)")
plt.imshow(closed, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()