# %%
import cv2 as cv
import numpy as np  
import matplotlib.pyplot as plt

img = cv.imread(r"E:\IBA_MS_DS 2026\Computer Vision\Exercises\Grayscaleimage.jpg", cv.IMREAD_GRAYSCALE)
img

# %%
plt.imshow(img, cmap='gray')

# %%
print(img.shape)
print(img.size)

# %%
# 3. Print the data type of the image (e.g., uint8)
print("Image data type:", img.dtype)
cv.imshow("Image", img)

# 4. Display the first 5 × 5 block of pixel values
print("\nFirst 5x5 pixel block:\n", img[0:5, 0:5])

# %%
plt.imshow(img, cmap='gray')
plt.title("Grayscale Image Displayed in Jupyter")
plt.xticks([])  # Hide x-axis ticks
plt.yticks([])  # Hide y-axis ticks
plt.show()

# %%
flipped_image = cv.flip(img, -1)


# %%
plt.imshow(flipped_image, cmap='gray')
plt.title("Flipping the image both vertically and horizontally")
plt.xticks([])  # Hide x-axis ticks
plt.yticks([])  # Hide y-axis ticks
plt.show()

# %%
 # --- 3. Crop the central square region ---
height, width = img.shape[:2]
# Find the smaller dimension to determine the size of the square
square_size = min(height, width)
# Calculate starting coordinates for the central crop
start_y = (height - square_size) // 2
start_x = (width - square_size) // 2
cropped_img = img[start_y:start_y + square_size, start_x:start_x + square_size]
plt.imshow(cropped_img, cmap='gray')
plt.title("Cropping the central square region")
plt.xticks([])  # Hide x-axis ticks
plt.yticks([])  # Hide y-axis ticks
plt.show()

# %%
# --- 4. Resize the image to half its size using nearest-neighbor interpolation ---
new_width = cropped_img.shape[1] // 2
new_height = cropped_img.shape[0] // 2
resized_img = cv.resize(cropped_img, (new_width, new_height), interpolation=cv.INTER_NEAREST)
plt.imshow(resized_img, cmap='gray')
plt.title("Resizing the image to half its size using nearest-neighbor interpolation")
plt.xticks([])  # Hide x-axis ticks
plt.yticks([])  # Hide y-axis ticks     
plt.show()

# %%
lower_range_1 = 100
upper_range_1 = 120
mask_1 = cv.inRange(img, lower_range_1, upper_range_1)

# --- Highlight pixels between 200 and 220 as white ---
lower_range_2 = 200
upper_range_2 = 220
mask_2 = cv.inRange(img, lower_range_2, upper_range_2)

# --- Display the results using Matplotlib ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original Image
axes[0].imshow(img, cmap='gray')
axes[0].set_title("Original Grayscale Image")
axes[0].axis('off')

    # Highlighted Range 100-120
axes[1].imshow(mask_1, cmap='gray')
axes[1].set_title(f"Pixels with Intensity [{lower_range_1}-{upper_range_1}]")
axes[1].axis('off')

    # Highlighted Range 200-220
axes[2].imshow(mask_2, cmap='gray')
axes[2].set_title(f"Pixels with Intensity [{lower_range_2}-{upper_range_2}]")
axes[2].axis('off')

plt.tight_layout()
plt.show()

# %%
import numpy as np
# --- 1. Find the minimum and maximum gray level values ---
min_val = np.min(img)
max_val = np.max(img)
print(f"Original image - Minimum gray level: {min_val}, Maximum gray level: {max_val}")

# --- 2. Normalize the image (contrast stretching) ---
# The formula is: output = (input - min_val) * (255 / (max_val - min_val))
# Using float32 for calculations to prevent overflow, then convert back to uint8
normalized_img = np.zeros_like(img, dtype=np.uint8)
cv.normalize(img, normalized_img, 0, 255, cv.NORM_MINMAX)

# --- 3. Display original and normalized images side by side ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original Image
axes[0].imshow(img, cmap='gray')
axes[0].set_title("Original Image")
axes[0].axis('off')
    
    # Normalized Image
axes[1].imshow(normalized_img)
axes[1].set_title("Normalized Image (Contrast Stretched)")
axes[1].axis('off')
    
plt.tight_layout()
plt.show()

    # --- 4. Display the histograms side by side ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
# Original Histogram
axes[0].hist(img.flatten(), 256, [0, 256], color='blue')
axes[0].set_title("Histogram of Original Image")
axes[0].set_xlabel("Pixel Intensity")
axes[0].set_ylabel("Frequency")
    
# Normalized Histogram
axes[1].hist(normalized_img.flatten(), 256, [0, 256], color='red')
axes[1].set_title("Histogram of Normalized Image")
axes[1].set_xlabel("Pixel Intensity")
axes[1].set_ylabel("Frequency")
    
plt.tight_layout()
plt.show()


# %%
# Compute the histogram
# Arguments: [image], [channels], mask, histSize, ranges
hist = cv.calcHist([img], [0], None, [256], [0, 256])

# Plot the histogram
plt.figure()
plt.title("Grayscale Histogram")
plt.xlabel("Bins")
plt.ylabel("# of Pixels")
plt.plot(hist)
plt.xlim([0, 256])
plt.show()

# %%
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Assuming a grayscale image named 'input_image.jpg'
image = cv2.imread(r"E:\IBA_MS_DS 2026\Computer Vision\Exercises\Grayscaleimage.jpg", cv2.IMREAD_GRAYSCALE)

# Compute histogram using numpy
hist, bins = np.histogram(image.flatten(), 256, [0, 256])

# Plot histogram
plt.figure()
plt.title("Original Histogram")
plt.xlabel("Intensity Value")
plt.ylabel("Pixel Count")
plt.plot(hist)
plt.show()


# %%
# Negative Transform
negative_image = 255 - image

# Log Transform (c=255/log(1+255) for normalization)
c = 255 / np.log(1 + np.max(image))
log_transformed_image = c * np.log(1 + image)
log_transformed_image = np.uint8(log_transformed_image)

# Contrast Stretching
min_val, max_val = np.min(image), np.max(image)
stretched_image = (image - min_val) * (255.0 / (max_val - min_val))
stretched_image = np.uint8(stretched_image)

# %%
equalized_image_opencv = cv2.equalizeHist(image)
# Manual implementation of histogram equalization
hist_manual, bins_manual = np.histogram(image.flatten(), 256, [0, 256])
cdf = hist_manual.cumsum()
cdf_normalized = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min())
equalized_image_manual = cdf_normalized[image]
equalized_image_manual = np.uint8(equalized_image_manual)
# Compute and plot histogram of the equalized image (e.g., using OpenCV)
equalized_hist_opencv, _ = np.histogram(equalized_image_opencv.flatten(), 256, [0, 256])

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original Histogram")
plt.plot(hist)

plt.subplot(1, 2, 2)
plt.title("Equalized Histogram (OpenCV)")
plt.plot(equalized_hist_opencv)
plt.tight_layout()
plt.show()

# %%
# --- Step 3: Display Images ---
# Create a figure with two subplots side-by-side
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot the original image
axes[0].imshow(image, cmap='gray')
axes[0].set_title('Original Image')
axes[0].axis('off')  # Hide axes ticks and labels

# Plot the equalized image
axes[1].imshow(equalized_image_opencv, cmap='gray')
axes[1].set_title('Equalized Image')
axes[1].axis('off')  # Hide axes ticks and labels

# Display the figure with both images
plt.tight_layout()
plt.show()

# %%
import cv2
import numpy as np

# Load images
image1 = cv2.imread(r"E:\IBA_MS_DS 2026\Computer Vision\Exercises\Kitchen_light.png")
image2 = cv2.imread(r"E:\IBA_MS_DS 2026\Computer Vision\Exercises\Kitchen_dark.png")

# Resize image2 to match image1 size
img2_resized = cv2.resize(image2, (image1.shape[1], image1.shape[0]))

# Split channels from image1 and resized image2
b1, g1, r1 = cv2.split(image1)
b2, g2, r2 = cv2.split(img2_resized)

def save_diff_channel(ch1, ch2, channel_name):
    # Calculate difference
    D = ch1.astype(np.int16) - ch2.astype(np.int16)
    
    # Rescale difference to range 0-255
    D_min, D_max = D.min(), D.max()
    D_rescaled = ((D - D_min) * 255 / (D_max - D_min)).astype(np.uint8)
    
    # Save image
    filename = f'diff_{channel_name}.png'
    cv2.imwrite(filename, D_rescaled)
    print(f'Saved {filename}')

# Now save difference images
save_diff_channel(r1, r2, 'R')
save_diff_channel(g1, g2, 'G')
save_diff_channel(b1, b2, 'B')


# %%
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load images
image1 = cv2.imread(r"E:\IBA_MS_DS 2026\Computer Vision\Exercises\Kitchen_light.png")
image2 = cv2.imread(r"E:\IBA_MS_DS 2026\Computer Vision\Exercises\Kitchen_dark.png")

# Resize image2 to match image1 size
img2_resized = cv2.resize(image2, (image1.shape[1], image1.shape[0]))

# Split channels from image1 and resized image2
b1, g1, r1 = cv2.split(image1)
b2, g2, r2 = cv2.split(img2_resized)

def save_diff_channel(ch1, ch2, channel_name):
    # Calculate difference
    D = ch1.astype(np.int16) - ch2.astype(np.int16)
    
    # Rescale difference to range 0-255
    D_min, D_max = D.min(), D.max()
    D_rescaled = ((D - D_min) * 255 / (D_max - D_min)).astype(np.uint8)
    
    # Save image
    filename = f'diff_{channel_name}.png'
    cv2.imwrite(filename, D_rescaled)
    print(f'Saved {filename}')
    return D_rescaled

# Save and get difference images for plotting
diff_r = save_diff_channel(r1, r2, 'R')
diff_g = save_diff_channel(g1, g2, 'G')
diff_b = save_diff_channel(b1, b2, 'B')

# Setup figure with subplots
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Convert BGR to RGB for display
img1_rgb = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
img2_rgb = cv2.cvtColor(img2_resized, cv2.COLOR_BGR2RGB)

# Display original images
axes[0, 0].imshow(img1_rgb)
axes[0, 0].set_title('Image 1 (Light)')
axes[0, 0].axis('off')

axes[0, 1].imshow(img2_rgb)
axes[0, 1].set_title('Image 2 (Dark)')
axes[0, 1].axis('off')

# Display difference channels
axes[1, 0].imshow(diff_r, cmap='gray')
axes[1, 0].set_title('Difference R Channel')
axes[1, 0].axis('off')

axes[1, 1].imshow(diff_g, cmap='gray')
axes[1, 1].set_title('Difference G Channel')
axes[1, 1].axis('off')

axes[1, 2].imshow(diff_b, cmap='gray')
axes[1, 2].set_title('Difference B Channel')
axes[1, 2].axis('off')

# Blank spaces for layout
for ax in axes[1, 1:]:
    ax.axis('off')

plt.tight_layout()
plt.show()


# %%
plt.imshow(stretched_image)


