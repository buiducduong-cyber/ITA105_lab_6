import cv2
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import random

#Bài 1
def bai_1():
    image_folder = "C:\\FPT Polytechnic\\Image1"
    image_paths = [os.path.join(image_folder, f) 
                for f in os.listdir(image_folder) 
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    print("Tổng số ảnh:", len(image_paths))

    def preprocess_image(img_path, augment=False):
        # Đọc ảnh
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize
        img = cv2.resize(img, (224, 224))

        if augment:
            # 1. Horizontal Flip
            if random.random() > 0.5:
                img = cv2.flip(img, 1)

            # 2. Xoay ±15 độ
            angle = random.uniform(-15, 15)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
            img = cv2.warpAffine(img, M, (w, h))

            # 3. Thay đổi độ sáng ±20%
            brightness_factor = random.uniform(0.8, 1.2)
            img = np.clip(img * brightness_factor, 0, 255).astype(np.uint8)

        # Chuyển sang Grayscale
        img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Chuẩn hóa pixel về [0–1]
        img_gray = img_gray / 255.0

        return img_gray

    sample_paths = image_paths[:5]

    original_images = []
    augmented_images = []

    for path in sample_paths:
        # Ảnh gốc (chỉ resize + grayscale + normalize)
        original = preprocess_image(path, augment=False)
        original_images.append(original)

        # Ảnh đã augmentation
        augmented = preprocess_image(path, augment=True)
        augmented_images.append(augmented)

    plt.figure(figsize=(15,6))

    # 5 ảnh gốc
    for i in range(5):
        plt.subplot(2,5,i+1)
        plt.imshow(original_images[i], cmap='gray')
        plt.title("Original")
        plt.axis("off")

    # 5 ảnh augmentation
    for i in range(5):
        plt.subplot(2,5,i+6)
        plt.imshow(augmented_images[i], cmap='gray')
        plt.title("Augmented")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

#Bài 2
def bai_2():
    image_folder = "C:\\FPT Polytechnic\\Image2"

    image_paths = [os.path.join(image_folder, f)
                for f in os.listdir(image_folder)
                if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    print("Tổng số ảnh:", len(image_paths))

    def preprocess_vehicle_image(img_path, augment=False, use_grayscale=False):

        if not os.path.exists(img_path):
            print("Không tìm thấy file:", img_path)
            return None

        img = cv2.imread(img_path)

        if img is None:
            print("Không đọc được ảnh:", img_path)
            return None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize
        img = cv2.resize(img, (224, 224))

        if augment:

            #Gaussian Noise
            noise = np.random.normal(0, 15, img.shape).astype(np.uint8)
            img = cv2.add(img, noise)

            #Brightness ±15%
            brightness_factor = random.uniform(0.85, 1.15)
            img = np.clip(img * brightness_factor, 0, 255).astype(np.uint8)

            #Rotate ±10°
            angle = random.uniform(-10, 10)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
            img = cv2.warpAffine(img, M, (w, h))

        # Tùy chọn chuyển Grayscale
        if use_grayscale:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Normalize [0–1]
        img = img / 255.0

        return img

    sample_paths = image_paths[:5]

    original_images = []
    augmented_images = []

    for path in sample_paths:
        original = preprocess_vehicle_image(path, augment=False, use_grayscale=False)
        augmented = preprocess_vehicle_image(path, augment=True, use_grayscale=False)

        original_images.append(original)
        augmented_images.append(augmented)

    plt.figure(figsize=(15,6))

    for i in range(5):
        plt.subplot(2,5,i+1)
        plt.imshow(original_images[i])
        plt.title("Original")
        plt.axis("off")

    for i in range(5):
        plt.subplot(2,5,i+6)
        plt.imshow(augmented_images[i])
        plt.title("Augmented")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

#Bài 3
def bai_3():
    image_folder = "C:\\FPT Polytechnic\\Image3"

    image_paths = [os.path.join(image_folder, f)
                for f in os.listdir(image_folder)
                if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    print("Tổng số ảnh:", len(image_paths))

    def preprocess_fruit_image(img_path, augment=False):

        if not os.path.exists(img_path):
            print("Không tìm thấy file:", img_path)
            return None

        img = cv2.imread(img_path)

        if img is None:
            print("Không đọc được ảnh:", img_path)
            return None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize về 224x224
        img = cv2.resize(img, (224, 224))

        if augment:

            # 1️⃣ Horizontal Flip
            if random.random() > 0.5:
                img = cv2.flip(img, 1)

            # 2️⃣ Random Crop (cắt 80–100% ảnh)
            crop_percent = random.uniform(0.8, 1.0)
            h, w = img.shape[:2]
            new_h, new_w = int(h * crop_percent), int(w * crop_percent)

            start_x = random.randint(0, w - new_w)
            start_y = random.randint(0, h - new_h)

            img = img[start_y:start_y+new_h, start_x:start_x+new_w]
            img = cv2.resize(img, (224, 224))

            # 3️⃣ Zoom (phóng to nhẹ 1.0–1.2 lần)
            zoom_factor = random.uniform(1.0, 1.2)
            M = cv2.getRotationMatrix2D((112, 112), 0, zoom_factor)
            img = cv2.warpAffine(img, M, (224, 224))

            # 4️⃣ Rotation ±15°
            angle = random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((112, 112), angle, 1)
            img = cv2.warpAffine(img, M, (224, 224))

        # Chuẩn hóa pixel về [0–1]
        img = img / 255.0

        return img

    augmented_images = []

    # Lấy 1 ảnh bất kỳ rồi tạo 9 biến thể
    sample_path = image_paths[0]

    for _ in range(9):
        aug_img = preprocess_fruit_image(sample_path, augment=True)
        augmented_images.append(aug_img)

    plt.figure(figsize=(8,8))

    for i in range(9):
        plt.subplot(3,3,i+1)
        plt.imshow(augmented_images[i])
        plt.axis("off")

    plt.tight_layout()
    plt.show()

#Bài 4
image_folder = "C:\\FPT Polytechnic\\Image4"

image_paths = [os.path.join(image_folder, f)
               for f in os.listdir(image_folder)
               if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

print("Tổng số ảnh:", len(image_paths))

def preprocess_room_image(img_path, augment=False):

    if not os.path.exists(img_path):
        print("Không tìm thấy file:", img_path)
        return None

    img = cv2.imread(img_path)

    if img is None:
        print("Không đọc được ảnh:", img_path)
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize 224x224
    img = cv2.resize(img, (224, 224))

    if augment:

        # 1️⃣ Horizontal Flip
        if random.random() > 0.5:
            img = cv2.flip(img, 1)

        # 2️⃣ Rotate ±15°
        angle = random.uniform(-15, 15)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
        img = cv2.warpAffine(img, M, (w, h))

        # 3️⃣ Brightness ±20%
        brightness_factor = random.uniform(0.8, 1.2)
        img = np.clip(img * brightness_factor, 0, 255).astype(np.uint8)

    # 4️⃣ RGB → Grayscale
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 5️⃣ Normalize [0–1]
    img = img / 255.0

    return img

original_img = preprocess_room_image(image_paths[0], augment=False)

augmented_imgs = []
for _ in range(3):
    aug_img = preprocess_room_image(image_paths[0], augment=True)
    augmented_imgs.append(aug_img)

plt.figure(figsize=(10,4))

# Ảnh gốc
plt.subplot(1,4,1)
plt.imshow(original_img, cmap='gray')
plt.title("Original")
plt.axis("off")

# 3 ảnh augmentation
for i in range(3):
    plt.subplot(1,4,i+2)
    plt.imshow(augmented_imgs[i], cmap='gray')
    plt.title(f"Augmented {i+1}")
    plt.axis("off")

plt.tight_layout()
plt.show()