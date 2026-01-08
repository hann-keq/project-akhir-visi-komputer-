import albumentations as A
import cv2
import os

# 1. Definisi Transformasi
transform = A.Compose([
    A.RandomBrightnessContrast(brightness_limit=(-0.6, -0.4), contrast_limit=0, p=1.0),
])

input_base = 'G:/tugaskuliah/pythoncoba/dataset/'
output_base = 'G:/tugaskuliah/pythoncoba/dataset_dark/'

# Loop masuk ke setiap folder dan file
for root, dirs, files in os.walk(input_base):
    for filename in files:
        # Hanya proses file gambar
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            
            # Buat path input lengkap
            img_path = os.path.join(root, filename)
            
            # Tentukan path output (menjaga struktur sub-folder)
            relative_path = os.path.relpath(root, input_base)
            target_folder = os.path.join(output_base, relative_path)
            
            if not os.path.exists(target_folder):
                os.makedirs(target_folder)

            # Baca gambar
            img = cv2.imread(img_path)
            if img is not None:
                # Augmentasi
                augmented = transform(image=img)['image']
                
                # Simpan dengan nama yang sama (atau tambah prefix)
                save_path = os.path.join(target_folder, 'dark_' + filename)
                cv2.imwrite(save_path, augmented)
                print(f"Berhasil: {save_path}")

print("--- Augmentasi Selesai! ---")