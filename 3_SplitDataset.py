import os
import random
import shutil

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

''' Setting PATH of Labels and Images [ Change it ] '''
LABEL_DIR = r'C:\Users\HP\Desktop\Deep\เรียนในห้อง\W9\OneDrive_1_14-12-2569\labels'
IMAGE_DIR = r'C:\Users\HP\Desktop\Deep\เรียนในห้อง\W9\OneDrive_1_14-12-2569\MicrocontrollerDetection'

''' Setting PATH of OUTPUT DIR [ Change it ] '''
OUTPUT_DIR = r'C:\Users\HP\Desktop\Deep\เรียนในห้อง\W9\OneDrive_1_14-12-2569\dataset'

''' Setting Training and Validation Set Ratio [ Change it ] '''
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

if (TRAIN_RATIO + VAL_RATIO) >= 1.0:
    raise f'Sum of Train & Val should less than 1.0'

if os.path.exists(OUTPUT_DIR) and os.path.isdir(OUTPUT_DIR):
    print(f'{OUTPUT_DIR} is already !, skipping create dir . . .')
else:
    for dir_split in ['test', 'train', 'valid']:
        for subclass in ['images', 'labels']:
            os.makedirs(os.path.join(OUTPUT_DIR, dir_split, subclass))

# ดึงรายการไฟล์ทั้งหมดใน IMAGE_DIR
all_files = os.listdir(IMAGE_DIR)
total_files = len(all_files)

# คำนวณจำนวนไฟล์สำหรับชุดฝึกและชุดตรวจสอบข้อมูล
count_train = int(total_files * TRAIN_RATIO)
count_val = int(total_files * VAL_RATIO)
count_test = total_files - (count_train + count_val)

# สุ่มสลับลำดับไฟล์ทั้งหมด
random.shuffle(all_files)

# แบ่งไฟล์เป็นชุดฝึกและชุดตรวจสอบข้อมูล
train_files = all_files[:count_train]
val_files = all_files[count_train:count_train + count_val]
test_files = all_files[count_train + count_val:]  

# แสดงผลจำนวนไฟล์ในแต่ละชุด
print(f'Training Files Count: {len(train_files)}')
print(f'Validation Files Count: {len(val_files)}')
print(f'Test Files Count: {len(test_files)}')  

# คัดลอกไฟล์ไปยัง OUTPUT_DIR
for split_name, files_to_copy in [('train', train_files), ('valid', val_files), ('test', test_files)]:
    for file_name in files_to_copy:
        filename, extname = os.path.splitext(file_name)
        image_source = os.path.join(IMAGE_DIR, file_name)
        label_source = os.path.join(LABEL_DIR, f'{filename}.txt')
        image_destination = os.path.join(OUTPUT_DIR, split_name, 'images', file_name)
        label_destination = os.path.join(OUTPUT_DIR, split_name, 'labels', f'{filename}.txt')
        try:
            shutil.copy(image_source, image_destination)
            shutil.copy(label_source, label_destination)
            print(f'{file_name} has been copied to {split_name}')
        except Exception as e:
            print(f'Error copying {file_name}: {e}')