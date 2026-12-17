import yaml
import os

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

''' Dataset directory [ Change it ] '''
DATASET_DIR = r'C:\Users\HP\Desktop\Deep\เรียนในห้อง\W9\OneDrive_1_14-12-2569\dataset'

''' Path of classes.txt [ Change it ] '''
CLASSES_FILE = r'C:\Users\HP\Desktop\Deep\เรียนในห้อง\W9\OneDrive_1_14-12-2569\labels\classes.txt'

# ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

# Read classes
with open(CLASSES_FILE, 'r', encoding='utf-8') as f:
    classnames = [
        line.strip()
        for line in f
        if line.strip()
    ]

# Number of classes
nc = len(classnames)

names_dict = {
    i: name
    for i, name in enumerate(classnames)
}

# YOLO dataset config
config_data = {
    'path': DATASET_DIR,
    'train': 'train\images',
    'val': 'valid\images',
    'test': 'test\images',
    'nc': nc,
    'names': names_dict
}

# Write YAML
output_file = 'data.yml'

with open(output_file, 'w', encoding='utf-8') as file:
    yaml.safe_dump(
        config_data,
        file,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True
    )

print("YAML file created successfully!")
print(f"Number of classes: {nc}")
print(f"Classes: {classnames}")
print(f"Saved to: {os.path.abspath(output_file)}")