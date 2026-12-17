from ultralytics import YOLO
import os

BASE_PATH = os.getcwd()
TEST_DATASET_PATH = os.path.join(BASE_PATH, 'dataset', 'test', 'images')

weight = os.path.join(BASE_PATH, 'runs', 'detect', 'train', 'weights', 'best.pt')
mymodel = YOLO(weight)

for file in os.listdir(TEST_DATASET_PATH):
    path = os.path.join(TEST_DATASET_PATH, file)
    result = mymodel.predict(source = path,
                             save = True,
                             imgsz = 640,
                             conf = 0.1)