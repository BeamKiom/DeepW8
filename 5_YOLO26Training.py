from ultralytics import YOLO
import os
import sys

torch_lib = rf"{sys.prefix}\Lib\site-packages\torch\lib"
bad_tokens = ("NVIDIA\\CUDNN", "NVIDIA GPU Computing Toolkit\\CUDA")

parts = [
    p for p in os.environ.get("PATH", "").split(";")
    if p and not any(token in p for token in bad_tokens)
]

os.environ["PATH"] = ";".join([torch_lib] + parts)
os.add_dll_directory(torch_lib)

print("Using torch DLLs from:", torch_lib)

if __name__ == '__main__':
    model = YOLO('yolo26n.pt')
    result = model.train(data = r'data.yml',
                         epochs = 20,
                         batch = 16)

