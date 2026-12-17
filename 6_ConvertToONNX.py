#!/usr/bin/env python3
"""
แปลง YOLO26 Model จาก .pt เป็น .onnx
ใช้งาน ultralytics เพื่อ export model

การติดตั้ง:
    pip install ultralytics onnx

การใช้งาน (ผ่าน code):
    # หมายเหตุ: ชื่อไฟล์ขึ้นต้นด้วยตัวเลข import แบบปกติไม่ได้
    # แนะนำให้รันไฟล์นี้โดยตรง หรือเปลี่ยนชื่อไฟล์เป็น convert_to_onnx.py

    convert_yolo_to_onnx(
        weights="yolo26n.pt",
        output="yolo26n.onnx",
        imgsz=640,
        dynamic=False
    )

หรือเรียกแบบสั้น:
    convert_yolo_to_onnx("yolo26n.pt", "yolo26n.onnx")
"""

from pathlib import Path
import shutil

from ultralytics import YOLO


def convert_yolo_to_onnx(
    weights=None,           # [แก้ไขได้] ไฟล์ .pt ของ YOLO26 model หรือ path
    output=None,            # [แก้ไขได้] ชื่อไฟล์ .onnx ที่จะสร้าง
    imgsz=640,              # ขนาดภาพสำหรับ inference (default 640)
    dynamic=False,          # เปิดใช้งาน dynamic input shape
    opset=12,               # ONNX opset version
    simplify=True           # Simplify model after export
):
    """
    แปลง YOLO26 model จาก .pt เป็น .onnx
    
    Args:
        weights: PathToFileYOLO.pt (เช่น yolo26n.pt) หรือโมเดลที่โหลดแล้วจาก ultralytics
        output: ชื่อไฟล์ .onnx ที่จะสร้าง (ถ้าไม่ระบุใช้ชื่อเดียวกับ weights + .onnx)
        imgsz: ขนาดภาพสำหรับ export (default 640)
        dynamic: เปิด dynamic input shape (default False)
        opset: ONNX opset version (default 12)
        simplify: Simplify model หลัง export (default True)
    
    Returns:
        PathToFile.onnx ที่สร้าง หรือ None ถ้าเกิดข้อผิดพลาด
    """
    
    if weights is None:
        print("Error: ต้องระบุ path ไฟล์ .pt ของ YOLO26 หรือ YOLO model ที่โหลดแล้ว")
        return None

    # ตรวจสอบว่า weights เป็น string/path หรือโมเดลแล้ว
    if isinstance(weights, (str, Path)):
        weights_path = Path(weights)

        # ตรวจสอบว่าไฟล์มีอยู่จริง
        if not weights_path.exists():
            print(f"Error: ไฟล์ไม่พบ: {weights_path}")
            return None

        # สร้างชื่อไฟล์ output ถ้ายังไม่ระบุ
        # ถ้าใส่แค่ชื่อไฟล์ เช่น myModel.onnx จะบันทึกไว้โฟลเดอร์เดียวกับไฟล์ .pt
        if output is None:
            output_path = weights_path.with_suffix(".onnx")
        else:
            output_path = Path(output)
            if not output_path.is_absolute() and output_path.parent == Path("."):
                output_path = weights_path.parent / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Loading YOLO26 model from: {weights_path}")
        
        try:
            # โหลด YOLO26 model
            model = YOLO(str(weights_path))
            
            print(f"\nModel info:")
            print(model)
            
            print(f"\nExporting to ONNX format...")
            print(f"  - Output file: {output_path}")
            print(f"  - Image size: {imgsz}x{imgsz}")
            print(f"  - Dynamic input: {dynamic}")
            print(f"  - Simplify: {simplify}")
            
            # Export model เป็น ONNX
            results = model.export(
                format="onnx",
                imgsz=imgsz,
                dynamic=dynamic,
                opset=opset,
                simplify=simplify
            )
            
            # Ultralytics จะคืน path จริงที่ export สำเร็จ เช่น .../best.onnx
            exported_path = Path(results)

            # ถ้าผู้ใช้กำหนดชื่อ output ไม่ตรงกับ path ที่ Ultralytics สร้าง ให้ย้าย/เปลี่ยนชื่อไฟล์
            if exported_path.resolve() != output_path.resolve():
                if output_path.exists():
                    output_path.unlink()
                shutil.move(str(exported_path), str(output_path))
            
            # ตรวจสอบว่า export สำเร็จ
            if output_path.exists():
                file_size = output_path.stat().st_size
                print(f"\nExport completed successfully!")
                print(f"   Output file: {output_path}")
                print(f"   File size: {file_size / 1024:.2f} KB")
            else:
                print(f"\nExport failed: file not created at {output_path}")
                return None
                
            return str(output_path)
            
        except Exception as e:
            print(f"\nError during export: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    else:
        # weights เป็นโมเดลที่โหลดแล้วจาก ultralytics
        model = weights
        output_path = Path(output or "exported_model.onnx")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Exporting ONNX model from loaded YOLO26 model")
        print(f"  - Output file: {output_path}")
        print(f"  - Image size: {imgsz}x{imgsz}")
        print(f"  - Dynamic input: {dynamic}")
        print(f"  - Simplify: {simplify}")
        
        try:
            # Export model เป็น ONNX
            results = model.export(
                format="onnx",
                imgsz=imgsz,
                dynamic=dynamic,
                opset=opset,
                simplify=simplify
            )
            
            exported_path = Path(results)
            if exported_path.resolve() != output_path.resolve():
                if output_path.exists():
                    output_path.unlink()
                shutil.move(str(exported_path), str(output_path))

            if output_path.exists():
                print(f"\nExport completed successfully!")
                print(f"   Output file: {output_path}")
                return str(output_path)

            print(f"\nExport failed: file not created at {output_path}")
            return None
            
        except Exception as e:
            print(f"\nError during export: {e}")
            import traceback
            traceback.print_exc()
            return None


# ==================== ตัวอย่างการใช้งาน ====================

if __name__ == "__main__":
    print("=" * 60)
    print("YOLO26 ONNX Converter")
    print("=" * 60)

    # ==================== ตั้งค่า (แก้ไขตรงนี้) ====================

    weights = r"best.pt"  # [แก้ไขได้] ใส่ path ไฟล์ .pt ของ YOLO26
    output = r"myModel.onnx"  # [แก้ไขได้] ระบุ path เต็มของไฟล์ .onnx ที่จะสร้าง

    # ==================== ตั้งค่า (แก้ไขตรงนี้) ====================
    
    imgsz = 640  # [แก้ไขได้] ขนาดภาพสำหรับ export
    dynamic = False  # [แก้ไขได้] เปิด dynamic input shape หรือไม่
    opset = 12  # [แก้ไขได้] ONNX opset version
    simplify = True  # [แก้ไขได้] Simplify model หลัง export
    
    print(f"\nConverting: {weights} -> {output}")
    print(f"Parameters:")
    print(f"  - Image size: {imgsz}x{imgsz}")
    print(f"  - Dynamic input: {dynamic}")
    print(f"  - Opset: {opset}")
    print(f"  - Simplify: {simplify}")
    
    print("\nStarting conversion...")
    
    result = convert_yolo_to_onnx(
        weights=weights,
        output=output,
        imgsz=imgsz,
        dynamic=dynamic,
        opset=opset,
        simplify=simplify
    )
    
    if result:
        print(f"\n✅ Conversion successful!")
        print(f"Output file: {result}")
    else:
        print("\n❌ Conversion failed!")
