from ultralytics import YOLO
import cv2
import os
from pathlib import Path

def detect_polyps_simple(image_path, model_path=None, save_result=True):
    """
    使用YOLO模型检测图片中的息肉 - 简化版本
    
    Args:
        image_path: 输入图片路径
        model_path: 模型文件路径，如果为None则使用最新的last.pt
        save_result: 是否保存结果图片
    
    Returns:
        detection_count: 检测到的息肉数量
    """
    
    # 如果未指定模型路径，使用最新的last.pt
    if model_path is None:
        runs_dir = Path("runs/detect")
        if runs_dir.exists():
            train_dirs = [d for d in runs_dir.iterdir() if d.is_dir()]
            if train_dirs:
                latest_dir = max(train_dirs, key=lambda x: x.stat().st_mtime)
                last_model = latest_dir / "weights" / "last.pt"
                if last_model.exists():
                    model_path = str(last_model)
                    print(f"使用模型: {model_path}")
                else:
                    print("未找到模型文件")
                    return 0
            else:
                print("未找到训练目录")
                return 0
        else:
            print("未找到runs/detect目录")
            return 0
    
    # 加载模型
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"加载模型失败: {e}")
        return 0
    
    # 检查图片文件是否存在
    if not os.path.exists(image_path):
        print(f"图片文件不存在: {image_path}")
        return 0
    
    # 进行推理
    try:
        # 进行预测
        results = model(image_path)
        
        # 获取检测结果
        detection_count = 0
        boxes_list = []
        confidences_list = []
        
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    # 获取边界框坐标
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # 获取置信度分数
                    conf = box.conf[0].cpu().numpy()
                    
                    # 添加到列表
                    boxes_list.append([int(x1), int(y1), int(x2), int(y2)])
                    confidences_list.append(conf)
                    detection_count += 1
        
        # 保存结果图片
        if save_result and detection_count > 0:
            # 读取原图片
            image = cv2.imread(image_path)
            
            # 绘制检测结果
            for i, bbox in enumerate(boxes_list):
                x1, y1, x2, y2 = bbox
                confidence = confidences_list[i]
                
                # 绘制边界框
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # 绘制标签（包含置信度分数）
                label = f"polyp {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                
                # 绘制标签背景
                cv2.rectangle(image, (x1, y1 - label_size[1] - 4), (x1 + label_size[0], y1), (0, 255, 0), -1)
                
                # 绘制标签文字
                cv2.putText(image, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # 生成输出文件名
            input_path = Path(image_path)
            output_filename = f"{input_path.stem}_result{input_path.suffix}"
            output_path = input_path.parent / output_filename
            
            cv2.imwrite(str(output_path), image)
            print(f"结果已保存: {output_path}")
        
        print(f"检测到 {detection_count} 个息肉")
        return detection_count
        
    except Exception as e:
        print(f"推理过程出错: {e}")
        return 0

def batch_detect_simple(image_folder, model_path=None):
    """
    批量检测文件夹中的图片
    
    Args:
        image_folder: 图片文件夹路径
        model_path: 模型文件路径
    """
    
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # 获取所有图片文件
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(image_folder).glob(f"*{ext}"))
        image_files.extend(Path(image_folder).glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"在 {image_folder} 中未找到图片文件")
        return
    
    print(f"找到 {len(image_files)} 张图片，开始检测...")
    
    total_detections = 0
    
    # 批量检测
    for image_file in image_files:
        print(f"检测: {image_file.name}")
        count = detect_polyps_simple(str(image_file), model_path)
        total_detections += count
    
    print(f"批量检测完成，总共检测到 {total_detections} 个息肉")

if __name__ == "__main__":
    import sys
    
    # 示例用法
    if len(sys.argv) > 1:
        # 命令行参数模式
        image_path = sys.argv[1]
        detect_polyps_simple(image_path)
    else:
        # 交互模式
        print("简单息肉检测")
        print("============")
        
        # 获取图片路径
        image_path = input("请输入图片路径: ").strip()
        
        if not os.path.exists(image_path):
            print(f"路径不存在: {image_path}")
            sys.exit(1)
        
        # 判断是文件还是文件夹
        if os.path.isfile(image_path):
            detect_polyps_simple(image_path)
        else:
            batch_detect_simple(image_path)