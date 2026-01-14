import os
import yaml
from pathlib import Path

def generate_data_yaml(train_path="train", val_path="val", test_path=None, output_file="data.yaml"):
    """
    生成YOLO训练用的data.yaml文件
    
    Args:
        train_path: 训练集目录路径（默认"train"）
        val_path: 验证集目录路径（默认"val"）
        test_path: 测试集目录路径（可选）
        output_file: 输出的yaml文件名（默认"data.yaml"）
    """
    
    # 获取当前工作目录
    current_dir = Path.cwd()
    
    # 构建完整的目录路径
    train_dir = current_dir / train_path
    val_dir = current_dir / val_path
    
    # 检查目录是否存在
    if not train_dir.exists():
        raise FileNotFoundError(f"训练集目录不存在: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"验证集目录不存在: {val_dir}")
    
    # 检查images和labels子目录
    train_images_dir = train_dir / "images"
    train_labels_dir = train_dir / "labels"
    val_images_dir = val_dir / "images"
    val_labels_dir = val_dir / "labels"
    
    if not train_images_dir.exists():
        raise FileNotFoundError(f"训练集images目录不存在: {train_images_dir}")
    if not train_labels_dir.exists():
        raise FileNotFoundError(f"训练集labels目录不存在: {train_labels_dir}")
    if not val_images_dir.exists():
        raise FileNotFoundError(f"验证集images目录不存在: {val_images_dir}")
    if not val_labels_dir.exists():
        raise FileNotFoundError(f"验证集labels目录不存在: {val_labels_dir}")
    
    # 统计类别信息
    # 检查训练集标签文件来确定类别
    class_ids = set()
    label_files = list(train_labels_dir.glob("*.txt"))
    
    if label_files:
        for label_file in label_files[:10]:  # 检查前10个文件来确定类别
            try:
                with open(label_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            class_id = int(line.split()[0])
                            class_ids.add(class_id)
            except Exception as e:
                print(f"读取标签文件 {label_file} 时出错: {e}")
                continue
    
    # 确定类别数量和名称
    if class_ids:
        num_classes = max(class_ids) + 1
    else:
        num_classes = 1  # 默认值，根据你的数据应该是1类（息肉）
    
    # 根据你的项目，这是消化道息肉检测，应该是单类别
    class_names = ["polyp"]  # 息肉检测单类别
    
    print(f"检测到 {num_classes} 个类别: {class_names}")
    
    # 构建yaml数据
    data = {
        'path': str(current_dir),  # 数据集根目录
        'train': str(train_path + "/images"),  # 训练集图片路径
        'val': str(val_path + "/images"),    # 验证集图片路径
        'nc': num_classes,  # 类别数量
        'names': class_names  # 类别名称
    }
    
    # 如果有测试集，添加到yaml中
    if test_path:
        test_dir = current_dir / test_path
        if test_dir.exists():
            test_images_dir = test_dir / "images"
            if test_images_dir.exists():
                data['test'] = str(test_path + "/images")
                print(f"包含测试集: {test_path}")
    
    # 写入yaml文件
    output_path = current_dir / output_file
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    print(f"data.yaml 文件已生成: {output_path}")
    print(f"文件内容:")
    print("-" * 50)
    with open(output_path, 'r', encoding='utf-8') as f:
        print(f.read())
    print("-" * 50)
    
    return str(output_path)

def validate_dataset_structure():
    """验证数据集结构是否正确"""
    current_dir = Path.cwd()
    
    # 检查必要的目录结构
    required_dirs = [
        "train/images",
        "train/labels", 
        "val/images",
        "val/labels"
    ]
    
    print("验证数据集结构:")
    all_good = True
    
    for dir_path in required_dirs:
        full_path = current_dir / dir_path
        if full_path.exists():
            num_files = len(list(full_path.glob("*")))
            print(f"✓ {dir_path}: {num_files} 个文件")
        else:
            print(f"✗ {dir_path}: 目录不存在")
            all_good = False
    
    return all_good

if __name__ == "__main__":
    print("开始生成YOLO data.yaml文件...")
    print("=" * 50)
    
    # 验证数据集结构
    if validate_dataset_structure():
        print("\n数据集结构验证通过!")
        
        # 生成data.yaml文件
        try:
            yaml_path = generate_data_yaml(
                train_path="train",
                val_path="val", 
                test_path=None,  # 没有测试集
                output_file="data.yaml"
            )
            print(f"\n成功生成data.yaml文件: {yaml_path}")
            
        except Exception as e:
            print(f"生成data.yaml文件时出错: {e}")
    else:
        print("\n数据集结构验证失败，请检查目录结构!")
        print("期望的结构:")
        print("  train/")
        print("    images/")
        print("    labels/")
        print("  val/")
        print("    images/")
        print("    labels/")