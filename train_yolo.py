from ultralytics import YOLO
# 加载预训练的 YOLo11n 模型
model = YOLO('yolo11n.pt')  #如果没有下载，会自动从网上下载
# 开始常规训练（使用 CPU）
results = model.train(
    data=r"D:\desktop\202508\消化道息肉检测\data.yaml",
    epochs=50,               # 训练轮数
    imgsz=640,               # 图像大小
    batch=2,                 # 批次大小（CPU 通常支持较小的 batch size）
    name='polyp_yolo11n',# 模型保存的文件夹名
    pretrained=True,
    device='cpu'             # 使用 CPU 进行训练
)


