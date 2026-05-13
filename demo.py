import argparse
import torch
import cv2
import numpy as np
from l2cs import select_device, draw_gaze, getArch, Pipeline, render

# 强制屏蔽 OpenCV 图形界面，根治窗口报错
import os
os.environ["OPENCV_OPENCL_RUNTIME"] = ""
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE"] = "0"

parser = argparse.ArgumentParser()
parser.add_argument('--device', default='cpu', type=str)
parser.add_argument('--snapshot', type=str, required=True)
parser.add_argument('--cam', default=0, type=int)
parser.add_argument('--arch', default='ResNet50', type=str)
args = parser.parse_args()

# 设备
device = select_device(args.device, batch_size=1)
print('Device:', device)

# ✅ 修复：正确加载模型
model = getArch(args.arch, bins=28)
# ✅ 修复：固定输入尺寸（不再用不存在的属性）
img_size = 224

# 加载权重
checkpoint = torch.load(args.snapshot, map_location='cpu')
model.load_state_dict(checkpoint['state_dict'], strict=False)
model = model.to(device)
model.eval()

# 摄像头
cap = cv2.VideoCapture(args.cam)
pipeline = Pipeline(device=device)

print("✅ L2CS-Net 启动成功！正在运行视线追踪...")
print("按 Ctrl + C 停止")

try:
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 核心检测
            bboxes, landmarks, gaze = pipeline.detect_gaze(frame, model, img_size)
            frame = render(frame, bboxes, landmarks, gaze)

except KeyboardInterrupt:
    print("\n🛑 已停止")

finally:
    cap.release()