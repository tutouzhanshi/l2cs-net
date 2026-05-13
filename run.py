import torch
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from l2cs import Pipeline, render

# 初始化 matplotlib 实时显示
plt.ion()
fig, ax = plt.subplots(figsize=(8, 6))
img_display = ax.imshow(np.zeros((480, 640, 3), dtype=np.uint8))
ax.axis('off')
plt.title("L2CS-Net 视线追踪（实时画面）")

# 模型路径
CWD = Path(__file__).parent

# 加载模型
gaze_pipeline = Pipeline(
    weights=CWD / "models" / "L2CSNet_gaze360.pkl",
    arch="ResNet50",
    device=torch.device("cpu")
)

# 打开摄像头
cap = cv2.VideoCapture(0)

print("✅ 实时画面已打开！关闭窗口停止程序")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 视线检测
        results = gaze_pipeline.step(frame)
        # 绘制人脸 + 视线箭头
        frame = render(frame, results)

        # 转换颜色（opencv -> matplotlib）
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 🔥 实时更新画面
        img_display.set_data(frame_rgb)
        fig.canvas.draw()
        fig.canvas.flush_events()

except:
    print("🛑 已停止")

finally:
    cap.release()
    plt.close('all')