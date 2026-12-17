# -*- coding: utf-8 -*-
"""
实时识别测试工具 —— 不执行任何控制操作，只打印识别结果。
用来验证摄像头对手势的识别是否准确（正手/反手都可以试）。
运行：python test_live.py  然后对着摄像头比手势，看终端输出。按 q 退出。
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gesture_recognizer.task")

opts = vision.GestureRecognizerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.5,
)
recognizer = vision.GestureRecognizer.create_from_options(opts)

cap = cv2.VideoCapture(0)
print("=" * 55)
print("实时识别测试：对着摄像头比手势，终端会打印识别结果")
print("测试Victory(比耶)时正反手都试一下，按 q 退出")
print("=" * 55)

last_printed = None
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = recognizer.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    label = "None"
    score = 0.0
    if result.gestures and len(result.gestures) > 0:
        label = result.gestures[0][0].category_name
        score = result.gestures[0][0].score

    # 只在识别结果变化时打印，避免刷屏
    if label != last_printed:
        print(f"识别到: {label:15s} 置信度 {score:.0%}")
        last_printed = label

    cv2.putText(frame, f"{label} {score:.0%}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 118), 2)
    cv2.imshow("Live Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
recognizer.close()
