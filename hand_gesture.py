# -*- coding: utf-8 -*-
"""
手势识别控制台 v3 —— Python 课程演示项目
==========================================
用摄像头识别手势，控制电脑：截图、翻页、隔空鼠标、音量。

技术栈：
    OpenCV              读取摄像头画面
    MediaPipe Tasks     官方预训练手势识别模型（深度学习，正手反手都准）
    PyAutoGUI           模拟鼠标键盘操作
    pycaw               控制 Windows 系统音量

手势与模式（✊ 握拳退出任何模式）：
    ✌️  Victory      -> 截图（保存到桌面，带时间戳）
    🤟  ILoveYou     -> PPT 下一页（右方向键）
    ☝️  Pointing_Up  -> 鼠标模式：食指指尖控制光标，拇指+食指捏合 = 单击
    🖐️  Open_Palm    -> 音量模式：手掌上下移动调节系统音量
    ✊  Closed_Fist   -> 退出当前模式

运行：
    python hand_gesture.py
按 x 退出当前模式，按 q 退出程序。
"""

import os
import time
from datetime import datetime

import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# ======================== 配置区 ========================
CAMERA_INDEX = 0          # 摄像头编号，一般 0 就是笔记本自带摄像头
STABLE_FRAMES = 5         # 手势连续稳定多少帧才确认（防误触）
COOLDOWN = 1.5            # 两次动作触发的冷却秒数（防止一直触发）
SAVE_DIR = os.path.join(os.path.expanduser("~"), "Desktop")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gesture_recognizer.task")

# 鼠标模式参数
MOUSE_SMOOTH = 0.55       # 静止时的平滑系数（滤抖）；移动快时会自动提高，见 handle_mouse_mode
FAST_FOLLOW = 0.9         # 手移动快时的平滑系数（接近1=直接跟随，消除滞后感）
SPEED_GAIN = 12           # 速度->平滑系数的放大倍数，越大越早进入"直接跟随"
PINCH_RATIO = 0.40        # 捏合判定：拇指食指距离 < 手掌长度 × 该比例
MOUSE_EXIT_FRAMES = 3     # 鼠标模式下握拳退出所需帧数（比默认少，退出更跟手）
CLICK_EXIT_GUARD = 0.5    # 捏合点击后多少秒内屏蔽退出，防止点击瞬间手势抖动误退出

# 音量模式参数
VOLUME_TOP = 0.25         # 手掌举到画面 y < 该值 -> 音量 100%
VOLUME_BOTTOM = 0.85      # 手掌压到画面 y > 该值 -> 音量 0%

pyautogui.FAILSAFE = False  # 手势会让鼠标满屏跑，关闭"移到左上角急停"
# 关键：PAUSE 会在每次 moveTo 后强制 sleep，实测 0.02 时每次 20ms，光标一顿一顿；
# 设 0 后每次仅 0.15ms。手势控制必须设 0，否则光标卡顿。
pyautogui.PAUSE = 0

# ======================== 官方手势识别模型 ========================
recognizer_options = vision.GestureRecognizerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,   # 逐帧识别模式
    num_hands=1,                              # 只识别一只手
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.5,
)
recognizer = vision.GestureRecognizer.create_from_options(recognizer_options)


# ======================== 音量控制（pycaw）========================
class VolumeController:
    """Windows 系统主音量控制器，进入音量模式时才惰性创建"""

    def __init__(self):
        from pycaw.pycaw import AudioUtilities
        self._device = AudioUtilities.GetSpeakers()

    def get(self):
        return int(round(self._device.volume_percent))

    def set(self, percent):
        self._device.volume_percent = int(np.clip(percent, 0, 100))


# ======================== 工具函数 ========================
def point_distance(p1, p2):
    """计算两个关键点之间的欧氏距离（归一化坐标）"""
    return np.hypot(p1.x - p2.x, p1.y - p2.y)


def point_distance_raw(x1, y1, x2, y2):
    """计算两组坐标之间的欧氏距离（归一化坐标，传数值而非关键点对象）"""
    return np.hypot(x1 - x2, y1 - y2)


def do_screenshot():
    """截屏并保存到桌面，返回提示文字"""
    filename = f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
    path = os.path.join(SAVE_DIR, filename)
    pyautogui.screenshot().save(path)
    return f"Screenshot saved: {filename}"


# ======================== 模式处理 ========================
def handle_mouse_mode(lm, state, gesture):
    """
    鼠标模式：食指指尖位置 -> 光标位置（EMA 平滑防抖）
    拇指+食指捏合 -> 单击（状态沿检测：从张开到捏合的瞬间触发）

    关键：握拳(Closed_Fist)时拇指食指也会靠得很近，几何上和捏合几乎一样。
    所以只要是握拳，就强制不视为捏合 —— 否则握拳会误点击，还会卡住退出判定。
    """
    # 速度自适应平滑：手动得快时系数接近1（几乎直接跟随，不拖影），
    # 手静止/微抖时用较小系数滤抖。解决"固定系数要么滞后要么抖"的两难。
    raw_x, raw_y = lm[8].x, lm[8].y
    last_x = state["last_raw_x"] if state["last_raw_x"] is not None else raw_x
    last_y = state["last_raw_y"] if state["last_raw_y"] is not None else raw_y
    speed = point_distance_raw(last_x, last_y, raw_x, raw_y)
    alpha = min(MOUSE_SMOOTH + speed * SPEED_GAIN, FAST_FOLLOW)
    state["sx"] = state["sx"] * (1 - alpha) + raw_x * alpha
    state["sy"] = state["sy"] * (1 - alpha) + raw_y * alpha
    state["last_raw_x"], state["last_raw_y"] = raw_x, raw_y

    # 画面坐标（留 10% 边距）映射到屏幕分辨率
    w, h = pyautogui.size()
    px = int(np.clip((state["sx"] - 0.1) / 0.8, 0, 1) * w)
    py = int(np.clip((state["sy"] - 0.1) / 0.8, 0, 1) * h)
    pyautogui.moveTo(px, py)

    # 捏合检测：距离按手掌大小归一化，手离摄像头远近都能用
    hand_size = point_distance(lm[0], lm[9])          # 手腕 -> 中指根
    geometric_pinch = point_distance(lm[4], lm[8]) < hand_size * PINCH_RATIO
    pinching = geometric_pinch and gesture != "Closed_Fist"

    if pinching and not state["pinching"]:            # 张开 -> 捏合的瞬间 = 单击
        pyautogui.click()
    if pinching:
        state["last_pinch_time"] = time.time()        # 捏合期间持续刷新，防误退出
    state["pinching"] = pinching
    state["pinch_ui"] = pinching


def handle_volume_mode(lm, state, ctrl):
    """音量模式：手掌中心高度 -> 系统音量 0~100%，带平滑和 2% 死区"""
    y = lm[9].y                                       # 中指根 ≈ 手掌中心
    if state["last_y"] is None:
        state["last_y"] = y
        state["volume"] = ctrl.get()
        return
    state["last_y"] = state["last_y"] * 0.5 + y * 0.5

    v = int(np.clip((VOLUME_BOTTOM - state["last_y"]) / (VOLUME_BOTTOM - VOLUME_TOP) * 100, 0, 100))
    if abs(v - state["volume"]) >= 2:
        ctrl.set(v)
        state["volume"] = v


# ======================== 画面绘制 ========================
# 官方模型输出的手势名 -> 我们的动作说明
GESTURE_NAMES = {
    "Victory": "Victory = Screenshot",
    "ILoveYou": "ILoveYou = Next Page",
    "Pointing_Up": "Pointing = Mouse Mode",
    "Open_Palm": "Open Palm = Volume Mode",
    "Closed_Fist": "Fist = Exit Mode",
    "Thumb_Up": "Thumb Up = (idle)",
    "None": "Detecting...",
}

MODE_NAMES = {
    "DEFAULT": "READY",
    "MOUSE": "MOUSE MODE  (pinch = click)",
    "VOLUME": "VOLUME MODE  (palm up/down)",
}


def draw_overlay(frame, mode, gesture, score, action_text, action_time,
                 mouse_state, volume_state, fps=0.0):
    """在画面上叠加模式状态、手势名、置信度、音量条、光标圈等 UI"""
    h, w = frame.shape[:2]
    now = time.time()

    # ---- 顶部状态栏 ----
    cv2.rectangle(frame, (0, 0), (w, 58), (30, 30, 30), -1)
    cv2.putText(frame, f"[{MODE_NAMES[mode]}]   X=exit mode   Q=quit",
                (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Gesture: {GESTURE_NAMES.get(gesture, gesture)}  ({score:.0%})",
                (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 118), 2, cv2.LINE_AA)
    # 右上角显示帧率：低于 15 说明卡顿，正常应在 20 以上
    fps_color = (0, 0, 255) if fps < 15 else ((0, 200, 255) if fps < 25 else (0, 230, 118))
    cv2.putText(frame, f"FPS {fps:.0f}", (w - 110, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2, cv2.LINE_AA)

    # ---- 音量模式的音量条 ----
    if mode == "VOLUME" and volume_state.get("volume") is not None:
        bar_x, bar_y, bar_w, bar_h = 40, 120, 30, 220
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        fill = int(bar_h * volume_state["volume"] / 100)
        cv2.rectangle(frame, (bar_x, bar_y + bar_h - fill), (bar_x + bar_w, bar_y + bar_h), (0, 230, 118), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 1)
        cv2.putText(frame, f"{volume_state['volume']}%", (bar_x - 5, bar_y + bar_h + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 118), 2, cv2.LINE_AA)

    # ---- 鼠标模式的食指光标圈 ----
    if mode == "MOUSE" and mouse_state.get("tip_px") is not None:
        fx = int(np.clip((mouse_state["sx"] - 0.1) / 0.8, 0, 1) * w)
        fy = int(np.clip((mouse_state["sy"] - 0.1) / 0.8, 0, 1) * h)
        color = (0, 100, 255) if mouse_state.get("pinch_ui") else (0, 230, 118)
        cv2.circle(frame, (fx, fy), 14, color, 3)
        if mouse_state.get("pinch_ui"):
            cv2.putText(frame, "CLICK!", (fx + 20, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)

    # ---- 底部手势说明 ----
    if mode == "DEFAULT":
        cv2.putText(frame, "Victory=Shot  ILoveYou=Next  Point=Mouse  Palm=Volume  Fist=Exit",
                    (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # ---- 动作触发提示 ----
    if action_text and now - action_time < 1.5:
        cv2.rectangle(frame, (w // 2 - 220, h // 2 - 32), (w // 2 + 220, h // 2 + 18), (0, 0, 0), -1)
        cv2.putText(frame, action_text, (w // 2 - 210, h // 2 + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 118), 2, cv2.LINE_AA)


# ======================== 主程序 ========================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("错误：摄像头打不开，请检查是否被其他程序占用，或修改 CAMERA_INDEX。")
        return

    print("=" * 62)
    print("  手势识别控制台 v3（官方模型版）已启动")
    print("  ✌️ Victory 截图   🤟 ILoveYou 下一页   ☝️ Pointing 鼠标模式")
    print("  🖐️ Open Palm 音量模式   ✊ Fist 退出模式")
    print("  手势需稳定约 0.2 秒触发")
    print("  按 x 退出当前模式，按 q 退出程序")
    print("=" * 62)

    mode = "DEFAULT"
    last_gesture = "None"
    stable_count = 0
    exit_count = 0
    last_trigger_time = 0
    action_text = ""
    action_time = 0

    mouse_state = {"sx": 0.5, "sy": 0.5, "pinching": False, "pinch_ui": False,
                   "tip_px": None, "last_pinch_time": 0,
                   "last_raw_x": None, "last_raw_y": None}
    volume_state = {"last_y": None, "volume": None}
    volume_ctrl = None

    # FPS 统计：用于诊断卡顿
    fps_t0 = time.time()
    fps_frames = 0
    fps_value = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("警告：读取摄像头画面失败")
            break

        # 镜像翻转，像照镜子一样
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ---- 用官方模型识别手势 ----
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = recognizer.recognize(mp_image)

        gesture = "None"
        score = 0.0
        lm = None
        if result.gestures and len(result.gestures) > 0:
            top = result.gestures[0][0]  # 置信度最高的手势
            gesture = top.category_name
            score = top.score

        # 取手部关键点（用于鼠标坐标和音量高度）
        # 注意：mediapipe tasks API 里属性名是 hand_landmarks，不是 landmarks
        if result.hand_landmarks and len(result.hand_landmarks) > 0:
            lm = result.hand_landmarks[0]

        now = time.time()

        # ================= 状态机 =================
        if mode == "DEFAULT":
            if gesture == last_gesture and gesture != "None":
                stable_count += 1
            else:
                last_gesture = gesture
                stable_count = 1
            exit_count = 0

            if stable_count >= STABLE_FRAMES and (now - last_trigger_time) > COOLDOWN:
                stable_count = 0
                last_trigger_time = now

                if gesture == "Victory":
                    action_text = do_screenshot()
                    print(action_text)
                    action_time = now

                elif gesture == "ILoveYou":
                    pyautogui.press("right")
                    action_text = "Next Page"
                    action_time = now

                elif gesture == "Pointing_Up" and lm is not None:
                    mode = "MOUSE"
                    mouse_state.update(sx=lm[8].x, sy=lm[8].y, pinching=False,
                                       pinch_ui=False, tip_px=None, last_pinch_time=0,
                                       last_raw_x=lm[8].x, last_raw_y=lm[8].y)
                    action_text = ">> MOUSE MODE <<"
                    action_time = now

                elif gesture == "Open_Palm":
                    try:
                        if volume_ctrl is None:
                            volume_ctrl = VolumeController()
                        volume_state.update(last_y=None, volume=volume_ctrl.get())
                        mode = "VOLUME"
                        action_text = ">> VOLUME MODE <<"
                        action_time = now
                    except Exception as e:
                        action_text = "Volume control unavailable"
                        print("音量控制初始化失败:", e)
                        action_time = now

        else:
            # ---- 模式内：连续控制 ----
            if lm is not None:
                if mode == "MOUSE":
                    mouse_state["tip_px"] = (lm[8].x, lm[8].y)
                    handle_mouse_mode(lm, mouse_state, gesture)
                elif mode == "VOLUME" and volume_ctrl is not None:
                    handle_volume_mode(lm, volume_state, volume_ctrl)

            # ---- 退出判定 ----
            # 完全信任官方模型的手势分类，不再用几何捏合状态屏蔽退出。
            # 只在"刚捏合点击后的一小段时间"屏蔽，防止点击瞬间手势抖动误退出。
            recent_pinch = (now - mouse_state.get("last_pinch_time", 0)) < CLICK_EXIT_GUARD if mode == "MOUSE" else False

            if gesture in ("Closed_Fist", "Victory") and not recent_pinch:
                exit_count += 1
                exit_need = MOUSE_EXIT_FRAMES if mode == "MOUSE" else STABLE_FRAMES
                if exit_count >= exit_need:
                    mode = "DEFAULT"
                    exit_count = 0
                    mouse_state.update(pinching=False, pinch_ui=False)
                    action_text = "-- Exit Mode --"
                    action_time = now
            else:
                exit_count = 0

        # 统计实际帧率，每 0.5 秒刷新一次
        fps_frames += 1
        if now - fps_t0 >= 0.5:
            fps_value = fps_frames / (now - fps_t0)
            fps_frames = 0
            fps_t0 = now

        draw_overlay(frame, mode, gesture, score, action_text, action_time,
                     mouse_state, volume_state, fps_value)
        cv2.imshow("Gesture Control", frame)

        # 键盘快捷键：x = 退出当前模式，q = 退出程序
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("x") and mode != "DEFAULT":
            mode = "DEFAULT"
            exit_count = 0
            action_text = "-- Exit Mode (x) --"
            action_time = now

    cap.release()
    cv2.destroyAllWindows()
    recognizer.close()
    print("程序已退出。")


if __name__ == "__main__":
    main()
