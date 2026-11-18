"""Use an index finger and pinch gestures to control the mouse."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Protocol

import cv2
import mediapipe as mp
import pyautogui


@dataclass
class GestureState:
    """Track gesture transitions so one pinch creates one click."""

    left_pinched: bool = False
    right_pinched: bool = False
    last_click_time: float = 0.0


class LandmarkPoint(Protocol):
    x: float
    y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera device index.")
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width.")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height.")
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.25,
        help="Cursor smoothing factor from 0.05 (smooth) to 1.0 (responsive).",
    )
    parser.add_argument(
        "--no-mouse",
        action="store_true",
        help="Display tracking without moving or clicking the system mouse.",
    )
    return parser.parse_args()


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def distance(first: LandmarkPoint, second: LandmarkPoint) -> float:
    """Return normalized distance between two MediaPipe landmark points."""
    dx = first.x - second.x
    dy = first.y - second.y
    return (dx * dx + dy * dy) ** 0.5


def main() -> None:
    args = parse_args()
    if not 0.05 <= args.smoothing <= 1.0:
        raise ValueError("--smoothing must be between 0.05 and 1.0.")

    camera = cv2.VideoCapture(args.camera)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not camera.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}.")

    screen_width, screen_height = pyautogui.size()
    hand_mesh = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    drawing = mp.solutions.drawing_utils
    state = GestureState()
    cursor_x = screen_width / 2
    cursor_y = screen_height / 2
    click_cooldown = 0.35

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Unable to read a frame from the camera.")

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hand_mesh.process(rgb_frame)
            gesture_text = "No hand detected"

            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0].landmark
                thumb_tip = landmarks[mp.solutions.hands.HandLandmark.THUMB_TIP]
                index_tip = landmarks[mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP]
                middle_tip = landmarks[mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP]

                target_x = clamp(index_tip.x, 0.02, 0.98) * screen_width
                target_y = clamp(index_tip.y, 0.02, 0.98) * screen_height
                cursor_x += (target_x - cursor_x) * args.smoothing
                cursor_y += (target_y - cursor_y) * args.smoothing

                left_pinched = distance(thumb_tip, index_tip) < 0.06
                right_pinched = distance(thumb_tip, middle_tip) < 0.06
                now = time.monotonic()
                if not args.no_mouse:
                    pyautogui.moveTo(int(cursor_x), int(cursor_y), duration=0)
                    if left_pinched and not state.left_pinched and now - state.last_click_time >= click_cooldown:
                        pyautogui.click(button="left")
                        state.last_click_time = now
                    elif right_pinched and not state.right_pinched and now - state.last_click_time >= click_cooldown:
                        pyautogui.click(button="right")
                        state.last_click_time = now

                state.left_pinched = left_pinched
                state.right_pinched = right_pinched
                gesture_text = (
                    "Right click" if right_pinched else "Left click" if left_pinched else "Moving"
                )
                drawing.draw_landmarks(
                    frame,
                    results.multi_hand_landmarks[0],
                    mp.solutions.hands.HAND_CONNECTIONS,
                )
            else:
                state.left_pinched = False
                state.right_pinched = False

            cv2.putText(
                frame,
                gesture_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                "Q: quit | Index: move | Thumb+index: left | Thumb+middle: right",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            cv2.imshow("I-SWIPE Finger Mouse", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        hand_mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
