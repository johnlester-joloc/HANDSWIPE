"""Use an index finger and pinch gestures to control the mouse."""

from __future__ import annotations

import argparse
from collections import deque
import time
from dataclasses import dataclass
from typing import Protocol

import cv2
import mediapipe as mp
import pyautogui


WINDOW_NAME = "I-SWIPE Finger Mouse"
TRACKING_EDGE_MARGIN = 0.02


@dataclass
class GestureState:
    """Track gesture transitions so gestures create one action per state change."""

    left_pinched: bool = False
    right_pinched: bool = False
    palm_closed: bool = False
    scroll_baseline_y: float | None = None
    scroll_remainder: float = 0.0
    last_click_time: float = 0.0


class LandmarkPoint(Protocol):
    x: float
    y: float


@dataclass
class CursorSmoother:
    """Reduce camera noise while retaining responsiveness for deliberate movement."""

    smoothing: float
    cursor_x: float
    cursor_y: float
    screen_width: float
    screen_height: float
    jitter_radius: float = 1.5
    sample_size: int = 1
    edge_snap_distance: float = 8.0
    slow_speed: float = 90.0
    fast_speed: float = 650.0
    slow_hold_radius: float = 5.0
    barely_moving_distance: float = 3.0
    barely_moving_speed: float = 180.0
    minimum_response: float = 0.05

    def __post_init__(self) -> None:
        self._x_samples: deque[float] = deque(maxlen=self.sample_size)
        self._y_samples: deque[float] = deque(maxlen=self.sample_size)
        self._previous_target_x: float | None = None
        self._previous_target_y: float | None = None
        self._previous_target_time: float | None = None

    @staticmethod
    def _median(values: deque[float]) -> float:
        ordered = sorted(values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2

    def update(
        self,
        target_x: float,
        target_y: float,
        hold: bool = False,
    ) -> tuple[int, int]:
        self._x_samples.append(target_x)
        self._y_samples.append(target_y)

        filtered_x = self._median(self._x_samples)
        filtered_y = self._median(self._y_samples)

        now = time.monotonic()
        target_speed = 0.0
        target_movement = 0.0
        if self._previous_target_x is not None and self._previous_target_y is not None:
            elapsed = max(now - (self._previous_target_time or now), 1e-3)
            delta_x = filtered_x - self._previous_target_x
            delta_y = filtered_y - self._previous_target_y
            target_movement = (delta_x * delta_x + delta_y * delta_y) ** 0.5
            target_speed = target_movement / elapsed

        self._previous_target_x = filtered_x
        self._previous_target_y = filtered_y
        self._previous_target_time = now

        if hold:
            return int(self.cursor_x), int(self.cursor_y)

        snapped_x = self._snap_to_edge(filtered_x, self.screen_width - 1, self._x_samples)
        snapped_y = self._snap_to_edge(filtered_y, self.screen_height - 1, self._y_samples)
        if snapped_x is not None:
            filtered_x = snapped_x
            self.cursor_x = snapped_x
        if snapped_y is not None:
            filtered_y = snapped_y
            self.cursor_y = snapped_y

        cursor_delta_x = filtered_x - self.cursor_x
        cursor_delta_y = filtered_y - self.cursor_y
        cursor_movement = (cursor_delta_x * cursor_delta_x + cursor_delta_y * cursor_delta_y) ** 0.5
        barely_moving = (
            target_movement < self.barely_moving_distance
            and target_speed < self.barely_moving_speed
            and cursor_movement < self.slow_hold_radius * 2.0
        )
        if (
            cursor_movement < self.jitter_radius
            or barely_moving
            or (
                cursor_movement < self.slow_hold_radius
                and target_speed < self.slow_speed
            )
        ):
            return int(self.cursor_x), int(self.cursor_y)

        speed_ratio = clamp(
            (target_speed - self.slow_speed) / (self.fast_speed - self.slow_speed),
            0.0,
            1.0,
        )
        response = (
            self.minimum_response
            + speed_ratio * (self.smoothing - self.minimum_response)
        )
        response = clamp(response, self.minimum_response, 1.0)

        self.cursor_x += cursor_delta_x * response
        self.cursor_y += cursor_delta_y * response
        return int(self.cursor_x), int(self.cursor_y)

    def _snap_to_edge(
        self,
        value: float,
        maximum: float,
        samples: deque[float],
    ) -> float | None:
        if value <= self.edge_snap_distance:
            samples.clear()
            samples.append(0.0)
            return 0.0
        if value >= maximum - self.edge_snap_distance:
            samples.clear()
            samples.append(maximum)
            return maximum
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera device index.")
    parser.add_argument("--width", type=int, default=640, help="Requested camera width.")
    parser.add_argument("--height", type=int, default=360, help="Requested camera height.")
    parser.add_argument("--fps", type=int, default=60, help="Requested camera frame rate.")
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.55,
        help="Cursor smoothing factor from 0.05 (smooth) to 1.0 (responsive).",
    )
    parser.add_argument(
        "--no-mouse",
        action="store_true",
        help="Display tracking without moving or clicking the system mouse.",
    )
    parser.add_argument(
        "--scroll-sensitivity",
        type=float,
        default=2.0,
        help="Scroll units per pixel when a closed palm is moved vertically.",
    )
    parser.add_argument(
        "--vertical-bias",
        type=float,
        default=0.10,
        help="Expand downward cursor movement to compensate for an elevated webcam.",
    )
    return parser.parse_args()


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def map_landmark_to_screen(
    value: float,
    screen_size: float,
    edge_margin: float = TRACKING_EDGE_MARGIN,
    downward_bias: float = 0.0,
) -> float:
    """Map a camera coordinate to the screen, optionally expanding its lower range."""
    normalized = clamp((value - edge_margin) / (1.0 - 2.0 * edge_margin), 0.0, 1.0)
    biased_normalized = clamp(normalized * (1.0 + downward_bias), 0.0, 1.0)
    return biased_normalized * (screen_size - 1)


def draw_tracking_overlay(frame) -> None:
    """Shade the camera deadzone and outline the active tracking area."""
    height, width = frame.shape[:2]
    margin_x = int(width * TRACKING_EDGE_MARGIN)
    margin_y = int(height * TRACKING_EDGE_MARGIN)
    right = width - margin_x - 1
    bottom = height - margin_y - 1

    overlay = frame.copy()
    deadzone_color = (40, 40, 180)
    cv2.rectangle(overlay, (0, 0), (width - 1, margin_y), deadzone_color, -1)
    cv2.rectangle(overlay, (0, bottom), (width - 1, height - 1), deadzone_color, -1)
    cv2.rectangle(overlay, (0, margin_y), (margin_x, bottom), deadzone_color, -1)
    cv2.rectangle(overlay, (right, margin_y), (width - 1, bottom), deadzone_color, -1)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    cv2.rectangle(frame, (margin_x, margin_y), (right, bottom), (0, 220, 0), 2)
    draw_overlay_label(
        frame,
        "Tracking area",
        (right - 8, margin_y + 24),
        (0, 220, 0),
    )
    draw_overlay_label(
        frame,
        "Deadzone",
        (width - 10, height - 12),
        (120, 160, 255),
    )


def draw_overlay_label(frame, text: str, anchor: tuple[int, int], color: tuple[int, int, int]) -> None:
    """Draw overlay text with a solid background for contrast."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x = anchor[0] - text_width
    y = anchor[1]
    padding = 5
    cv2.rectangle(
        frame,
        (x - padding, y - text_height - padding),
        (anchor[0] + padding, y + baseline + padding),
        (0, 0, 0),
        -1,
    )
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness)


def distance(first: LandmarkPoint, second: LandmarkPoint) -> float:
    """Return normalized distance between two MediaPipe landmark points."""
    dx = first.x - second.x
    dy = first.y - second.y
    return (dx * dx + dy * dy) ** 0.5


def is_closed_palm(landmarks: list[LandmarkPoint]) -> bool:
    """Return true when at least three fingers are curled toward the palm."""

    finger_joints = (
        (
            mp.solutions.hands.HandLandmark.INDEX_FINGER_MCP,
            mp.solutions.hands.HandLandmark.INDEX_FINGER_PIP,
            mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP,
        ),
        (
            mp.solutions.hands.HandLandmark.MIDDLE_FINGER_MCP,
            mp.solutions.hands.HandLandmark.MIDDLE_FINGER_PIP,
            mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP,
        ),
        (
            mp.solutions.hands.HandLandmark.RING_FINGER_MCP,
            mp.solutions.hands.HandLandmark.RING_FINGER_PIP,
            mp.solutions.hands.HandLandmark.RING_FINGER_TIP,
        ),
        (
            mp.solutions.hands.HandLandmark.PINKY_MCP,
            mp.solutions.hands.HandLandmark.PINKY_PIP,
            mp.solutions.hands.HandLandmark.PINKY_TIP,
        ),
    )

    curled_fingers = 0
    for mcp_index, pip_index, tip_index in finger_joints:
        mcp = landmarks[mcp_index]
        pip = landmarks[pip_index]
        tip = landmarks[tip_index]
        if distance(tip, mcp) < distance(pip, mcp) * 1.15:
            curled_fingers += 1
    return curled_fingers >= 3


def main() -> None:
    args = parse_args()
    if not 0.05 <= args.smoothing <= 1.0:
        raise ValueError("--smoothing must be between 0.05 and 1.0.")
    if args.scroll_sensitivity <= 0:
        raise ValueError("--scroll-sensitivity must be greater than 0.")
    if not 0.0 <= args.vertical_bias <= 1.0:
        raise ValueError("--vertical-bias must be between 0 and 1.")
    if args.fps <= 0:
        raise ValueError("--fps must be greater than 0.")

    camera = cv2.VideoCapture(args.camera)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}.")

    screen_width, screen_height = pyautogui.size()
    hand_mesh = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    state = GestureState()
    cursor_smoother = CursorSmoother(
        smoothing=args.smoothing,
        cursor_x=screen_width / 2,
        cursor_y=screen_height / 2,
        screen_width=screen_width,
        screen_height=screen_height,
    )
    click_cooldown = 0.35
    last_cursor_position: tuple[int, int] | None = None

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
                left_pinched = distance(thumb_tip, index_tip) < 0.06
                right_pinched = distance(thumb_tip, middle_tip) < 0.06
                palm_closed = is_closed_palm(landmarks)
                palm_y = (
                    landmarks[mp.solutions.hands.HandLandmark.WRIST].y
                    + landmarks[mp.solutions.hands.HandLandmark.MIDDLE_FINGER_MCP].y
                ) / 2

                now = time.monotonic()
                if palm_closed:
                    if not state.palm_closed:
                        state.scroll_baseline_y = palm_y
                        state.scroll_remainder = 0.0

                    vertical_movement = (state.scroll_baseline_y - palm_y) * screen_height
                    scroll_remainder = state.scroll_remainder + vertical_movement * args.scroll_sensitivity
                    scroll_amount = int(scroll_remainder)
                    state.scroll_remainder = scroll_remainder - scroll_amount
                    state.scroll_baseline_y = palm_y
                    if not args.no_mouse and scroll_amount:
                        pyautogui.scroll(scroll_amount)
                    gesture_text = "Scrolling"
                else:
                    state.scroll_baseline_y = None
                    state.scroll_remainder = 0.0

                    target_x = map_landmark_to_screen(index_tip.x, screen_width)
                    target_y = map_landmark_to_screen(
                        index_tip.y,
                        screen_height,
                        downward_bias=args.vertical_bias,
                    )
                    cursor_x, cursor_y = cursor_smoother.update(
                        target_x,
                        target_y,
                        hold=left_pinched or right_pinched,
                    )
                    if not args.no_mouse:
                        cursor_position = (int(cursor_x), int(cursor_y))
                        if cursor_position != last_cursor_position:
                            pyautogui.moveTo(cursor_position[0], cursor_position[1], duration=0)
                            last_cursor_position = cursor_position
                        if left_pinched and not state.left_pinched and now - state.last_click_time >= click_cooldown:
                            pyautogui.click(button="left")
                            state.last_click_time = now
                        elif right_pinched and not state.right_pinched and now - state.last_click_time >= click_cooldown:
                            pyautogui.click(button="right")
                            state.last_click_time = now

                state.left_pinched = left_pinched
                state.right_pinched = right_pinched
                state.palm_closed = palm_closed
                if not palm_closed:
                    gesture_text = (
                        "Right click" if right_pinched else "Left click" if left_pinched else "Moving"
                    )
            else:
                state.left_pinched = False
                state.right_pinched = False
                state.palm_closed = False
                state.scroll_baseline_y = None
                state.scroll_remainder = 0.0

            draw_tracking_overlay(frame)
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
                "Q: quit | Index: move | Pinch: click | Closed palm: scroll",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        hand_mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
