
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from ctypes import wintypes
import math
import time
from dataclasses import dataclass
import threading
import tkinter as tk
from typing import Protocol

import cv2
import mediapipe as mp
import pyautogui


WINDOW_NAME = "HANDSWIPE Finger Mouse"
TRACKING_EDGE_MARGIN = 0.15
CLEAR_MARKUP_HOLD_SECONDS = 0.8
DRAW_PINCH_START_DISTANCE = 0.04
DRAW_PINCH_RELEASE_DISTANCE = 0.065
DRAW_PINCH_CONFIRM_SECONDS = 0.08


@dataclass
class CapturedFrame:
    frame: object
    generation: int


@dataclass
class TrackingResult:
    hand_detected: bool = False
    thumb_x: float = 0.0
    thumb_y: float = 0.0
    index_x: float = 0.0
    index_y: float = 0.0
    middle_x: float = 0.0
    middle_y: float = 0.0
    ring_x: float = 0.0
    ring_y: float = 0.0
    pinky_x: float = 0.0
    pinky_y: float = 0.0
    palm_center_x: float = 0.0
    palm_center_y: float = 0.0
    
    palm_closed: bool = False
    palm_y: float = 0.0


class LatestFrameState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._captured: CapturedFrame | None = None
        self.error: str | None = None

    def publish(self, frame: object, generation: int) -> None:
        with self._lock:
            self._captured = CapturedFrame(frame, generation)

    def get(self) -> CapturedFrame | None:
        with self._lock:
            return self._captured

    def peek(self) -> CapturedFrame | None:
        with self._lock:
            return self._captured

    def set_error(self, message: str) -> None:
        with self._lock:
            self.error = message


class LatestTrackingState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._result = TrackingResult()

    def publish(self, result: TrackingResult) -> None:
        with self._lock:
            self._result = result

    def get(self) -> TrackingResult:
        with self._lock:
            return self._result


@dataclass
class GestureState:
    left_pinched: bool = False
    left_mouse_down: bool = False
    preview_window_dragging: bool = False
    preview_drag_offset_x: int = 0
    preview_drag_offset_y: int = 0
    right_pinched: bool = False
    palm_closed: bool = False
    markup_mode: bool = False
    markup_toggle_pinched: bool = False
    size_adjust_baseline_y: float | None = None
    drawing_pinch_since: float | None = None
    clear_markup_since: float | None = None
    clear_markup_fired: bool = False
    drawing_mode: bool = False
    drawing_cursor_offset_x: float = 0.0
    drawing_cursor_offset_y: float = 0.0
    scroll_baseline_y: float | None = None
    scroll_remainder: float = 0.0
    last_click_time: float = 0.0


class CameraPreviewWindow:
    def __init__(self) -> None:
        self._user32 = None
        self._hwnd = 0
        if hasattr(ctypes, "windll"):
            self._user32 = ctypes.windll.user32
            self._user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
            self._user32.FindWindowW.restype = wintypes.HWND
            self._user32.GetWindowRect.argtypes = [
                wintypes.HWND,
                ctypes.POINTER(wintypes.RECT),
            ]
            self._user32.GetWindowRect.restype = wintypes.BOOL
            self._user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            self._user32.SetWindowPos.restype = wintypes.BOOL

    def _get_hwnd(self) -> int:
        if self._user32 is not None and not self._hwnd:
            self._hwnd = int(self._user32.FindWindowW(None, WINDOW_NAME) or 0)
        return self._hwnd

    def _get_bounds(self) -> tuple[int, int, int, int] | None:
        if self._user32 is not None:
            hwnd = self._get_hwnd()
            rect = wintypes.RECT()
            if hwnd and self._user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return rect.left, rect.top, rect.right, rect.bottom
            return None

        x, y, width, height = cv2.getWindowImageRect(WINDOW_NAME)
        return x, y, x + width, y + height

    def drag_offset(self, x: int, y: int) -> tuple[int, int] | None:
        bounds = self._get_bounds()
        if bounds is None:
            return None

        left, top, right, bottom = bounds
        if left <= x < right and top <= y < bottom:
            return x - left, y - top
        return None

    def move_to(self, x: int, y: int) -> None:
        if self._user32 is not None:
            hwnd = self._get_hwnd()
            if not hwnd or not self._user32.SetWindowPos(
                hwnd,
                0,
                x,
                y,
                0,
                0,
                0x0001 | 0x0004 | 0x0010,
            ):
                raise RuntimeError("Unable to move the camera preview window.")
            return

        cv2.moveWindow(WINDOW_NAME, x, y)


def update_thumb_index_pinch(
    pinch_distance: float,
    state: GestureState,
    markup_mode: bool,
    now: float,
) -> bool:
    if not markup_mode:
        state.drawing_pinch_since = None
        return pinch_distance < 0.06

    if state.drawing_mode:
        state.drawing_pinch_since = None
        return pinch_distance < DRAW_PINCH_RELEASE_DISTANCE

    if pinch_distance >= DRAW_PINCH_START_DISTANCE:
        state.drawing_pinch_since = None
        return False

    if state.drawing_pinch_since is None:
        state.drawing_pinch_since = now
    return now - state.drawing_pinch_since >= DRAW_PINCH_CONFIRM_SECONDS


class MarkupOverlay:
    background_color = "#010203"
    pen_color = "#ff2f92"
    pen_width = 4
    minimum_pen_width = 2
    maximum_pen_width = 32
    eraser_radius = 14
    minimum_eraser_radius = 6
    maximum_eraser_radius = 60
    drawing_response = 0.8

    def __init__(self) -> None:
        if not hasattr(ctypes, "windll"):
            raise RuntimeError("Markup mode currently requires Windows.")

        self._user32 = ctypes.windll.user32
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self._user32.GetWindowRect.restype = wintypes.BOOL
        self._user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self._user32.GetAncestor.restype = wintypes.HWND
        self._user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        self._user32.GetWindowLongW.restype = ctypes.c_long
        self._user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        self._user32.SetWindowLongW.restype = ctypes.c_long
        self._user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        self._user32.FindWindowW.restype = wintypes.HWND
        self._user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self._user32.IsWindowVisible.restype = wintypes.BOOL
        self._user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self._user32.GetWindowTextLengthW.restype = ctypes.c_int
        self._enum_windows_proc = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HWND,
            wintypes.LPARAM,
        )
        self._user32.EnumWindows.argtypes = [self._enum_windows_proc, wintypes.LPARAM]
        self._user32.EnumWindows.restype = wintypes.BOOL
        self._user32.SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        self._user32.SetWindowPos.restype = wintypes.BOOL
        self._initial_target_hwnd = int(self._user32.GetForegroundWindow() or 0)
        self._window = tk.Tk()
        self._window.withdraw()
        self._window.overrideredirect(True)
        self._window.attributes("-topmost", True)
        try:
            self._window.wm_attributes("-transparentcolor", self.background_color)
        except tk.TclError as error:
            self._window.destroy()
            raise RuntimeError("Unable to create the transparent markup overlay.") from error
        self._window.configure(bg=self.background_color)
        self._canvas = tk.Canvas(
            self._window,
            bg=self.background_color,
            highlightthickness=0,
            borderwidth=0,
        )
        self._canvas.pack(fill="both", expand=True)
        self._window.update_idletasks()

        self._overlay_hwnd = self._user32.GetAncestor(self._window.winfo_id(), 2)
        if not self._overlay_hwnd:
            self._overlay_hwnd = self._window.winfo_id()
        style = self._user32.GetWindowLongW(self._overlay_hwnd, -20)
        self._user32.SetWindowLongW(
            self._overlay_hwnd,
            -20,
            style | 0x00080000 | 0x00000020 | 0x00000080 | 0x08000000,
        )
        self._user32.SetWindowPos(
            self._overlay_hwnd,
            -1,
            0,
            0,
            0,
            0,
            0x0002 | 0x0001 | 0x0010 | 0x0020,
        )
        self._window.deiconify()
        self._window.update_idletasks()
        self._target_hwnd: int | None = None
        self._bounds: tuple[int, int, int, int] | None = None
        self._items_by_window: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
        self._previous_point: tuple[float, float] | None = None
        self.pen_width = type(self).pen_width
        self.eraser_radius = type(self).eraser_radius

    def update_target(self) -> None:
        target_hwnd = self._get_target_window()
        rect = wintypes.RECT()
        if (
            not target_hwnd
            or not self._user32.GetWindowRect(target_hwnd, ctypes.byref(rect))
        ):
            return

        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width <= 0 or height <= 0:
            return

        if target_hwnd != self._target_hwnd:
            self._canvas.itemconfigure("all", state="hidden")
            self._canvas.itemconfigure(self._window_tag(target_hwnd), state="normal")
            self._target_hwnd = target_hwnd

        bounds = (rect.left, rect.top, rect.right, rect.bottom)
        if self._bounds is not None and bounds != self._bounds:
            self._previous_point = None
        self._bounds = bounds
        self._window.geometry(f"{width}x{height}+{rect.left}+{rect.top}")
        self._canvas.configure(width=width, height=height)
        self._user32.SetWindowPos(
            self._overlay_hwnd,
            -1,
            0,
            0,
            0,
            0,
            0x0001 | 0x0002 | 0x0010,
        )
        self._window.update_idletasks()

    def _get_target_window(self) -> int:
        foreground_hwnd = int(self._user32.GetForegroundWindow() or 0)
        camera_hwnd = int(self._user32.FindWindowW(None, WINDOW_NAME) or 0)
        if (
            foreground_hwnd not in (camera_hwnd, self._overlay_hwnd)
            and not self._is_tool_window(foreground_hwnd)
        ):
            return foreground_hwnd

        previous_target = self._target_hwnd or self._initial_target_hwnd
        if (
            previous_target not in (0, camera_hwnd, self._overlay_hwnd)
            and not self._is_tool_window(previous_target)
        ):
            return previous_target

        windows_behind_camera: list[int] = []

        def find_visible_window(hwnd: int, _parameter: int) -> bool:
            candidate = int(hwnd or 0)
            if (
                candidate in (camera_hwnd, self._overlay_hwnd)
                or not self._user32.IsWindowVisible(candidate)
                or self._user32.GetWindowTextLengthW(candidate) == 0
                or self._is_tool_window(candidate)
            ):
                return True

            rect = wintypes.RECT()
            if not self._user32.GetWindowRect(candidate, ctypes.byref(rect)):
                return True
            if rect.right <= rect.left or rect.bottom <= rect.top:
                return True

            windows_behind_camera.append(candidate)
            return False

        callback = self._enum_windows_proc(find_visible_window)
        self._user32.EnumWindows(callback, 0)
        if windows_behind_camera:
            return windows_behind_camera[0]
        return self._initial_target_hwnd

    def _is_tool_window(self, hwnd: int) -> bool:
        return bool(self._user32.GetWindowLongW(hwnd, -20) & 0x00000080)

    def draw(self, screen_x: int, screen_y: int, pen_down: bool) -> None:
        if not pen_down or self._target_hwnd is None or self._bounds is None:
            self._previous_point = None
            return

        left, top, right, bottom = self._bounds
        point = (screen_x - left, screen_y - top)
        if not (0 <= point[0] < right - left and 0 <= point[1] < bottom - top):
            self._previous_point = None
            return

        if self._previous_point is not None:
            response = self.drawing_response
            point = (
                self._previous_point[0] * (1.0 - response) + point[0] * response,
                self._previous_point[1] * (1.0 - response) + point[1] * response,
            )

        tag = self._window_tag(self._target_hwnd)
        if self._previous_point is None:
            radius = self.pen_width / 2
            item_id = self._canvas.create_oval(
                point[0] - radius,
                point[1] - radius,
                point[0] + radius,
                point[1] + radius,
                fill=self.pen_color,
                outline=self.pen_color,
                tags=(tag,),
            )
            coords = (point[0], point[1], point[0], point[1])
        else:
            item_id = self._canvas.create_line(
                *self._previous_point,
                *point,
                fill=self.pen_color,
                width=self.pen_width,
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
                smooth=True,
                tags=(tag,),
            )
            coords = (*self._previous_point, *point)
        self._items_by_window.setdefault(self._target_hwnd, []).append((item_id, coords))
        self._previous_point = point
        self._window.update_idletasks()

    def adjust_tool_size(self, steps: int, eraser: bool) -> int:
        if eraser:
            self.eraser_radius = int(
                clamp(
                    self.eraser_radius + steps * 2,
                    self.minimum_eraser_radius,
                    self.maximum_eraser_radius,
                )
            )
            return self.eraser_radius

        self.pen_width = int(
            clamp(
                self.pen_width + steps,
                self.minimum_pen_width,
                self.maximum_pen_width,
            )
        )
        return self.pen_width

    def erase_at(self, screen_x: int, screen_y: int) -> None:
        if self._target_hwnd is None or self._bounds is None:
            return

        left, top, _, _ = self._bounds
        point = (screen_x - left, screen_y - top)
        remaining_items = []
        for item_id, segment in self._items_by_window.get(self._target_hwnd, []):
            if self._distance_to_segment(point, segment) <= self.eraser_radius:
                self._canvas.delete(item_id)
            else:
                remaining_items.append((item_id, segment))
        self._items_by_window[self._target_hwnd] = remaining_items
        self._previous_point = None
        self._window.update_idletasks()

    def finish_stroke(self) -> None:
        self._previous_point = None

    def clear_all(self) -> None:
        self._canvas.delete("all")
        self._items_by_window.clear()
        self._previous_point = None
        self._window.update_idletasks()

    def close(self) -> None:
        self._window.destroy()

    @staticmethod
    def _window_tag(hwnd: int) -> str:
        return f"window:{hwnd}"

    @staticmethod
    def _distance_to_segment(
        point: tuple[float, float],
        segment: tuple[float, float, float, float],
    ) -> float:
        x, y = point
        x1, y1, x2, y2 = segment
        dx = x2 - x1
        dy = y2 - y1
        length_squared = dx * dx + dy * dy
        if length_squared == 0:
            return math.hypot(x - x1, y - y1)
        projection = clamp(((x - x1) * dx + (y - y1) * dy) / length_squared, 0.0, 1.0)
        nearest_x = x1 + projection * dx
        nearest_y = y1 + projection * dy
        return math.hypot(x - nearest_x, y - nearest_y)


def adjust_tool_size_from_pinch(
    pinch_y: float,
    state: GestureState,
    overlay: MarkupOverlay,
    eraser: bool,
) -> int:
    step_distance = 0.025
    if state.size_adjust_baseline_y is None:
        state.size_adjust_baseline_y = pinch_y
        return overlay.adjust_tool_size(0, eraser)

    movement = state.size_adjust_baseline_y - pinch_y
    if movement:
        steps = int(movement / step_distance + math.copysign(1e-9, movement))
    else:
        steps = 0
    if steps:
        state.size_adjust_baseline_y -= steps * step_distance
    return overlay.adjust_tool_size(steps, eraser)


class LandmarkPoint(Protocol):
    x: float
    y: float


@dataclass
class CursorSmoother:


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
        fine_control: bool = False,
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
        if fine_control:
            if cursor_movement < 0.8:
                return int(self.cursor_x), int(self.cursor_y)
            minimum_response = clamp(self.smoothing * 0.55, 0.25, 0.45)
            maximum_response = clamp(self.smoothing + 0.2, 0.5, 0.75)
            speed_ratio = clamp(target_speed / 900.0, 0.0, 1.0)
            response = minimum_response + speed_ratio * (
                maximum_response - minimum_response
            )
        else:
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

    normalized = clamp((value - edge_margin) / (1.0 - 2.0 * edge_margin), 0.0, 1.0)
    biased_normalized = clamp(normalized * (1.0 + downward_bias), 0.0, 1.0)
    return biased_normalized * (screen_size - 1)


def draw_tracking_overlay(frame) -> None:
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
    dx = first.x - second.x
    dy = first.y - second.y
    return (dx * dx + dy * dy) ** 0.5


def is_closed_palm(landmarks: list[LandmarkPoint]) -> bool:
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


def capture_loop(
    camera: cv2.VideoCapture,
    frame_state: LatestFrameState,
    stop_event: threading.Event,
) -> None:
    generation = 0
    while not stop_event.is_set():
        success, frame = camera.read()
        if not success:
            frame_state.set_error("Unable to read a frame from the camera.")
            stop_event.set()
            return
        frame = cv2.flip(frame, 1)
        generation += 1
        frame_state.publish(frame, generation)


def tracking_loop(
    hand_mesh,
    frame_state: LatestFrameState,
    tracking_state: LatestTrackingState,
    stop_event: threading.Event,
) -> None:
    processed_generation = -1
    try:
        while not stop_event.is_set():
            captured = frame_state.get()
            if captured is None or captured.generation == processed_generation:
                stop_event.wait(0.001)
                continue

            rgb_frame = cv2.cvtColor(captured.frame, cv2.COLOR_BGR2RGB)
            results = hand_mesh.process(rgb_frame)
            processed_generation = captured.generation

            if not results.multi_hand_landmarks:
                tracking_state.publish(TrackingResult())
                continue

            landmarks = results.multi_hand_landmarks[0].landmark
            thumb = landmarks[mp.solutions.hands.HandLandmark.THUMB_TIP]
            index = landmarks[mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP]
            middle = landmarks[mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring = landmarks[mp.solutions.hands.HandLandmark.RING_FINGER_TIP]
            pinky = landmarks[mp.solutions.hands.HandLandmark.PINKY_TIP]
            wrist = landmarks[mp.solutions.hands.HandLandmark.WRIST]
            index_mcp = landmarks[mp.solutions.hands.HandLandmark.INDEX_FINGER_MCP]
            middle_mcp = landmarks[mp.solutions.hands.HandLandmark.MIDDLE_FINGER_MCP]
            ring_mcp = landmarks[mp.solutions.hands.HandLandmark.RING_FINGER_MCP]
            pinky_mcp = landmarks[mp.solutions.hands.HandLandmark.PINKY_MCP]
            palm_points = (wrist, index_mcp, middle_mcp, ring_mcp, pinky_mcp)
            tracking_state.publish(
                TrackingResult(
                    hand_detected=True,
                    thumb_x=thumb.x,
                    thumb_y=thumb.y,
                    index_x=index.x,
                    index_y=index.y,
                    middle_x=middle.x,
                    middle_y=middle.y,
                    ring_x=ring.x,
                    ring_y=ring.y,
                    pinky_x=pinky.x,
                    pinky_y=pinky.y,
                    palm_center_x=sum(point.x for point in palm_points) / len(palm_points),
                    palm_center_y=sum(point.y for point in palm_points) / len(palm_points),
                    palm_closed=is_closed_palm(landmarks),
                    palm_y=(wrist.y + middle_mcp.y) / 2,
                )
            )
    finally:
        hand_mesh.close()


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
    preview_window = CameraPreviewWindow()
    frame_state = LatestFrameState()
    tracking_state = LatestTrackingState()
    stop_event = threading.Event()
    capture_thread = threading.Thread(
        target=capture_loop,
        args=(camera, frame_state, stop_event),
        name="CameraCapture",
        daemon=True,
    )
    tracking_thread = threading.Thread(
        target=tracking_loop,
        args=(hand_mesh, frame_state, tracking_state, stop_event),
        name="MediaPipeTracking",
        daemon=True,
    )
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
    overlay: MarkupOverlay | None = None

    capture_thread.start()
    tracking_thread.start()

    try:
        while True:
            if stop_event.is_set():
                if frame_state.error:
                    raise RuntimeError(frame_state.error)
                break

            captured = frame_state.peek()
            if captured is None:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            frame = captured.frame
            result = tracking_state.get()
            gesture_text = "No hand detected"
            if overlay is not None:
                overlay.update_target()

            if result.hand_detected:
                left_pinch_distance = (
                    (result.thumb_x - result.index_x) ** 2
                    + (result.thumb_y - result.index_y) ** 2
                ) ** 0.5
                right_pinched = (
                    (result.thumb_x - result.middle_x) ** 2
                    + (result.thumb_y - result.middle_y) ** 2
                ) ** 0.5 < 0.06
                ring_pinched = (
                    (result.thumb_x - result.ring_x) ** 2
                    + (result.thumb_y - result.ring_y) ** 2
                ) ** 0.5 < 0.06
                markup_toggle_pinched = (
                    (result.thumb_x - result.pinky_x) ** 2
                    + (result.thumb_y - result.pinky_y) ** 2
                ) ** 0.5 < 0.06

                now = time.monotonic()
                if markup_toggle_pinched and not state.markup_toggle_pinched:
                    state.markup_mode = not state.markup_mode
                    if state.markup_mode and overlay is None:
                        overlay = MarkupOverlay()
                    if overlay is not None:
                        overlay.update_target()
                        if not state.markup_mode:
                            overlay.finish_stroke()
                state.markup_toggle_pinched = markup_toggle_pinched

                left_pinched = update_thumb_index_pinch(
                    left_pinch_distance,
                    state,
                    state.markup_mode,
                    now,
                )
                left_mouse_grab = (
                    left_pinched
                    and not state.markup_mode
                    and not result.palm_closed
                    and not markup_toggle_pinched
                )
                if (
                    state.left_mouse_down
                    and not left_mouse_grab
                    and not args.no_mouse
                ):
                    pyautogui.mouseUp(button="left")
                    state.left_mouse_down = False
                if not left_mouse_grab:
                    state.preview_window_dragging = False

                drawing_mode = state.markup_mode and left_pinched
                if drawing_mode and not state.drawing_mode:
                    index_target_x = map_landmark_to_screen(result.index_x, screen_width)
                    index_target_y = map_landmark_to_screen(
                        result.index_y,
                        screen_height,
                        downward_bias=args.vertical_bias,
                    )
                    state.drawing_cursor_offset_x = cursor_smoother.cursor_x - index_target_x
                    state.drawing_cursor_offset_y = cursor_smoother.cursor_y - index_target_y
                elif not drawing_mode:
                    state.drawing_cursor_offset_x = 0.0
                    state.drawing_cursor_offset_y = 0.0
                state.drawing_mode = drawing_mode

                if drawing_mode:
                    target_x = map_landmark_to_screen(result.index_x, screen_width)
                    target_y = map_landmark_to_screen(
                        result.index_y,
                        screen_height,
                        downward_bias=args.vertical_bias,
                    )
                    target_x = clamp(
                        target_x + state.drawing_cursor_offset_x,
                        0,
                        screen_width - 1,
                    )
                    target_y = clamp(
                        target_y + state.drawing_cursor_offset_y,
                        0,
                        screen_height - 1,
                    )
                else:
                    target_x = map_landmark_to_screen(result.palm_center_x, screen_width)
                    target_y = map_landmark_to_screen(
                        result.palm_center_y,
                        screen_height,
                        downward_bias=args.vertical_bias,
                    )

                clear_markup_gesture = (
                    state.markup_mode
                    and ring_pinched
                    and not markup_toggle_pinched
                    and not result.palm_closed
                )
                if clear_markup_gesture:
                    if state.clear_markup_since is None:
                        state.clear_markup_since = now
                    if (
                        not state.clear_markup_fired
                        and now - state.clear_markup_since >= CLEAR_MARKUP_HOLD_SECONDS
                    ):
                        if overlay is not None:
                            overlay.clear_all()
                        state.clear_markup_fired = True
                    state.size_adjust_baseline_y = None
                else:
                    state.clear_markup_since = None
                    state.clear_markup_fired = False

                if result.palm_closed:
                    if state.markup_mode:
                        if right_pinched and overlay is not None:
                            pinch_y = (result.thumb_y + result.middle_y) / 2
                            size = adjust_tool_size_from_pinch(
                                pinch_y,
                                state,
                                overlay,
                                eraser=True,
                            )
                            overlay.finish_stroke()
                            gesture_text = f"Markup: Eraser size {size}"
                        else:
                            cursor_x, cursor_y = cursor_smoother.update(
                                target_x,
                                target_y,
                                fine_control=drawing_mode,
                            )
                            if not args.no_mouse:
                                cursor_position = (int(cursor_x), int(cursor_y))
                                if cursor_position != last_cursor_position:
                                    pyautogui.moveTo(cursor_position[0], cursor_position[1], duration=0)
                                    last_cursor_position = cursor_position
                            if overlay is not None:
                                overlay.erase_at(cursor_x, cursor_y)
                            gesture_text = "Markup: Erasing"
                        state.scroll_baseline_y = result.palm_y
                        state.scroll_remainder = 0.0
                    else:
                        if not state.palm_closed:
                            state.scroll_baseline_y = result.palm_y
                            state.scroll_remainder = 0.0

                        vertical_movement = (state.scroll_baseline_y - result.palm_y) * screen_height
                        scroll_remainder = state.scroll_remainder + vertical_movement * args.scroll_sensitivity
                        scroll_amount = int(scroll_remainder)
                        state.scroll_remainder = scroll_remainder - scroll_amount
                        state.scroll_baseline_y = result.palm_y
                        if not args.no_mouse and scroll_amount:
                            pyautogui.scroll(scroll_amount)
                        gesture_text = "Scrolling"
                else:
                    state.scroll_baseline_y = None
                    state.scroll_remainder = 0.0

                    cursor_x, cursor_y = cursor_smoother.update(
                        target_x,
                        target_y,
                        hold=right_pinched and not left_mouse_grab,
                        fine_control=drawing_mode,
                    )
                    if not args.no_mouse:
                        cursor_position = (int(cursor_x), int(cursor_y))
                        if cursor_position != last_cursor_position:
                            pyautogui.moveTo(cursor_position[0], cursor_position[1], duration=0)
                            last_cursor_position = cursor_position
                    if state.markup_mode:
                        if clear_markup_gesture:
                            if overlay is not None:
                                overlay.finish_stroke()
                            gesture_text = (
                                "Markup: Cleared"
                                if state.clear_markup_fired
                                else "Markup: Hold to clear"
                            )
                        elif right_pinched and overlay is not None:
                            pinch_y = (result.thumb_y + result.middle_y) / 2
                            size = adjust_tool_size_from_pinch(
                                pinch_y,
                                state,
                                overlay,
                                eraser=False,
                            )
                            overlay.finish_stroke()
                            gesture_text = f"Markup: Brush size {size}"
                        else:
                            if overlay is not None:
                                overlay.draw(cursor_x, cursor_y, left_pinched)
                            gesture_text = "Markup: Pen" if left_pinched else "Markup"
                    else:
                        if left_mouse_grab and not state.left_pinched:
                            if not args.no_mouse:
                                drag_offset = preview_window.drag_offset(
                                    int(cursor_x),
                                    int(cursor_y),
                                )
                                if drag_offset is not None:
                                    state.preview_window_dragging = True
                                    (
                                        state.preview_drag_offset_x,
                                        state.preview_drag_offset_y,
                                    ) = drag_offset
                                elif now - state.last_click_time >= click_cooldown:
                                    pyautogui.mouseDown(button="left")
                                    state.left_mouse_down = True
                                    state.last_click_time = now
                        elif (
                            right_pinched
                            and not state.right_pinched
                            and not left_mouse_grab
                            and not state.left_mouse_down
                            and now - state.last_click_time >= click_cooldown
                        ):
                            if not args.no_mouse:
                                pyautogui.click(button="right")
                            state.last_click_time = now

                    if state.preview_window_dragging:
                        preview_window.move_to(
                            int(cursor_x) - state.preview_drag_offset_x,
                            int(cursor_y) - state.preview_drag_offset_y,
                        )

                if not right_pinched or not state.markup_mode:
                    state.size_adjust_baseline_y = None
                state.left_pinched = left_pinched
                state.right_pinched = right_pinched
                state.palm_closed = result.palm_closed
                if not result.palm_closed and not state.markup_mode:
                    gesture_text = (
                        "Dragging" if left_mouse_grab else "Right click" if right_pinched else "Moving"
                    )
            else:
                if state.left_mouse_down and not args.no_mouse:
                    pyautogui.mouseUp(button="left")
                    state.left_mouse_down = False
                state.preview_window_dragging = False
                state.left_pinched = False
                state.right_pinched = False
                state.markup_toggle_pinched = False
                state.size_adjust_baseline_y = None
                state.drawing_pinch_since = None
                state.clear_markup_since = None
                state.clear_markup_fired = False
                state.drawing_mode = False
                state.drawing_cursor_offset_x = 0.0
                state.drawing_cursor_offset_y = 0.0
                state.palm_closed = False
                state.scroll_baseline_y = None
                state.scroll_remainder = 0.0
                if overlay is not None:
                    overlay.finish_stroke()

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
                (
                    "Markup: palm move | index pinch draw | middle size | fist erase | ring hold clear"
                    if state.markup_mode
                    else "Q: quit | Thumb-pinky: markup | Palm: move | Pinch: grab/drag | Fist: scroll"
                ),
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
        stop_event.set()
        capture_thread.join(timeout=1.0)
        tracking_thread.join(timeout=1.0)
        if state.left_mouse_down and not args.no_mouse:
            pyautogui.mouseUp(button="left")
        if overlay is not None:
            overlay.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
