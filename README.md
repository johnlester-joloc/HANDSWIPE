# HANDSWIPE

An OpenCV and MediaPipe finger-tracking mouse controller.

## Features

- Move the system cursor with the center of the palm.
- Pinch thumb and index finger to hold the left mouse button; move to drag and
  release to click.
- Pinch thumb and middle finger for a right click.
- Close the palm and move it vertically to scroll.
- Pinch thumb and pinky to toggle markup mode; pinch thumb and index to draw in pink on the active window.
- Close the palm in markup mode to erase strokes instead of scrolling.
- In markup mode, pinch thumb and middle finger and move up/down to adjust the brush size; with a closed palm, this adjusts the eraser size.
- Hold thumb and ring fingertips together with the palm open for 0.8 seconds in markup mode to erase all strokes.
- Smooth cursor movement with jitter filtering, edge correction, and click cooldown to reduce accidental input.
- Keep an always-on-top camera preview with a highlighted tracking area and deadzone.
- Pinch and drag within the camera preview to reposition it without pausing tracking.

Markup is drawn in a transparent overlay attached to the active window, so it
does not become part of the window's underlying content. The markup overlay
currently requires Windows.

While markup mode is active, the cursor follows the palm center. Pinching thumb
and index changes the pen point to the index fingertip; its position is rebased
when the pinch starts so the cursor does not jump to the finger. Pen movement
uses speed-adaptive stabilization to reduce hand tremor during slow strokes
while keeping faster movements responsive.
The thumb-index pinch must be close briefly before drawing starts, reducing
accidental pen-downs and flicker.

## Setup

Requires Python 3.9-3.12 and a webcam. This project uses MediaPipe's legacy
`solutions` API (`mp.solutions.hands`) and therefore requires the pinned
`mediapipe==0.10.21` package listed in `requirements.txt`.

Do not run `pip install mediapipe` or upgrade MediaPipe to 1.x after setup:
the newer package does not provide the legacy `solutions` API used by this
application. Use Python 3.9-3.12 because legacy MediaPipe wheels are not
available for newer Python releases.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

Close other applications that might receive accidental mouse input, then run:

```powershell
python finger_mouse.py
```

Press `Q` while the camera window is focused to stop the program.

Useful options:

```powershell
python finger_mouse.py --camera 1 --smoothing 0.35
python finger_mouse.py --scroll-sensitivity 3.0
python finger_mouse.py --vertical-bias 0.15
python finger_mouse.py --no-mouse
```

`--no-mouse` is useful for checking camera tracking without moving or clicking the system cursor.
`--vertical-bias` expands downward cursor movement for webcams positioned above the screen.
The camera preview stays on top of other windows. Its central 70% tracking area
maps to the full screen, so the shaded outer 15% bands let you reach screen
edges without moving your hand to the camera-frame edges.

For lower latency, the default camera mode is 640x360 at up to 60 FPS, with a
single-frame cursor sample and a more responsive smoothing default (`0.55`).
Use `--width`, `--height`, and `--fps` to match a camera's supported settings.
Camera capture and MediaPipe tracking run in separate background threads,
keeping the newest frame available while a tracking result is processed.

Barely moving hand samples are held in place instead of translated into cursor
noise. Slow movement gets a low response, while fast movement scales smoothly
to the configured maximum; the left pinch holds the mouse button for dragging,
while the right pinch freezes the cursor for clicking.

## Pipeline in Detail

HANDSWIPE is a real-time perception-to-input pipeline. It continuously converts
camera pixels into MediaPipe landmarks, landmarks into gestures and targets,
and targets into mouse, scroll, preview-window, or markup actions.

```text
Webcam
  -> capture thread -> latest-frame store
                            |
                            v
                     MediaPipe tracking thread
                            |
                            v
                   latest-tracking-result store
                            |
                            v
       main thread: gesture decisions -> cursor smoothing
                                            |
                            +---------------+---------------+
                            |               |               |
                     PyAutoGUI mouse   camera preview   Windows markup
                     and scroll input  and relocation    overlay
```

The two background threads keep capture and inference from blocking the main
rendering and input loop. The stores use locks and retain only the newest
frame or result, so the program processes the latest available data instead of
building a queue of stale samples.

### 1. Camera capture

1. `cv2.VideoCapture` opens the selected camera index.
2. Width, height, FPS, and camera buffer size are requested from the capture
   device. The default is 640x360 at up to 60 FPS and a one-frame capture
   buffer.
3. The capture thread reads one frame at a time. A failed read stops the
   pipeline and surfaces an error.
4. Each frame is mirrored horizontally with `cv2.flip` so hand movement appears
   natural from the user's point of view.
5. The mirrored frame is stored with a generation number. The generation lets
   the tracking thread skip frames it has already processed.

The main thread also reads the latest frame for display. It draws status text
and tracking overlays onto this frame, but does not send the annotated frame
back into MediaPipe.

### 2. Hand detection and landmark extraction

The MediaPipe Hands model is initialized with one-hand tracking, static-image
mode disabled, model complexity zero, and confidence thresholds of `0.5` for
detection and tracking.

The tracking thread:

1. Converts the latest OpenCV BGR frame to RGB.
2. Passes the RGB frame to `hand_mesh.process`.
3. Publishes a no-hand result when no hand is detected.
4. Uses the first detected hand and extracts its thumb, index, middle, ring,
   and pinky fingertips, wrist, MCP joints, and PIP joints.
5. Calculates the palm center as the average position of the wrist and four
   finger MCP joints.
6. Measures a vertical palm reference from the wrist and middle-finger MCP.
7. Tests whether the palm is closed from the relative positions of each finger's
   MCP, PIP, and fingertip.

MediaPipe landmarks are normalized to the camera frame: `x` and `y` use values
from `0.0` to `1.0`. The pipeline never converts these positions to screen
pixels until the main loop needs a cursor or markup target.

### 3. Frame-to-screen mapping

For normal cursor movement, the palm center is mapped to the desktop. The
central 70% of the camera frame is the active tracking area: its normalized
boundaries are 15% and 85%. This remaps the active area to the full display,
while the outer 15% bands form a deadzone that makes screen edges easier to
reach.

```text
camera normalized position
  -> clamp((position - 0.15) / 0.70, 0, 1)
  -> optional downward vertical bias
  -> multiply by (screen_width_or_height - 1)
  -> desktop coordinates
```

The `--vertical-bias` option slightly expands downward vertical movement. It is
helpful for webcams mounted above the monitor. X-coordinate mapping has no
vertical bias.

In markup mode, a confirmed thumb-index pinch temporarily changes the target
from the palm center to the index fingertip. At the beginning of drawing, the
program saves the distance between the current cursor and the rebased fingertip
target. This offset prevents a cursor jump when the pinching finger becomes
the pen point.

### 4. Jitter filtering and cursor smoothing

`CursorSmoother` maintains the current desktop cursor position and optional
target samples. It:

1. Takes a median of recent target samples. The default sample count is one,
   which minimizes latency.
2. Measures target speed and distance from recent updates.
3. Holds nearly stationary samples to suppress tremor.
4. Uses a lower response for slow movement and increases response as movement
   speed increases.
5. Applies edge snapping within eight pixels of a screen boundary.
6. Uses a finer response profile during drawing to stabilize slow strokes.

The `--smoothing` option controls the normal responsive factor. Its valid range
is `0.05` to `1.0`; larger values follow changes more quickly, while smaller
values produce smoother movement. Repeated cursor positions are not sent to
PyAutoGUI.

The right-thumb-middle pinch can hold the cursor in place before a right-click
action. This freezes movement while preserving enough hand stability to issue
the click.

### 5. Gesture recognition

All fingertips are compared by normalized Euclidean distance to the thumb.
The main gesture thresholds are:

| Gesture | Detection | Program action |
|---|---|---|
| Thumb + index | Distance below `0.06` outside markup; stronger hysteresis while markup is active | Left mouse grab/drag, or drawing pin with no system mouse movement |
| Thumb + middle | Distance below `0.06` | Freeze cursor for a right click, or adjust markup brush/eraser size |
| Thumb + pinky | Distance below `0.06` and pinched edge | Toggle markup mode |
| Thumb + ring | Distance below `0.06` with an open palm | Hold for 0.8 seconds to clear markup |
| Closed palm | Three or four curled fingers | Scroll outside markup; erase or adjust eraser in markup |

Outside markup mode, thumb-index distance below `0.06` presses the left mouse
button while the palm remains open. Releasing the pinch, closing the palm,
starting another gesture, or losing the hand releases it. A 0.35-second click
cooldown suppresses repeated right clicks and left-button grabs.

A palm is considered closed when at least three of the index, middle, ring, and
pinky fingers meet the curled-finger test.

### 6. Normal-mode actions

When markup mode is off, the main loop chooses from these actions:

- **Open palm:** map and smooth the palm center, then move the system cursor.
- **Thumb-index pinch:** confirm that the preview window is not the action
  target. If the cursor is over the camera preview, the pinch moves the preview
  window; otherwise, it holds the left mouse button for dragging.
- **Thumb-middle pinch:** prevent cursor movement and issue one right click
  after the cooldown expires.
- **Closed palm:** establish a vertical baseline, then turn upward/downward
  palm movement into PyAutoGUI scroll units. Repeated fractional scroll amounts
  are retained instead of discarded.
- **No hand:** release an active left button, reset gesture state, and finish
  any active markup stroke.

`--no-mouse` disables PyAutoGUI cursor movement, mouse-button changes, clicks,
and scrolling. Tracking, smoothing, preview rendering, and markup UI remain
available for inspection.

### 7. Markup-mode pipeline

The thumb-pinky pinch is an edge-triggered toggle: the state changes once as
the pinch begins, not repeatedly for every frame. When markup mode is enabled,
the program creates the transparent overlay and tracks the foreground window.

Inside markup mode:

- The palm center controls the cursor and the eraser.
- A thumb-index pinch starts drawing only after the pinch remains below
  `0.04` for `0.08` seconds. It stops drawing once the distance reaches
  `0.065`, using hysteresis to reduce flicker.
- Pen movement uses the index fingertip with the drawing offset and fine cursor
  stabilization.
- A closed palm plus thumb-middle pinch adjusts the eraser size vertically.
- An open palm plus thumb-middle pinch adjusts the brush width vertically.
- Closing the palm in open-palm erasing mode moves the cursor and erases
  strokes within the eraser radius.
- Thumb-ring held for 0.8 seconds clears all strokes.

Tool-size adjustment uses the midpoint of thumb-middle pinch height as a
baseline. Each 0.025 normalized units of upward movement adds a tool step;
downward movement removes it. Brush width is bounded from 2 to 32 pixels.
Eraser radius is bounded from 6 to 60 pixels.

### 8. Markup overlay rendering

The markup overlay is a Windows-specific Tkinter window. It is topmost,
borderless, click-through, and transparent for the `#010203` key color. It
attaches to the active foreground window and stores separate stroke items per
window.

The overlay:

1. Finds the foreground application window.
2. Ignores the camera preview, the overlay itself, and floating tool windows
   such as recorder controls, keeping the previous application as the target.
3. Repositions and resizes itself to the target window's bounds.
4. Converts desktop cursor coordinates to overlay-relative coordinates.
5. Draws rounded dots or interpolated lines in pink.
6. Tests line segments against the eraser radius for erasing.
7. Hides and shows separate stroke sets as the foreground window changes.

The markup cannot be created on a non-Windows platform or on unsupported
Windows transparency configurations. Exiting markup mode still keeps the
overlay object alive until the application exits, so switching markup off
finishes strokes and switching it back on reuses the same drawing surface.

### 9. Preview and shutdown

The camera preview is always on top. If a thumb-index grab intersects the
preview window, the pinch becomes a window-drag operation instead of a mouse
button press. The saved grab offset keeps the window under the same point
during movement.

Pressing `Q` while the camera window is focused:

1. Sets the stop event.
2. Releases an active left mouse button.
3. Stops capture and tracking threads.
4. Closes the markup overlay.
5. Releases the camera and destroys OpenCV windows.
