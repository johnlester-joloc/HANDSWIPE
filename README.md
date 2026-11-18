# I-SWIPE

An OpenCV and MediaPipe finger-tracking mouse controller.

## Features

- Move the system cursor with the index fingertip.
- Pinch thumb and index finger for a left click.
- Pinch thumb and middle finger for a right click.
- Close the palm and move it vertically to scroll.
- Smooth cursor movement with jitter filtering, edge correction, and click cooldown to reduce accidental input.
- Keep an always-on-top camera preview with a highlighted tracking area and deadzone.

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
`--vertical-bias` expands downward movement for webcams positioned above the screen. The camera preview stays on top of other windows and shades the tracking deadzone.
