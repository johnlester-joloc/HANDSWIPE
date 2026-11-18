# I-SWIPE

An OpenCV and MediaPipe finger-tracking mouse controller.

## Features

- Move the system cursor with the index fingertip.
- Pinch thumb and index finger for a left click.
- Pinch thumb and middle finger for a right click.
- Smooth cursor movement and click cooldown to reduce accidental input.

## Setup

Requires Python 3.9-3.12 and a webcam. The code uses MediaPipe's legacy
`solutions` API, which is not included in MediaPipe 1.x.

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
python finger_mouse.py --no-mouse
```

`--no-mouse` is useful for checking camera tracking without moving or clicking the system cursor.
