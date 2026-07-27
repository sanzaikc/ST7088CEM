"""
Step 7 (TASK 3): Real-time webcam demo with TEMPORAL drowsiness detection.

This is where classification becomes a drowsiness DETECTOR. A single closed-
eye frame is just a blink; drowsiness is a pattern over time. Two temporal
rules (both standard in the driver-monitoring literature -- cite them):

1. Sustained closure: eyes closed continuously for >= CLOSED_SECS seconds.
2. PERCLOS: percentage of frames with closed eyes over a rolling window
   (here 10 s). PERCLOS >= 40% is a widely used drowsiness indicator.

Pipeline per frame:
  webcam frame -> Haar cascade face detection -> Haar cascade eye detection
  within the face -> crop each eye -> CNN -> P(open) -> average over eyes
  -> update temporal state -> draw overlay, sound alarm if drowsy.

Known limitation (discuss it in the report, don't hide it): the Haar eye
cascade often FAILS to find eyes when they are closed. We handle this by
treating "face found but no eyes found" as a closed-eye observation. Also
note the domain gap: MRL is infrared, your webcam is RGB (we convert to
grayscale to reduce the gap).

Keys: q = quit.

Usage:
    python webcam_demo.py models/mobilenetv2.h5
"""

import sys
import time
from collections import deque

import cv2
import numpy as np
import tensorflow as tf

# Windows beep; on other OSes we just print the alert
try:
    import winsound
    def beep():
        winsound.Beep(1500, 400)  # 1500 Hz, 400 ms
except ImportError:
    def beep():
        print("\a", end="", flush=True)

# ---------------- temporal thresholds ----------------
CLOSED_SECS = 1.5        # continuous closure that triggers the alarm
PERCLOS_WINDOW = 10.0    # seconds
PERCLOS_THRESHOLD = 0.40 # fraction of closed frames in window
OPEN_PROB_THRESHOLD = 0.5


def main(model_path: str):
    model = tf.keras.models.load_model(model_path)
    _, h, _w, c = model.input_shape
    print(f"Model input: {h}x{h}x{c}")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam.")

    history = deque()        # (timestamp, closed_bool) within PERCLOS window
    closed_since = None      # timestamp when continuous closure began
    last_beep = 0.0

    def predict_open(eye_gray):
        """eye_gray: cropped grayscale eye region -> P(open)."""
        img = cv2.resize(eye_gray, (h, h)).astype(np.float32) / 255.0
        img = img[..., None]                       # H,W,1
        if c == 3:
            img = np.repeat(img, 3, axis=-1)       # replicate gray channel
        return float(model.predict(img[None], verbose=0).ravel()[0])

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(120, 120))
        eyes_closed = None  # None = no observation this frame

        for (fx, fy, fw, fh) in faces[:1]:
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 200, 0), 1)
            # Search eyes only in the upper half of the face
            roi = gray[fy:fy + fh // 2, fx:fx + fw]
            eyes = eye_cascade.detectMultiScale(roi, 1.1, 5, minSize=(30, 30))

            probs = []
            for (ex, ey, ew, eh) in eyes[:2]:
                eye_img = roi[ey:ey + eh, ex:ex + ew]
                p = predict_open(eye_img)
                probs.append(p)
                colour = (0, 200, 0) if p >= OPEN_PROB_THRESHOLD else (0, 0, 255)
                cv2.rectangle(frame, (fx + ex, fy + ey),
                              (fx + ex + ew, fy + ey + eh), colour, 2)
                cv2.putText(frame, f"{p:.2f}", (fx + ex, fy + ey - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)

            if probs:
                eyes_closed = (sum(probs) / len(probs)) < OPEN_PROB_THRESHOLD
            else:
                # Face visible but no eyes found: Haar cascades usually miss
                # CLOSED eyes, so treat this as a closed observation.
                eyes_closed = True
                cv2.putText(frame, "eyes not found (assumed closed)",
                            (fx, fy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 165, 255), 1)

        # ---------------- temporal state update ----------------
        if eyes_closed is not None:
            history.append((now, eyes_closed))
            if eyes_closed:
                if closed_since is None:
                    closed_since = now
            else:
                closed_since = None
        # If no face at all we make no observation. The driver may have
        # slumped out of frame -- a real system should alarm on prolonged
        # face absence too. (Good limitation to discuss.)

        # Drop history outside the PERCLOS window
        while history and now - history[0][0] > PERCLOS_WINDOW:
            history.popleft()
        perclos = (
            sum(1 for _, closed in history if closed) / len(history)
            if history else 0.0
        )

        sustained = closed_since is not None and now - closed_since >= CLOSED_SECS
        drowsy = sustained or perclos >= PERCLOS_THRESHOLD

        # ---------------- overlay ----------------
        cv2.putText(frame, f"PERCLOS(10s): {perclos:.0%}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if closed_since:
            cv2.putText(frame, f"closed for {now - closed_since:.1f}s", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        if drowsy:
            cv2.putText(frame, "DROWSINESS ALERT!", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
            if now - last_beep > 1.0:
                beep()
                last_beep = now

        cv2.imshow("Drowsiness Detection (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python webcam_demo.py <model_path.h5>")
    main(sys.argv[1])
