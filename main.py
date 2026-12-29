
import threading
import time
from pathlib import Path

import cv2
import mss
import numpy as np
from pynput.keyboard import Controller

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "red_skull.png"

# Detection settings
RGB_COLOR = (208, 54, 54)
COLOR_TOLERANCE = 35
MIN_COLOR_RATIO = 0.025
MATCH_THRESHOLD = 0.62
TEMPLATE_SCALES = (0.85, 0.95, 1.0, 1.05, 1.15)
LOCAL_SEARCH_RADIUS = 280
LOOP_FPS = 40

# Tracking settings
SMOOTHING = 0.45
MAX_TRACK_JUMP = 260
LOST_TARGET_RELEASE_SECONDS = 0.25

# Movement settings
PULSE_PERIOD = 0.14
MIN_PULSE_ON = 0.025
MAX_PULSE_ON = 0.085


def make_color_mask(frame):
    target = np.array(RGB_COLOR[::-1], dtype=np.int16)
    frame = frame.astype(np.int16)

    lower = np.clip(target - COLOR_TOLERANCE, 0, 255).astype(np.uint8)
    upper = np.clip(target + COLOR_TOLERANCE, 0, 255).astype(np.uint8)

    return cv2.inRange(frame, lower, upper)


class SkullDetector:
    def __init__(self):
        raw = cv2.imread(str(TEMPLATE_PATH), cv2.IMREAD_UNCHANGED)

        if raw is None:
            raise FileNotFoundError(
                f"Cannot find {TEMPLATE_PATH.name} in the program folder."
            )

        alpha = raw[:, :, 3] if raw.ndim == 3 and raw.shape[2] == 4 else None
        bgr = raw[:, :, :3] if alpha is not None else raw

        if bgr.ndim == 2:
            gray = bgr
        else:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        self.templates = []

        for scale in TEMPLATE_SCALES:
            width = max(8, int(gray.shape[1] * scale))
            height = max(8, int(gray.shape[0] * scale))

            interpolation = (
                cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            )

            template = cv2.resize(
                gray, (width, height), interpolation=interpolation
            )

            alpha_mask = None

            if alpha is not None:
                alpha_mask = cv2.resize(
                    alpha,
                    (width, height),
                    interpolation=cv2.INTER_AREA
                )
                alpha_mask = np.where(
                    alpha_mask > 24, alpha_mask, 0
                ).astype(np.uint8)

            self.templates.append(
                (template, alpha_mask, width, height)
            )

    def color_ratio(self, color_mask, x, y, width, height, alpha):
        h, w = color_mask.shape

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + width)
        y2 = min(h, y + height)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        region = color_mask[y1:y2, x1:x2]

        if alpha is not None:
            mask = alpha[
                y1 - y:y2 - y,
                x1 - x:x2 - x
            ] > 24

            total = int(np.count_nonzero(mask))

            if total == 0:
                return 0.0

            matched = int(np.count_nonzero(
                (region > 0) & mask
            ))

            return matched / total

        return cv2.countNonZero(region) / region.size

    def search(self, gray, color_mask, region):
        rx, ry, rw, rh = region
        image = gray[ry:ry + rh, rx:rx + rw]

        if image.size == 0:
            return []

        candidates = []

        for template, alpha, tw, th in self.templates:
            if tw > image.shape[1] or th > image.shape[0]:
                continue

            if alpha is not None and cv2.countNonZero(alpha) > 0:
                result = cv2.matchTemplate(
                    image,
                    template,
                    cv2.TM_CCORR_NORMED,
                    mask=alpha
                )
                threshold = max(0.48, MATCH_THRESHOLD - 0.08)
            else:
                result = cv2.matchTemplate(
                    image,
                    template,
                    cv2.TM_CCOEFF_NORMED
                )
                threshold = MATCH_THRESHOLD

            work = result.copy()

            for _ in range(10):
                _, score, _, location = cv2.minMaxLoc(work)

                if score < threshold:
                    break

                x = rx + location[0]
                y = ry + location[1]

                ratio = self.color_ratio(
                    color_mask, x, y, tw, th, alpha
                )

                if ratio >= MIN_COLOR_RATIO:
                    candidates.append({
                        "x": x + tw // 2,
                        "y": y + th // 2,
                        "score": float(score),
                        "color_ratio": ratio
                    })

                lx, ly = location

                x1 = max(0, lx - tw // 2)
                x2 = min(work.shape[1], lx + tw // 2 + 1)
                y1 = max(0, ly - th // 2)
                y2 = min(work.shape[0], ly + th // 2 + 1)

                work[y1:y2, x1:x2] = -1

        return candidates

    def detect(self, frame, previous=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        color_mask = make_color_mask(frame)

        height, width = gray.shape
        candidates = []

        if previous is not None:
            px, py = previous
            radius = LOCAL_SEARCH_RADIUS

            x1 = max(0, px - radius)
            y1 = max(0, py - radius)
            x2 = min(width, px + radius)
            y2 = min(height, py + radius)

            candidates = self.search(
                gray,
                color_mask,
                (x1, y1, x2 - x1, y2 - y1)
            )

        if not candidates:
            candidates = self.search(
                gray,
                color_mask,
                (0, 0, width, height)
            )

        if not candidates:
            return None

        if previous is None:
            return max(candidates, key=lambda c: c["score"])

        px, py = previous

        def quality(candidate):
            distance = np.hypot(
                candidate["x"] - px,
                candidate["y"] - py
            )

            penalty = min(distance / 1400, 0.20)

            return candidate["score"] - penalty

        return max(candidates, key=quality)


class MovementController:
    def __init__(self):
        self.keyboard = Controller()
        self.pressed = set()
        self.lock = threading.Lock()

    def update(self, wanted):
        wanted = set(wanted)

        with self.lock:
            for key in self.pressed - wanted:
                self.keyboard.release(key)

            for key in wanted - self.pressed:
                self.keyboard.press(key)

            self.pressed = wanted

    def release_all(self):
        with self.lock:
            for key in list(self.pressed):
                try:
                    self.keyboard.release(key)
                except Exception:
                    pass

            self.pressed.clear()


def calculate_error(skull_x, skull_y, screen_w, screen_h, settings):
    target_x = screen_w // 2 + settings["offset_x"]
    target_y = screen_h // 2 + settings["offset_y"]

    return skull_x - target_x, skull_y - target_y


def calculate_movement(error_x, error_y, deadzone, phase):
    keys = set()

    for error, negative, positive in (
        (error_x, "a", "d"),
        (error_y, "w", "s")
    ):
        distance = abs(error)

        if distance <= deadzone:
            continue

        strength = min(1.0, (distance - deadzone) / 120.0)

        pulse_length = (
            MIN_PULSE_ON +
            strength * (MAX_PULSE_ON - MIN_PULSE_ON)
        )

        if phase < pulse_length:
            keys.add(positive if error > 0 else negative)

    return keys


class BossTracker:
    def __init__(self, status_callback=None):
        self.detector = SkullDetector()
        self.movement = MovementController()

        self.settings = {
            "offset_x": 0,
            "offset_y": 0,
            "deadzone": 10
        }

        self.settings_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.worker = None
        self.running = False

        self.status_callback = status_callback
        self.last_status_update = 0

    def update_settings(self, offset_x, offset_y, deadzone):
        with self.settings_lock:
            self.settings = {
                "offset_x": offset_x,
                "offset_y": offset_y,
                "deadzone": deadzone
            }

    def status(self, message):
        now = time.monotonic()

        if now - self.last_status_update >= 0.12:
            self.last_status_update = now

            if self.status_callback:
                self.status_callback(message)

    def start(self):
        if self.running:
            return

        self.stop_event.clear()
        self.running = True

        self.worker = threading.Thread(
            target=self.run,
            daemon=True
        )
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        self.movement.release_all()

    def run(self):
        previous = None
        smoothed = None
        last_seen = 0
        frame_period = 1 / LOOP_FPS

        try:
            with mss.mss() as capture:
                # monitors[1] is the primary monitor.
                # This avoids using the combined area of multiple monitors.
                monitor = capture.monitors[1]

                screen_w = monitor["width"]
                screen_h = monitor["height"]

                while not self.stop_event.is_set():
                    started = time.perf_counter()

                    shot = np.asarray(capture.grab(monitor))
                    frame = cv2.cvtColor(
                        shot, cv2.COLOR_BGRA2BGR
                    )

                    found = self.detector.detect(frame, previous)

                    if found is not None:
                        point = (found["x"], found["y"])

                        if previous is not None:
                            jump = np.hypot(
                                point[0] - previous[0],
                                point[1] - previous[1]
                            )

                            if jump > MAX_TRACK_JUMP:
                                found = None

                    if found is not None:
                        point = (found["x"], found["y"])
                        previous = point
                        last_seen = time.monotonic()

                        if smoothed is None:
                            smoothed = [
                                float(point[0]),
                                float(point[1])
                            ]
                        else:
                            smoothed[0] = (
                                SMOOTHING * smoothed[0] +
                                (1 - SMOOTHING) * point[0]
                            )
                            smoothed[1] = (
                                SMOOTHING * smoothed[1] +
                                (1 - SMOOTHING) * point[1]
                            )

                        with self.settings_lock:
                            settings = dict(self.settings)

                        error_x, error_y = calculate_error(
                            smoothed[0],
                            smoothed[1],
                            screen_w,
                            screen_h,
                            settings
                        )

                        phase = time.monotonic() % PULSE_PERIOD

                        keys = calculate_movement(
                            error_x,
                            error_y,
                            settings["deadzone"],
                            phase
                        )

                        self.movement.update(keys)

                        self.status(
                            f"Tracking | Skull: {point} | "
                            f"Error: ({error_x:+.0f}, {error_y:+.0f}) | "
                            f"Match: {found['score']:.2f}"
                        )

                    else:
                        if (
                            time.monotonic() - last_seen >
                            LOST_TARGET_RELEASE_SECONDS
                        ):
                            self.movement.release_all()
                            previous = None
                            smoothed = None

                        self.status("Searching for skull...")

                    elapsed = time.perf_counter() - started

                    self.stop_event.wait(
                        max(0, frame_period - elapsed)
                    )

        except Exception as exc:
            self.status(f"Error: {exc}")

        finally:
            self.movement.release_all()
            self.running = False
            self.status("Stopped")
