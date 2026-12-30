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
MIN_COLOR_RATIO = 0.48
SEARCH_SCORE_FLOOR = 0.85
ACQUIRE_MATCH_THRESHOLD = 0.945
TRACK_MATCH_THRESHOLD = 0.94
TEMPLATE_SCALES = (0.85, 0.95, 1.0, 1.05, 1.15)
LOCAL_SEARCH_RADIUS = 280
LOOP_FPS = 40

# Tracking settings
SMOOTHING = 0.45
MAX_TRACK_JUMP = 260
LOST_TARGET_RELEASE_SECONDS = 0.25
CONFIRM_FRAMES = 5
CONFIRM_RADIUS = 45

# Movement settings
PULSE_PERIOD = 0.14
MIN_PULSE_ON = 0.025
MAX_PULSE_ON = 0.085
MAX_KEY_HOLD_SECONDS = 0.20
WATCHDOG_INTERVAL = 0.02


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
        gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.templates = []

        for scale in TEMPLATE_SCALES:
            width = max(8, int(gray.shape[1] * scale))
            height = max(8, int(gray.shape[0] * scale))
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            template = cv2.resize(gray, (width, height), interpolation=interpolation)
            alpha_mask = None

            if alpha is not None:
                alpha_mask = cv2.resize(
                    alpha, (width, height), interpolation=cv2.INTER_AREA
                )
                alpha_mask = np.where(alpha_mask > 24, alpha_mask, 0).astype(np.uint8)

            self.templates.append((template, alpha_mask, width, height))

    def color_ratio(self, color_mask, x, y, width, height, alpha):
        frame_h, frame_w = color_mask.shape
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + width)
        y2 = min(frame_h, y + height)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        region = color_mask[y1:y2, x1:x2]
        if alpha is not None:
            mask = alpha[y1 - y:y2 - y, x1 - x:x2 - x] > 24
            total = int(np.count_nonzero(mask))
            if total == 0:
                return 0.0
            matched = int(np.count_nonzero((region > 0) & mask))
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
                    image, template, cv2.TM_CCORR_NORMED, mask=alpha
                )
            else:
                result = cv2.matchTemplate(
                    image, template, cv2.TM_CCOEFF_NORMED
                )

            work = result.copy()
            for _ in range(10):
                _, score, _, location = cv2.minMaxLoc(work)
                if score < SEARCH_SCORE_FLOOR:
                    break

                x = rx + location[0]
                y = ry + location[1]
                ratio = self.color_ratio(color_mask, x, y, tw, th, alpha)
                candidates.append({
                    "x": x + tw // 2,
                    "y": y + th // 2,
                    "score": float(score),
                    "color_ratio": float(ratio)
                })

                lx, ly = location
                x1 = max(0, lx - tw // 2)
                x2 = min(work.shape[1], lx + tw // 2 + 1)
                y1 = max(0, ly - th // 2)
                y2 = min(work.shape[0], ly + th // 2 + 1)
                work[y1:y2, x1:x2] = -1

        return candidates

    def detect(self, frame, previous=None, score_threshold=ACQUIRE_MATCH_THRESHOLD):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        color_mask = make_color_mask(frame)
        height, width = gray.shape
        all_candidates = []

        if previous is not None:
            px, py = previous
            radius = LOCAL_SEARCH_RADIUS
            x1 = max(0, int(px - radius))
            y1 = max(0, int(py - radius))
            x2 = min(width, int(px + radius))
            y2 = min(height, int(py + radius))
            local_candidates = self.search(
                gray, color_mask, (x1, y1, x2 - x1, y2 - y1)
            )
            all_candidates.extend(local_candidates)

            local_valid = [
                item for item in local_candidates
                if item["score"] >= score_threshold
                and item["color_ratio"] >= MIN_COLOR_RATIO
            ]
            if local_valid:
                all_candidates = local_valid
            else:
                all_candidates = self.search(
                    gray, color_mask, (0, 0, width, height)
                )
        else:
            all_candidates = self.search(
                gray, color_mask, (0, 0, width, height)
            )

        if not all_candidates:
            return None

        valid = [
            item for item in all_candidates
            if item["score"] >= score_threshold
            and item["color_ratio"] >= MIN_COLOR_RATIO
        ]

        pool = valid if valid else all_candidates
        if previous is None:
            best = max(pool, key=lambda item: item["score"])
        else:
            px, py = previous

            def quality(item):
                distance = np.hypot(item["x"] - px, item["y"] - py)
                return item["score"] - min(distance / 1400, 0.20)

            best = max(pool, key=quality)

        best = dict(best)
        best["accepted"] = bool(valid)
        return best


class MovementController:
    def __init__(self):
        self.keyboard = Controller()
        self.pressed_at = {}
        self.lock = threading.Lock()
        self.enabled = False
        self.watchdog_stop = threading.Event()
        self.watchdog = threading.Thread(
            target=self._watchdog_loop,
            daemon=True,
            name="MovementKeyWatchdog"
        )
        self.watchdog.start()

    def _release_all_locked(self):
        for key in list(self.pressed_at):
            try:
                self.keyboard.release(key)
            except Exception:
                pass
        self.pressed_at.clear()

    def _watchdog_loop(self):
        while not self.watchdog_stop.wait(WATCHDOG_INTERVAL):
            now = time.monotonic()
            with self.lock:
                expired = [
                    key for key, pressed_at in self.pressed_at.items()
                    if now - pressed_at >= MAX_KEY_HOLD_SECONDS
                ]
                for key in expired:
                    try:
                        self.keyboard.release(key)
                    except Exception:
                        pass
                    self.pressed_at.pop(key, None)

    def enable(self):
        with self.lock:
            self.enabled = True

    def update(self, wanted):
        wanted = set(wanted)
        now = time.monotonic()
        with self.lock:
            if not self.enabled:
                self._release_all_locked()
                return

            current = set(self.pressed_at)
            for key in current - wanted:
                try:
                    self.keyboard.release(key)
                except Exception:
                    pass
                self.pressed_at.pop(key, None)

            for key in wanted - current:
                self.keyboard.press(key)
                self.pressed_at[key] = now

    def release_all(self):
        with self.lock:
            self._release_all_locked()

    def disable(self):
        with self.lock:
            self.enabled = False
            self._release_all_locked()

    def shutdown(self):
        self.disable()
        self.watchdog_stop.set()
        if self.watchdog.is_alive() and threading.current_thread() is not self.watchdog:
            self.watchdog.join(timeout=0.15)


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
        pulse_length = MIN_PULSE_ON + strength * (MAX_PULSE_ON - MIN_PULSE_ON)
        if phase < pulse_length:
            keys.add(positive if error > 0 else negative)

    return keys


class BossTracker:
    def __init__(self, status_callback=None):
        self.detector = SkullDetector()
        self.movement = MovementController()
        self.settings = {"offset_x": 0, "offset_y": 0, "deadzone": 10}
        self.settings_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.worker = None
        self._state_lock = threading.Lock()
        self._running = False
        self.status_callback = status_callback
        self.last_status_update = 0

    @property
    def running(self):
        with self._state_lock:
            return self._running

    def update_settings(self, offset_x, offset_y, deadzone):
        with self.settings_lock:
            self.settings = {
                "offset_x": offset_x,
                "offset_y": offset_y,
                "deadzone": deadzone
            }

    def status(self, message, force=False):
        now = time.monotonic()
        if force or now - self.last_status_update >= 0.12:
            self.last_status_update = now
            if self.status_callback:
                self.status_callback(message)

    def start(self):
        with self._state_lock:
            if self._running:
                return
            self.stop_event.clear()
            self.movement.enable()
            self._running = True
            self.worker = threading.Thread(
                target=self.run,
                daemon=True,
                name="BossTrackerWorker"
            )
            try:
                self.worker.start()
            except Exception:
                self._running = False
                self.movement.shutdown()
                raise

    def stop(self):
        self.stop_event.set()
        self.movement.disable()

    def run(self):
        previous = None
        smoothed = None
        candidate_anchor = None
        candidate_hits = 0
        tracking_active = False
        last_confirmed_seen = 0.0
        frame_period = 1 / LOOP_FPS
        error_message = None

        try:
            with mss.mss() as capture:
                monitor = capture.monitors[1]
                screen_w = monitor["width"]
                screen_h = monitor["height"]

                while not self.stop_event.is_set():
                    started = time.perf_counter()
                    shot = np.asarray(capture.grab(monitor))
                    frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
                    now = time.monotonic()
                    score_floor = (
                        TRACK_MATCH_THRESHOLD if tracking_active
                        else ACQUIRE_MATCH_THRESHOLD
                    )
                    found = self.detector.detect(frame, previous, score_floor)
                    rejection_message = None

                    if found is not None and not found.get("accepted", False):
                        rejection_message = (
                            f"Rejected candidate | Skull: ({found['x']}, {found['y']}) | "
                            f"Match: {found['score']:.2f} | "
                            f"Color: {found['color_ratio']:.3f}"
                        )
                        found = None

                    if found is not None and previous is not None:
                        jump = np.hypot(
                            found["x"] - previous[0],
                            found["y"] - previous[1]
                        )
                        if jump > MAX_TRACK_JUMP:
                            rejection_message = (
                                f"Rejected jump | Skull: ({found['x']}, {found['y']}) | "
                                f"Match: {found['score']:.2f} | "
                                f"Color: {found['color_ratio']:.3f}"
                            )
                            found = None

                    if found is not None:
                        point = (found["x"], found["y"])
                        previous = point

                        if candidate_anchor is None:
                            candidate_anchor = point
                            candidate_hits = 1
                        else:
                            distance = np.hypot(
                                point[0] - candidate_anchor[0],
                                point[1] - candidate_anchor[1]
                            )
                            if distance <= CONFIRM_RADIUS:
                                candidate_hits += 1
                                candidate_anchor = (
                                    0.5 * candidate_anchor[0] + 0.5 * point[0],
                                    0.5 * candidate_anchor[1] + 0.5 * point[1]
                                )
                            else:
                                candidate_anchor = point
                                candidate_hits = 1

                        if candidate_hits >= CONFIRM_FRAMES:
                            tracking_active = True
                            last_confirmed_seen = now
                            if smoothed is None:
                                smoothed = [float(point[0]), float(point[1])]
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
                                smoothed[0], smoothed[1],
                                screen_w, screen_h, settings
                            )
                            phase = time.monotonic() % PULSE_PERIOD
                            keys = calculate_movement(
                                error_x, error_y, settings["deadzone"], phase
                            )
                            if self.stop_event.is_set():
                                break
                            self.movement.update(keys)
                            self.status(
                                f"Tracking | Skull: {point} | "
                                f"Error: ({error_x:+.0f}, {error_y:+.0f}) | "
                                f"Match: {found['score']:.2f} | "
                                f"Color: {found['color_ratio']:.3f}"
                            )
                        else:
                            self.movement.release_all()
                            self.status(
                                f"Verifying {candidate_hits}/{CONFIRM_FRAMES} | "
                                f"Skull: {point} | Match: {found['score']:.2f} | "
                                f"Color: {found['color_ratio']:.3f}"
                            )
                    else:
                        candidate_anchor = None
                        candidate_hits = 0
                        self.movement.release_all()

                        if (
                            tracking_active and
                            now - last_confirmed_seen > LOST_TARGET_RELEASE_SECONDS
                        ):
                            tracking_active = False
                            previous = None
                            smoothed = None

                        if rejection_message:
                            self.status(rejection_message)
                        elif tracking_active:
                            lost_for = now - last_confirmed_seen
                            self.status(
                                f"Target lost | Movement released | "
                                f"Rechecking ({lost_for:.2f}s)"
                            )
                        else:
                            previous = None
                            smoothed = None
                            self.status("Searching for skull...")

                    elapsed = time.perf_counter() - started
                    self.stop_event.wait(max(0, frame_period - elapsed))

        except Exception as exc:
            error_message = str(exc)
        finally:
            self.movement.shutdown()
            with self._state_lock:
                self._running = False
            if error_message:
                self.status(f"Stopped | Error: {error_message}", force=True)
            else:
                self.status("Stopped", force=True)
