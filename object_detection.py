"""Track hand gestures and display a small virtual B-flat clarinet fingering chart."""

from collections import deque
import hashlib
from math import acos, degrees, dist
import os
from pathlib import Path
import tempfile
from time import monotonic_ns
from typing import Mapping, Sequence
from urllib.request import urlopen


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
FINGER_NAMES = (
    "left_thumb",
    "left_index",
    "left_middle",
    "left_ring",
    "left_pinky",
    "right_thumb",
    "right_index",
    "right_middle",
    "right_ring",
    "right_pinky",
)

B3_FINGERING = frozenset(
    {"left_thumb", "left_index", "left_middle", "left_ring", "right_middle"}
)

NOTE_FINGERINGS = {
    frozenset(
        {
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_index",
            "right_middle",
            "right_ring",
        }
    ): "G3",
    frozenset(
        {
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_index",
            "right_middle",
        }
    ): "A3",
    B3_FINGERING: "B3",
    frozenset({"left_thumb", "left_index", "left_middle", "left_ring"}): "C4",
    frozenset({"left_thumb", "left_index", "left_middle"}): "D4",
    frozenset({"left_thumb", "left_index"}): "E4",
    frozenset({"left_thumb"}): "F4",
    frozenset(): "G4",
}

PRIMARY_FINGERS = (
    "left_thumb",
    "left_index",
    "left_middle",
    "left_ring",
    "right_index",
    "right_middle",
    "right_ring",
)
C5_STANDARD_FINGERING = frozenset(
    {
        "left_thumb",
        "left_index",
        "left_middle",
        "left_ring",
        "right_index",
        "right_middle",
        "right_ring",
        "right_pinky",
    }
)
C5_FULL_FINGERING = frozenset(
    {
        "left_thumb",
        "left_index",
        "left_middle",
        "left_ring",
        "right_thumb",
        "right_index",
        "right_middle",
        "right_ring",
        "right_pinky",
    }
)
D5_FULL_FINGERING = C5_FULL_FINGERING - {"right_pinky"}
C6_THUMB_FINGERING = frozenset({"left_thumb", "right_thumb"})
# Basic Boehm clarion fingerings; the virtual right thumb selects the upper register.
RIGHT_THUMB_REGISTER_FINGERINGS = {
    frozenset(
        {
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_index",
            "right_middle",
            "right_ring",
        }
    ): "D5",
    frozenset(
        {
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_index",
            "right_middle",
        }
    ): "E5",
    frozenset(
        {
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_index",
        }
    ): "F5",
    frozenset({"left_thumb", "left_index", "left_middle", "left_ring"}): "G5",
    frozenset({"left_thumb", "left_index", "left_middle"}): "A5",
    frozenset({"left_thumb", "left_index"}): "B5",
    frozenset({"left_thumb"}): "C6",
}
NOTE_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
NOTE_OFFSETS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
HAND_LANDMARKS = {
    "thumb": (2, 3, 4),
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}


def _joint_angle_degrees(
    landmarks: Sequence[Sequence[float]],
    first: int,
    joint: int,
    third: int,
) -> float:
    toward_first = tuple(
        landmarks[first][axis] - landmarks[joint][axis]
        for axis in range(len(landmarks[joint]))
    )
    toward_third = tuple(
        landmarks[third][axis] - landmarks[joint][axis]
        for axis in range(len(landmarks[joint]))
    )
    first_length = dist(landmarks[first], landmarks[joint])
    third_length = dist(landmarks[third], landmarks[joint])
    if first_length == 0 or third_length == 0:
        return 180.0
    cosine = sum(a * b for a, b in zip(toward_first, toward_third)) / (first_length * third_length)
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def finger_is_pressed(
    landmarks: Sequence[Sequence[float]],
    finger: str,
    previously_pressed: bool = False,
    release_angle: float = 155,
) -> bool:
    """Estimate a covered hole from 3D finger curl with a release/press margin."""
    if finger not in HAND_LANDMARKS:
        raise ValueError(f"Unknown finger: {finger}")
    if len(landmarks) < 21:
        return False

    base, joint, tip = HAND_LANDMARKS[finger]
    if finger == "thumb":
        palm_width = dist(landmarks[5], landmarks[17])
        if palm_width == 0:
            return False
        tip_to_index_ratio = dist(landmarks[tip], landmarks[5]) / palm_width
        joint_angle = _joint_angle_degrees(landmarks, base, joint, tip)
        threshold = release_angle if previously_pressed else 145
        ratio_threshold = 0.7 if previously_pressed else 0.55
        return tip_to_index_ratio < ratio_threshold or joint_angle < threshold
    if finger == "pinky":
        dip_angle = _joint_angle_degrees(landmarks, joint, 19, tip)
        segment_length = (
            dist(landmarks[base], landmarks[joint])
            + dist(landmarks[joint], landmarks[19])
            + dist(landmarks[19], landmarks[tip])
        )
        if segment_length == 0:
            return False
        extension_ratio = dist(landmarks[base], landmarks[tip]) / segment_length
        pip_angle = _joint_angle_degrees(landmarks, base, joint, tip)
        angle_threshold = release_angle if previously_pressed else 135
        ratio_threshold = 0.82 if previously_pressed else 0.7
        return (
            pip_angle < angle_threshold
            or dip_angle < angle_threshold
            or extension_ratio < ratio_threshold
        )
    threshold = release_angle if previously_pressed else 135
    return _joint_angle_degrees(landmarks, base, joint, tip) < threshold


def classify_note(finger_states: Mapping[str, bool]) -> str | None:
    """Return a written note for a supported basic fingering, or None."""
    if any(name not in finger_states for name in FINGER_NAMES):
        return None

    pressed_all = frozenset(name for name in FINGER_NAMES if finger_states[name])
    if pressed_all == C6_THUMB_FINGERING:
        return "C6"
    if pressed_all == C5_FULL_FINGERING:
        return "C5"
    if pressed_all == C5_STANDARD_FINGERING:
        return "C5"
    if pressed_all == D5_FULL_FINGERING:
        return "D5"

    if finger_states["right_thumb"] and not any(
        finger_states[name] for name in FINGER_NAMES if name != "right_thumb"
    ):
        return "A4"

    pressed = frozenset(name for name in PRIMARY_FINGERS if finger_states[name])
    if finger_states["right_thumb"]:
        if pressed == B3_FINGERING:
            return "B4"
        upper_note = RIGHT_THUMB_REGISTER_FINGERINGS.get(pressed)
        if upper_note == "D5" and (
            finger_states["left_pinky"] or finger_states["right_pinky"]
        ):
            return None
        if upper_note == "C6" and pressed_all != C6_THUMB_FINGERING:
            return None
        return upper_note
    return NOTE_FINGERINGS.get(pressed)


class FingeringStabilizer:
    """Require a sustained pose before changing displayed finger states or notes."""

    def __init__(self) -> None:
        self._history = deque(maxlen=7)
        self._missing_frames = 0
        self.states = {name: False for name in FINGER_NAMES}
        self._candidate_note = None
        self._candidate_frames = 0
        self.note = None
        self.ready = False

    def reset(self) -> None:
        self._history.clear()
        self._missing_frames = 0
        self.states = {name: False for name in FINGER_NAMES}
        self._candidate_note = None
        self._candidate_frames = 0
        self.note = None
        self.ready = False

    def update(self, observed: Mapping[str, bool]) -> tuple[dict[str, bool], str | None, bool]:
        self._missing_frames = 0
        self._history.append({name: bool(observed.get(name, False)) for name in FINGER_NAMES})
        if len(self._history) < 5:
            return self.states.copy(), None, False

        self.ready = True
        updated = {}
        for name in FINGER_NAMES:
            votes = sum(sample[name] for sample in self._history)
            release_votes = 3 if name in ("left_index", "left_pinky", "right_pinky") else 2
            updated[name] = votes > release_votes if self.states[name] else votes >= 5
        self.states = updated

        candidate = classify_note(self.states)
        if candidate == self._candidate_note:
            self._candidate_frames += 1
        else:
            self._candidate_note = candidate
            self._candidate_frames = 1
        if self._candidate_frames >= 3:
            self.note = candidate
        return self.states.copy(), self.note, True

    def missing(self) -> tuple[dict[str, bool], str | None, bool]:
        self._missing_frames += 1
        if self._missing_frames > 6:
            self.reset()
        return self.states.copy(), self.note, self.ready


class FingerTapRetrigger:
    """Recognize a brief left-pinky tap while a note remains held."""

    _MIN_TAP_SECONDS = 0.04
    _MAX_TAP_SECONDS = 0.15

    def __init__(self) -> None:
        self._note = None
        self._pressed = None
        self._press_started = None

    def update(
        self, observed: Mapping[str, bool], note: str | None, timestamp: float
    ) -> bool:
        if not observed or note is None:
            self._note = note
            self._pressed = None
            self._press_started = None
            return False

        pressed = bool(observed.get("left_pinky", False))
        if note != self._note or self._pressed is None:
            self._note = note
            self._pressed = pressed
            self._press_started = None
            return False

        if pressed == self._pressed:
            if (
                self._press_started is not None
                and timestamp - self._press_started > self._MAX_TAP_SECONDS
            ):
                self._press_started = None
            return False

        self._pressed = pressed
        if pressed:
            self._press_started = timestamp
            return False

        if self._press_started is None:
            return False
        duration = timestamp - self._press_started
        self._press_started = None
        return self._MIN_TAP_SECONDS <= duration <= self._MAX_TAP_SECONDS


def sounding_note(written_note: str) -> str:
    """Transpose a B-flat clarinet's written note down a whole step."""
    letter = written_note[0].upper()
    accidental_index = 1
    semitones = NOTE_OFFSETS[letter]
    if len(written_note) > 1 and written_note[1] in ("b", "#"):
        semitones += -1 if written_note[1] == "b" else 1
        accidental_index = 2
    octave = int(written_note[accidental_index:])
    midi_number = (octave + 1) * 12 + semitones - 2
    return f"{NOTE_NAMES[midi_number % 12]}{midi_number // 12 - 1}"


def note_frequency(written_note: str) -> float:
    """Return the frequency in Hz for the note a B-flat clarinet sounds."""
    sounding = sounding_note(written_note)
    letter = sounding[0]
    semitones = NOTE_OFFSETS[letter]
    accidental_index = 1
    if len(sounding) > 1 and sounding[1] in ("b", "#"):
        semitones += -1 if sounding[1] == "b" else 1
        accidental_index = 2
    octave = int(sounding[accidental_index:])
    midi_number = (octave + 1) * 12 + semitones
    return 440.0 * 2 ** ((midi_number - 69) / 12)


class ClarinetAudio:
    """Stream a sustained clarinet-like tone for the currently detected fingering."""

    def __init__(self) -> None:
        import numpy as np
        import sounddevice as sd

        self._np = np
        self._sample_rate = 44100
        self._frequency = 0.0
        self._retrigger_frames_remaining = 0
        self._active_frequency = 220.0
        self._phase = 0.0
        self._gain = 0.0
        self._stream = sd.OutputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            callback=self._render,
        )
        self._stream.start()

    def _render(self, output, frame_count, _time_info, _status) -> None:
        np = self._np
        if self._frequency > 0:
            self._active_frequency = self._frequency

        harmonics = np.arange(1, 16, 2, dtype=np.float64)
        harmonics = harmonics[harmonics * self._active_frequency < self._sample_rate / 2]
        weights = 1.0 / harmonics**1.35
        weights /= weights.sum()
        phase = self._phase + (
            2 * np.pi * self._active_frequency * np.arange(frame_count, dtype=np.float64) / self._sample_rate
        )
        waveform = sum(
            weight * np.sin(harmonic * phase)
            for harmonic, weight in zip(harmonics, weights)
        )
        target_gain = 0.18 if self._frequency > 0 else 0.0
        if self._retrigger_frames_remaining > 0:
            target_gain = 0.0
            self._retrigger_frames_remaining = max(
                0, self._retrigger_frames_remaining - frame_count
            )
        envelope = np.linspace(self._gain, target_gain, frame_count, endpoint=False)
        output[:, 0] = (waveform * envelope).astype(np.float32)
        self._gain = target_gain
        self._phase = (
            self._phase + 2 * np.pi * self._active_frequency * frame_count / self._sample_rate
        ) % (2 * np.pi)

    def set_note(self, written_note: str | None) -> None:
        self._frequency = note_frequency(written_note) if written_note else 0.0

    def retrigger(self) -> None:
        if self._frequency > 0:
            self._retrigger_frames_remaining = int(self._sample_rate * 0.06)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


def _get_hand_model_path() -> Path:
    cache_root = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    cache_dir = cache_root / "Clarinet_Player"
    model_path = cache_dir / "hand_landmarker.task"

    if model_path.exists():
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            raise RuntimeError(f"The cached hand model failed its SHA-256 check: {model_path}")
        return model_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading the MediaPipe hand-tracking model (about 8 MB)...")
    file_descriptor, temporary_name = tempfile.mkstemp(dir=cache_dir, suffix=".download")
    temporary_path = Path(temporary_name)
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with os.fdopen(file_descriptor, "wb") as output, urlopen(MODEL_URL, timeout=30) as response:
            while chunk := response.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > 32 * 1024 * 1024:
                    raise RuntimeError("The downloaded hand model exceeded the 32 MB size limit.")
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("The downloaded hand model failed its SHA-256 check.")
        os.replace(temporary_path, model_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return model_path


def _draw_fingering_panel(cv2, panel, states, note, stabilizing=False):
    panel[:] = (32, 35, 41)
    cv2.putText(panel, "VIRTUAL CLARINET", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2)
    cv2.putText(panel, "G3-C6 - right thumb selects upper register", (22, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (185, 190, 200), 1)

    if note:
        note_text = f"{note} sounds {sounding_note(note)}"
    elif stabilizing:
        note_text = "Hold fingering steady"
    else:
        note_text = "No matching fingering"
    cv2.putText(panel, note_text, (22, 126), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 220, 140) if note else (170, 175, 185), 2)
    cv2.putText(panel, "Repeat note: quick left pinky tap", (22, 153), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 190, 200), 1)

    labels = (
        ("Left thumb", "left_thumb"),
        ("Left index", "left_index"),
        ("Left middle", "left_middle"),
        ("Left ring", "left_ring"),
        ("Left pinky", "left_pinky"),
        ("Right thumb (register / B4)", "right_thumb"),
        ("Right index", "right_index"),
        ("Right middle", "right_middle"),
        ("Right ring", "right_ring"),
        ("Right pinky (C5)", "right_pinky"),
    )
    cv2.putText(panel, "Covered holes / keys", (22, 177), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (210, 215, 225), 1)

    top = 205
    spacing = 34
    center_x = panel.shape[1] // 2
    for i, (label, finger) in enumerate(labels):
        y = top + i * spacing
        pressed = bool(states.get(finger, False))
        color = (65, 195, 125) if pressed else (95, 100, 110)
        cv2.circle(panel, (center_x, y), 12, color, -1)
        cv2.putText(panel, label, (22, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 240), 1)
        cv2.putText(panel, "COVERED" if pressed else "open", (center_x + 24, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

    cv2.putText(panel, "A4: right thumb only; B4: B3 + thumb", (22, panel.shape[0] - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (190, 195, 205), 1)
    cv2.putText(panel, "G4: open; C5: standard/full; C6: both thumbs", (22, panel.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (155, 160, 170), 1)


def run_camera(camera_index: int, width: int, height: int, confidence: float) -> None:
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing camera-tracking dependency. Install the project dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    model_path = _get_hand_model_path()
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence,
        min_tracking_confidence=confidence,
    )
    hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        hand_landmarker.close()
        raise RuntimeError(f"Could not open camera {camera_index}. Try --camera with another camera index.")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    stabilizer = FingeringStabilizer()
    tap_retrigger = FingerTapRetrigger()
    audio = None
    try:
        audio = ClarinetAudio()
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("The camera stopped returning frames.")

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = monotonic_ns() // 1_000_000
            result = hand_landmarker.detect_for_video(image, timestamp_ms)
            observed = {}

            if result.hand_landmarks and result.hand_world_landmarks and result.handedness:
                for hand_landmarks, world_landmarks, handedness in zip(
                    result.hand_landmarks, result.hand_world_landmarks, result.handedness
                ):
                    side = handedness[0].category_name.lower()
                    if side not in ("left", "right"):
                        continue
                    observed[side] = {
                        finger: finger_is_pressed(
                            [(point.x, point.y, point.z) for point in world_landmarks],
                            finger,
                            stabilizer.states[f"{side}_{finger}"],
                            release_angle=145 if finger == "pinky" or side == "left" and finger == "index" else 155,
                        )
                        for finger in HAND_LANDMARKS
                    }
                    mp.tasks.vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    )

            if "left" in observed and "right" in observed:
                current = {
                    f"{side}_{finger}": pressed
                    for side, fingers in observed.items()
                    for finger, pressed in fingers.items()
                }
                states, note, ready = stabilizer.update(current)
                status = "Both hands detected" if ready else "Hold both hands steady"
            else:
                current = {}
                states, note, ready = stabilizer.missing()
                status = "Both hands briefly lost" if ready else "Show both hands to the camera"
            audio.set_note(note)
            if tap_retrigger.update(current, note, timestamp_ms / 1000):
                audio.retrigger()

            view_height = 600
            view_width = int(frame.shape[1] * view_height / frame.shape[0])
            camera_view = cv2.resize(frame, (view_width, view_height))
            panel = np.zeros((view_height, 400, 3), dtype=np.uint8)
            _draw_fingering_panel(cv2, panel, states, note, stabilizing=not ready and status != "Show both hands to the camera")
            cv2.putText(camera_view, status, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 230, 150), 2)
            screen = np.hstack((camera_view, panel))
            cv2.imshow("Clarinet finger tracker - press Q to quit", screen)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if audio is not None:
            audio.close()
        hand_landmarker.close()
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=960, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    parser.add_argument("--confidence", type=float, default=0.6, help="Hand detection/tracking confidence (0-1)")
    args = parser.parse_args()
    if not 0.0 < args.confidence <= 1.0:
        parser.error("--confidence must be greater than 0 and at most 1")
    run_camera(args.camera, args.width, args.height, args.confidence)


if __name__ == "__main__":
    main()
