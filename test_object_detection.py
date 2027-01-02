import unittest

import numpy as np

from object_detection import (
    ClarinetAudio,
    FINGER_NAMES,
    FingerTapRetrigger,
    FingeringStabilizer,
    classify_note,
    finger_is_pressed,
    note_frequency,
    sounding_note,
)


def states_for(*pressed):
    states = {name: False for name in FINGER_NAMES}
    states.update({name: True for name in pressed})
    return states


class ClarinetFingeringTests(unittest.TestCase):
    def test_left_pinky_tap_retriggers_but_a_long_press_does_not(self):
        retrigger = FingerTapRetrigger()
        pose = states_for()
        self.assertFalse(retrigger.update(pose, "C4", 0.0))

        pose["left_pinky"] = True
        self.assertFalse(retrigger.update(pose, "C4", 0.1))
        pose["left_pinky"] = False
        self.assertTrue(retrigger.update(pose, "C4", 0.2))

        pose["left_pinky"] = True
        self.assertFalse(retrigger.update(pose, "C4", 0.3))
        pose["left_pinky"] = False
        self.assertFalse(retrigger.update(pose, "C4", 0.5))

    def test_supported_natural_fingerings_from_g3_through_g4(self):
        examples = {
            "G3": ("left_thumb", "left_index", "left_middle", "left_ring", "right_index", "right_middle", "right_ring"),
            "A3": ("left_thumb", "left_index", "left_middle", "left_ring", "right_index", "right_middle"),
            "B3": ("left_thumb", "left_index", "left_middle", "left_ring", "right_middle"),
            "C4": ("left_thumb", "left_index", "left_middle", "left_ring"),
            "D4": ("left_thumb", "left_index", "left_middle"),
            "E4": ("left_thumb", "left_index"),
            "F4": ("left_thumb",),
            "G4": (),
        }
        for expected, pressed in examples.items():
            with self.subTest(note=expected):
                self.assertEqual(classify_note(states_for(*pressed)), expected)

    def test_incomplete_fingerings_do_not_claim_a_note(self):
        self.assertIsNone(classify_note(states_for("left_middle")))
        self.assertIsNone(classify_note({"left_middle": True}))
        self.assertEqual(classify_note(states_for("left_thumb", "left_index", "left_pinky")), "E4")

    def test_c5_accepts_standard_and_full_hand_poses(self):
        full_hand_c5 = (
            "right_thumb",
            "left_thumb",
            "left_index",
            "right_index",
            "left_middle",
            "right_middle",
            "left_ring",
            "right_ring",
            "right_pinky",
        )
        self.assertEqual(classify_note(states_for(*full_hand_c5)), "C5")
        self.assertFalse(states_for(*full_hand_c5)["left_pinky"])
        both_pinkies_down = states_for(*full_hand_c5, "left_pinky")
        self.assertIsNone(classify_note(both_pinkies_down))
        standard_c5 = (
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_index",
            "right_middle",
            "right_ring",
            "right_pinky",
        )
        self.assertEqual(classify_note(states_for(*standard_c5)), "C5")
        self.assertEqual(classify_note(states_for("left_thumb", "right_thumb")), "C6")
        self.assertEqual(classify_note(states_for("left_thumb", "right_thumb", "left_index")), "B5")
        self.assertEqual(classify_note(states_for("left_thumb", "left_index", "left_middle", "left_ring")), "C4")

        d5_full_hand = (
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_thumb",
            "right_index",
            "right_middle",
            "right_ring",
        )
        self.assertEqual(classify_note(states_for(*d5_full_hand)), "D5")
        self.assertIsNone(classify_note(states_for(*d5_full_hand, "left_pinky")))
        self.assertEqual(classify_note(states_for(*d5_full_hand, "right_pinky")), "C5")

        stabilizer = FingeringStabilizer()
        for _ in range(8):
            _states, note, ready = stabilizer.update(states_for(*full_hand_c5))
        self.assertTrue(ready)
        self.assertEqual(note, "C5")

        c6_pose = states_for("left_thumb", "right_thumb")
        for _ in range(8):
            _states, note, ready = stabilizer.update(c6_pose)
        self.assertTrue(ready)
        self.assertEqual(note, "C6")

    def test_b4_uses_b3_fingering_with_right_thumb(self):
        b3_fingering = ("left_thumb", "left_index", "left_middle", "left_ring", "right_middle")
        self.assertEqual(classify_note(states_for(*b3_fingering)), "B3")
        self.assertEqual(classify_note(states_for(*b3_fingering, "right_thumb")), "B4")

    def test_a4_uses_only_the_right_thumb_and_g4_uses_open_hands(self):
        self.assertEqual(classify_note(states_for("right_thumb")), "A4")
        self.assertIsNone(classify_note(states_for("right_thumb", "left_index")))
        g3_fingering = (
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_index",
            "right_middle",
            "right_ring",
        )
        self.assertEqual(classify_note(states_for(*g3_fingering)), "G3")
        self.assertEqual(classify_note(states_for(*g3_fingering, "right_thumb")), "D5")
        self.assertEqual(classify_note(states_for()), "G4")

    def test_right_thumb_selects_all_natural_notes_through_c6(self):
        register_scale = (
            ("G3", ("left_thumb", "left_index", "left_middle", "left_ring", "right_index", "right_middle", "right_ring"), "D5"),
            ("A3", ("left_thumb", "left_index", "left_middle", "left_ring", "right_index", "right_middle"), "E5"),
            ("B3", ("left_thumb", "left_index", "left_middle", "left_ring", "right_middle"), "B4"),
            ("C4", ("left_thumb", "left_index", "left_middle", "left_ring"), "G5"),
            ("D4", ("left_thumb", "left_index", "left_middle"), "A5"),
            ("E4", ("left_thumb", "left_index"), "B5"),
            ("F4", ("left_thumb",), "C6"),
        )
        for lower_note, pressed, upper_note in register_scale:
            with self.subTest(note=lower_note):
                self.assertEqual(classify_note(states_for(*pressed)), lower_note)
                self.assertEqual(classify_note(states_for(*pressed, "right_thumb")), upper_note)

        f5_fingering = ("left_thumb", "left_index", "left_middle", "left_ring", "right_index")
        self.assertEqual(classify_note(states_for(*f5_fingering, "right_thumb")), "F5")

        for note, fingering in (
            ("E5", register_scale[1][1]),
            ("F5", f5_fingering),
            ("G5", register_scale[3][1]),
        ):
            with self.subTest(note=note, pinky_noise=True):
                self.assertEqual(
                    classify_note(states_for(*fingering, "right_thumb", "left_pinky", "right_pinky")),
                    note,
                )

    def test_stabilizer_ignores_single_frame_finger_jitter(self):
        stabilizer = FingeringStabilizer()
        g3_fingering = (
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
            "right_index",
            "right_middle",
            "right_ring",
        )
        g3_hands = states_for(*g3_fingering)

        for _ in range(7):
            states, note, ready = stabilizer.update(g3_hands)
        self.assertTrue(ready)
        self.assertEqual(note, "G3")
        self.assertTrue(states["left_index"])

        noisy_frame = states_for(*[name for name in g3_fingering if name != "right_ring"])
        states, note, ready = stabilizer.update(noisy_frame)
        self.assertTrue(ready)
        self.assertEqual(note, "G3")
        self.assertTrue(states["right_ring"])

    def test_stabilizer_waits_for_a_sustained_supported_fingering(self):
        stabilizer = FingeringStabilizer()
        c4 = states_for(
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
        )
        for _ in range(6):
            _states, note, _ready = stabilizer.update(c4)
        self.assertIsNone(note)

        _states, note, ready = stabilizer.update(c4)
        self.assertTrue(ready)
        self.assertEqual(note, "C4")

    def test_stabilizer_treats_missing_finger_values_as_open(self):
        stabilizer = FingeringStabilizer()
        for _ in range(7):
            states, note, ready = stabilizer.update({"left_index": True})
        self.assertTrue(ready)
        self.assertTrue(states["left_index"])
        self.assertIsNone(note)

    def test_stabilizer_holds_note_through_brief_hand_tracking_dropouts(self):
        stabilizer = FingeringStabilizer()
        c4 = states_for(
            "left_thumb",
            "left_index",
            "left_middle",
            "left_ring",
        )
        for _ in range(7):
            _states, note, ready = stabilizer.update(c4)
        self.assertTrue(ready)
        self.assertEqual(note, "C4")

        _states, note, ready = stabilizer.missing()
        self.assertTrue(ready)
        self.assertEqual(note, "C4")

        for _ in range(6):
            _states, note, ready = stabilizer.missing()
        self.assertFalse(ready)
        self.assertIsNone(note)

    def test_finger_curl_estimate_distinguishes_curled_and_extended(self):
        for finger, (base, joint, tip) in {
            "index": (5, 6, 8),
            "middle": (9, 10, 12),
            "ring": (13, 14, 16),
            "pinky": (17, 18, 20),
        }.items():
            landmarks = [(0.0, 0.0, 0.0) for _ in range(21)]
            if finger == "pinky":
                landmarks[base] = (0.0, 0.0, 0.0)
                landmarks[joint] = (0.0, 0.3, 0.0)
                landmarks[19] = (0.0, 0.6, 0.0)
                landmarks[tip] = (0.0, 0.9, 0.0)
            else:
                landmarks[base] = (0.0, 0.0, 0.0)
                landmarks[joint] = (0.0, 0.5, 0.0)
                landmarks[tip] = (0.0, 0.8, 0.0)
            with self.subTest(finger=finger, pose="extended"):
                self.assertFalse(finger_is_pressed(landmarks, finger))

            landmarks[tip] = (0.3, 0.6 if finger == "pinky" else 0.5, 0.0)
            with self.subTest(finger=finger, pose="curled"):
                self.assertTrue(finger_is_pressed(landmarks, finger))

    def test_finger_press_threshold_has_hysteresis(self):
        landmarks = [(0.0, 0.0, 0.0) for _ in range(21)]
        landmarks[5] = (0.0, -0.5, 0.0)
        landmarks[6] = (0.0, 0.0, 0.0)
        landmarks[8] = (0.25, 0.433, 0.0)
        self.assertFalse(finger_is_pressed(landmarks, "index"))
        self.assertTrue(finger_is_pressed(landmarks, "index", previously_pressed=True))
        self.assertFalse(
            finger_is_pressed(landmarks, "index", previously_pressed=True, release_angle=145)
        )

    def test_stabilizer_releases_left_index_after_four_open_frames(self):
        stabilizer = FingeringStabilizer()
        pressed_index = states_for("left_index")
        open_hands = states_for()
        for _ in range(5):
            states, _note, _ready = stabilizer.update(pressed_index)
        self.assertTrue(states["left_index"])

        for _ in range(3):
            states, _note, _ready = stabilizer.update(open_hands)
        self.assertTrue(states["left_index"])

        states, _note, _ready = stabilizer.update(open_hands)
        self.assertFalse(states["left_index"])

    def test_stabilizer_releases_both_pinkies_after_four_open_frames(self):
        for pinky in ("left_pinky", "right_pinky"):
            with self.subTest(pinky=pinky):
                stabilizer = FingeringStabilizer()
                pressed_pinky = states_for(pinky)
                open_hands = states_for()
                for _ in range(7):
                    states, _note, _ready = stabilizer.update(pressed_pinky)
                self.assertTrue(states[pinky])

                for _ in range(3):
                    states, _note, _ready = stabilizer.update(open_hands)
                self.assertTrue(states[pinky])

                states, _note, _ready = stabilizer.update(open_hands)
                self.assertFalse(states[pinky])

    def test_pinky_detector_releases_at_a_more_extended_angle(self):
        landmarks = [(0.0, 0.0, 0.0) for _ in range(21)]
        landmarks[17] = (0.0, 0.0, 0.0)
        landmarks[18] = (0.0, 1.0, 0.0)
        landmarks[19] = (0.0, 2.0, 0.0)
        landmarks[20] = (0.5, 2.866, 0.0)
        self.assertFalse(finger_is_pressed(landmarks, "pinky"))
        self.assertTrue(
            finger_is_pressed(landmarks, "pinky", previously_pressed=True, release_angle=155)
        )
        self.assertFalse(
            finger_is_pressed(landmarks, "pinky", previously_pressed=True, release_angle=145)
        )

    def test_left_thumb_uses_palm_relative_position(self):
        landmarks = [(0.0, 0.0, 0.0) for _ in range(21)]
        landmarks[5] = (1.0, 0.5, 0.0)
        landmarks[17] = (-1.0, 0.5, 0.0)
        landmarks[2] = (-0.8, 0.2, 0.0)
        landmarks[3] = (-1.2, 0.5, 0.0)
        landmarks[4] = (-1.6, 0.8, 0.0)
        self.assertFalse(finger_is_pressed(landmarks, "thumb"))

        landmarks[4] = (0.8, 0.6, 0.0)
        self.assertTrue(finger_is_pressed(landmarks, "thumb"))

    def test_all_supported_notes_have_correct_concert_pitch(self):
        expected = {
            "G3": ("F3", 174.614),
            "A3": ("G3", 195.998),
            "B3": ("A3", 220.0),
            "C4": ("Bb3", 233.082),
            "D4": ("C4", 261.626),
            "E4": ("D4", 293.665),
            "F4": ("Eb4", 311.127),
            "G4": ("F4", 349.228),
            "A4": ("G4", 391.995),
            "B4": ("A4", 440.0),
            "C5": ("Bb4", 466.164),
            "D5": ("C5", 523.251),
            "E5": ("D5", 587.330),
            "F5": ("Eb5", 622.254),
            "G5": ("F5", 698.456),
            "A5": ("G5", 783.991),
            "B5": ("A5", 880.0),
            "C6": ("Bb5", 932.328),
        }
        for written, (concert, frequency) in expected.items():
            with self.subTest(note=written):
                self.assertEqual(sounding_note(written), concert)
                self.assertAlmostEqual(note_frequency(written), frequency, places=2)

    def test_audio_renderer_generates_the_transposed_fundamental(self):
        for note in (
            "G3", "A3", "B3", "C4", "D4", "E4", "F4", "G4", "A4", "B4",
            "C5", "D5", "E5", "F5", "G5", "A5", "B5", "C6",
        ):
            with self.subTest(note=note):
                audio = object.__new__(ClarinetAudio)
                audio._np = np
                audio._sample_rate = 44100
                audio._frequency = note_frequency(note)
                audio._retrigger_frames_remaining = 0
                audio._active_frequency = audio._frequency
                audio._phase = 0.0
                audio._gain = 0.18
                output = np.zeros((4410, 1), dtype=np.float32)

                audio._render(output, len(output), None, None)

                spectrum = np.abs(np.fft.rfft(output[:, 0]))
                peak_frequency = np.fft.rfftfreq(len(output), 1 / audio._sample_rate)[spectrum.argmax()]
                self.assertAlmostEqual(peak_frequency, note_frequency(note), delta=5)

    def test_audio_retrigger_inserts_a_mute_before_the_attack(self):
        audio = object.__new__(ClarinetAudio)
        audio._np = np
        audio._sample_rate = 44100
        audio._frequency = note_frequency("C4")
        audio._retrigger_frames_remaining = 0
        audio._active_frequency = audio._frequency
        audio._phase = 0.0
        audio._gain = 0.18

        audio.retrigger()
        self.assertGreater(audio._retrigger_frames_remaining, 0)
        for _ in range(6):
            muted_output = np.zeros((512, 1), dtype=np.float32)
            audio._render(muted_output, len(muted_output), None, None)
        self.assertEqual(audio._gain, 0.0)
        self.assertEqual(audio._retrigger_frames_remaining, 0)
        self.assertEqual(np.max(np.abs(muted_output)), 0.0)

        attack_output = np.zeros((512, 1), dtype=np.float32)
        audio._render(attack_output, len(attack_output), None, None)
        self.assertEqual(audio._gain, 0.18)
        self.assertGreater(np.max(np.abs(attack_output)), 0.0)


if __name__ == "__main__":
    unittest.main()
