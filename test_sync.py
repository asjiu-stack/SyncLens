import unittest
from types import SimpleNamespace

from sync import Cue, align_cues, format_srt, parse_srt


class SyncTests(unittest.TestCase):
    def test_round_trip(self):
        cues = [Cue(0.25, 2.5, "Hello there"), Cue(3, 4.125, "Next line\nSecond line")]
        self.assertEqual(parse_srt(format_srt(cues)), cues)

    def test_invalid_times(self):
        with self.assertRaises(ValueError):
            parse_srt("1\n00:00:03,000 --> 00:00:02,000\nHello")

    def test_align_and_review(self):
        cues = [Cue(2, 4, "Hello there"), Cue(5, 6, "Missing words")]
        words = [SimpleNamespace(word="Hello", start=0.5, end=0.9),
                 SimpleNamespace(word="there", start=1.0, end=1.4)]
        corrected, report = align_cues(cues, words)
        self.assertEqual(corrected[0], Cue(0.5, 1.4, "Hello there"))
        self.assertEqual(corrected[1], cues[1])
        self.assertEqual([r["status"] for r in report], ["aligned", "review"])

    def test_bom_and_crlf(self):
        cues = parse_srt("\ufeff1\r\n00:00:01,000 --> 00:00:02,000\r\nHi\r\n")
        self.assertEqual(cues, [Cue(1, 2, "Hi")])


if __name__ == "__main__":
    unittest.main()
