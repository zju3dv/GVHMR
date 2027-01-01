import tempfile
import unittest
from pathlib import Path

from hmr4d.utils.demo_cache import demo_output_dir


class DemoCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.video = Path(tmp.name) / "trial.mp4"
        self.video.write_bytes(b"first")
        self.output = Path(tmp.name) / "outputs" / "trial"

    def folder(self, static=False, dpvo=False, focal=None):
        return demo_output_dir(self.output, self.video, static, dpvo, focal)

    def test_same_name_and_size(self):
        self.assertEqual(self.folder(), self.output)
        self.video.write_bytes(b"other")
        other = self.folder()
        self.assertNotEqual(other, self.output)
        self.assertEqual(self.folder(), other)
        self.video.write_bytes(b"first")
        self.assertEqual(self.folder(), self.output)

    def test_camera_options(self):
        dirs = {self.folder(), self.folder(static=True), self.folder(dpvo=True), self.folder(focal=35)}
        self.assertEqual(len(dirs), 4)
        self.assertEqual(self.folder(focal=35.0), self.folder(focal=35))
        self.assertEqual(self.folder(static=True), self.folder(static=True, dpvo=True))

    def test_unmarked_outputs_are_preserved(self):
        self.output.mkdir(parents=True)
        old = self.output / "hmr4d_results.pt"
        old.write_bytes(b"legacy")
        new = self.folder()
        self.assertNotEqual(new, self.output)
        self.assertEqual(self.folder(), new)
        self.assertEqual(old.read_bytes(), b"legacy")
