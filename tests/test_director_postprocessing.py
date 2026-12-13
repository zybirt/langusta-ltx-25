import copy
import sys
import types
import unittest

sys.modules.setdefault("runpod", types.ModuleType("runpod"))
import handler as h
from custom_nodes.langusta_rife_timing import LangustaRifeTiming, LangustaUpscaleSize, upscale_dimensions


def graph():
    return {
        "724": {"class_type": "LTXDirector", "inputs": {"frame_rate": 24}},
        "148:1": {"class_type": "VAEDecodeTiled", "inputs": {}},
        "148:2": {"class_type": "CreateVideo", "inputs": {
            "images": ["148:1", 0], "fps": ["724", 6], "audio": ["724", 7]}},
    }


class PostprocessingTests(unittest.TestCase):
    def test_opt_in_and_audio_unchanged(self):
        for multiplier in (2, 3, 4):
            with self.subTest(multiplier=multiplier):
                g = graph()
                h._apply_director_postprocessing(g, {"rife": True, "rife_multiplier": multiplier})
                self.assertEqual(g["langusta_rife"]["inputs"]["frames"], ["148:1", 0])
                self.assertEqual(g["langusta_rife"]["inputs"]["multiplier"], multiplier)
                self.assertEqual(g["langusta_rife"]["inputs"]["rife_trt_model"], ["langusta_rife_model", 0])
                self.assertEqual(g["langusta_rife_timing"]["inputs"]["original_images"], ["148:1", 0])
                self.assertEqual(g["langusta_rife_timing"]["inputs"]["fps"], ["724", 6])
                self.assertEqual(g["148:2"]["inputs"], {
                    "images": ["langusta_rife_timing", 0], "fps": ["langusta_rife_timing", 1],
                    "audio": ["724", 7]})
                self.assertEqual(g["724"]["inputs"]["frame_rate"], 24)

    def test_disabled_and_legacy_unchanged(self):
        for job in ({}, {"rife": False, "upscale": False}):
            g = graph()
            before = copy.deepcopy(g)
            self.assertIs(h._apply_director_postprocessing(g, job), g)
            self.assertEqual(g, before)
        g = {"old": {"class_type": "AutoRifeTensorrt", "inputs": {}}}
        before = copy.deepcopy(g)
        h._apply_director_postprocessing(g, {"rife": True})
        self.assertEqual(g, before)

    def test_upscale_only(self):
        g = graph()
        h._apply_director_postprocessing(g, {"upscale": True, "upscale_target": "1080p"})
        self.assertEqual(g["langusta_upscale"]["inputs"]["images"], ["148:1", 0])
        self.assertEqual(g["langusta_upscale_size"], {
            "class_type": "LangustaUpscaleSize",
            "inputs": {"images": ["148:1", 0], "target": "1080p"}})
        self.assertEqual(g["langusta_upscale"]["inputs"]["resize_to"], "custom")
        self.assertEqual(g["langusta_upscale"]["inputs"]["resize_width"], ["langusta_upscale_size", 0])
        self.assertEqual(g["langusta_upscale"]["inputs"]["resize_height"], ["langusta_upscale_size", 1])
        self.assertEqual(g["148:2"]["inputs"]["images"], ["langusta_upscale", 0])
        self.assertEqual(g["148:2"]["inputs"]["fps"], ["724", 6])
        self.assertNotIn("langusta_rife", g)

    def test_combined(self):
        g = graph()
        h._apply_director_postprocessing(g, {"rife": True, "upscale": True})
        self.assertEqual(g["langusta_upscale"]["inputs"]["images"], ["langusta_rife", 0])
        self.assertEqual(g["langusta_rife_timing"]["inputs"]["images"], ["langusta_upscale", 0])

    def test_relative_upscale_unchanged(self):
        for target in ("2x", "3x", "4x"):
            with self.subTest(target=target):
                g = graph()
                h._apply_director_postprocessing(g, {"upscale": True, "upscale_target": target})
                self.assertEqual(g["langusta_upscale"]["inputs"]["resize_to"], target)
                self.assertNotIn("langusta_upscale_size", g)
                self.assertNotIn("resize_width", g["langusta_upscale"]["inputs"])

    def test_fixed_presets_preserve_orientation_and_ratio(self):
        for target, (wide, high) in {
            "1080p": (1920, 1080), "2K": (2560, 1440), "4K": (3840, 2160)
        }.items():
            with self.subTest(target=target):
                self.assertEqual(upscale_dimensions(720, 1280, target), (high, wide))
                self.assertEqual(upscale_dimensions(1280, 720, target), (wide, high))
                self.assertEqual(upscale_dimensions(960, 960, target), (high, high))
        self.assertEqual(upscale_dimensions(768, 1344, "2K"), (1440, 2520))
        self.assertEqual(upscale_dimensions(1344, 768, "2K"), (2520, 1440))
        self.assertEqual(upscale_dimensions(1024, 768, "2K"), (1920, 1440))
        with self.assertRaises(ValueError):
            upscale_dimensions(0, 768, "2K")

    def test_size_node_reads_actual_bhwc_dimensions(self):
        images = types.SimpleNamespace(shape=(17, 1344, 768, 3))
        self.assertEqual(LangustaUpscaleSize().apply(images, "2K"), (1440, 2520))
        g = graph()
        h._apply_director_postprocessing(g, {
            "rife": True, "upscale": True, "upscale_target": "4K"})
        self.assertEqual(g["langusta_upscale_size"]["inputs"], {
            "images": ["148:1", 0], "target": "4K"})
        self.assertEqual(g["langusta_upscale"]["inputs"]["images"], ["langusta_rife", 0])
        self.assertEqual(g["148:2"]["inputs"]["audio"], ["724", 7])
        self.assertEqual(g["148:2"]["inputs"]["fps"], ["langusta_rife_timing", 1])

    def test_invalid_and_changed_graph(self):
        for job in ({"rife": "true"}, {"rife": True, "rife_multiplier": 1},
                    {"rife": True, "rife_multiplier": 2.0},
                    {"upscale": True, "upscale_target": "custom"}):
            with self.subTest(job=job), self.assertRaises(ValueError):
                h._apply_director_postprocessing(graph(), job)
        g = graph()
        g["148:2"]["inputs"]["images"] = ["other", 0]
        with self.assertRaises(ValueError):
            h._apply_director_postprocessing(g, {"rife": True})

    def test_exact_duration_and_last_frame(self):
        import torch
        source = torch.zeros((9, 2, 2, 3))
        for m in (2, 3, 4):
            n = (len(source) - 1) * m + 1
            images = torch.arange(n, dtype=torch.float32).reshape(n, 1, 1, 1).expand(n, 2, 2, 3)
            out, fps = LangustaRifeTiming().apply(images, source, 24.0, m)
            self.assertEqual(fps, 24 * m)
            self.assertEqual(len(out), len(source) * m)
            self.assertEqual(len(out) / fps, len(source) / 24)
            self.assertTrue(torch.equal(out[:n], images))
            self.assertTrue(torch.equal(out[-1], images[-1]))
        with self.assertRaises(ValueError):
            LangustaRifeTiming().apply(source, source, 24, 2)
