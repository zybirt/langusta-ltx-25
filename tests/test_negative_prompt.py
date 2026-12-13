import copy
import sys
import types
import unittest

sys.modules.setdefault("runpod", types.ModuleType("runpod"))
import handler as h


def graph():
    return {
        "m": {"class_type": "UNETLoader", "inputs": {}},
        "c": {"class_type": "CLIPLoader", "inputs": {}},
        "724": {"class_type": "LTXDirector", "inputs": {"model": ["m", 0], "clip": ["c", 0]}},
        "146:28": {"class_type": "CFGGuider", "inputs": {"cfg": 1}},
        "147:17": {"class_type": "CFGGuider", "inputs": {"cfg": 1}},
    }


class NegativeTests(unittest.TestCase):
    def test_opt_in_and_video_only(self):
        g = graph()
        h._apply_director_negative(g, {"negative_prompt": "subtitles, captions"})
        self.assertEqual(g["724"]["inputs"]["model"], ["langusta_video_nag", 0])
        self.assertEqual(g["langusta_negative_text"]["inputs"], {
            "clip": ["c", 0], "text": "subtitles, captions"})
        n = g["langusta_video_nag"]
        self.assertEqual(n["class_type"], "LTX2_NAG")
        self.assertEqual(n["inputs"]["model"], ["m", 0])
        self.assertEqual(n["inputs"]["nag_cond_video"], ["langusta_negative_text", 0])
        self.assertNotIn("nag_cond_audio", n["inputs"])
        self.assertEqual(n["inputs"]["nag_scale"], 5.0)
        self.assertEqual(g["146:28"]["inputs"]["cfg"], 1)
        self.assertEqual(g["147:17"]["inputs"]["cfg"], 1)

    def test_disabled_is_unchanged(self):
        g = graph()
        original = copy.deepcopy(g)
        self.assertIs(h._apply_director_negative(g, {}), g)
        self.assertEqual(g, original)

    def test_invalid_inputs(self):
        for j in [{"negative_prompt": 1}, {"negative_prompt": "text", "nag_scale": 21},
                  {"negative_prompt": "text", "nag_alpha": float("nan")}]:
            with self.subTest(job=j), self.assertRaises(ValueError):
                h._apply_director_negative(graph(), j)
        with self.assertRaises(ValueError):
            h._apply_director_negative({}, {"negative_prompt": "text"})

    def test_reject_cfg_change(self):
        g = graph()
        g["147:17"]["inputs"]["cfg"] = 2
        with self.assertRaises(ValueError):
            h._apply_director_negative(g, {"negative_prompt": "text"})
