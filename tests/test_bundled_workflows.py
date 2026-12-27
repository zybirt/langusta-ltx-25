import asyncio
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.modules.setdefault("runpod", types.ModuleType("runpod"))
import handler as h


BUNDLE = pathlib.Path(__file__).resolve().parents[1] / "pinned_workflows"


class BundledWorkflowTests(unittest.TestCase):
    def test_all_templates_validate_without_network(self):
        with patch.object(h, "WORKFLOWS_DIR", BUNDLE), patch(
            "urllib.request.urlopen", side_effect=AssertionError("unexpected network")
        ):
            h._verify_workflows()
            for name in h.WORKFLOW_HASHES:
                graph = h._load_workflow(name)
                self.assertTrue(graph)
                self.assertTrue(all(isinstance(n.get("inputs"), dict)
                                    and n.get("class_type") for n in graph.values()))
                self.assertEqual(graph, h._load_workflow(name[:-5]))

    def test_director_audio_and_postprocessing_topology(self):
        with patch.object(h, "WORKFLOWS_DIR", BUNDLE):
            graph = h._load_workflow("LTX25-Director.json")
        for node_id, expected in {
            "724": "LTXDirector",
            "147:18": "LTXVConcatAVLatent",
            "148:2": "CreateVideo",
            "148:1": "VAEDecodeTiled",
        }.items():
            self.assertEqual(graph[node_id]["class_type"], expected)
        self.assertIn("audio", graph["148:2"]["inputs"])

    def test_production_audio_loop_nag_rife_request(self):
        image = "https://langusta.app/media/cover/test.png"
        job = {
            "workflow": "LTX25-Director.json", "job_name": "regression",
            "images": [image], "last_frame": image, "loop": True,
            "prompt": "The receptionist speaks.", "negative_prompt": "camera movement",
            "seconds": 3.375, "image_size": "864x1536", "fps": 24,
            "rife": True, "rife_multiplier": 2, "enhance": False,
            "params": {"148:1:temporal_size": 128, "148:1:temporal_overlap": 16},
        }
        audio = {"start": 12, "length": 48, "audioFile": "speech.wav"}
        with patch.object(h, "WORKFLOWS_DIR", BUNDLE), patch.object(
            h, "_media_bytes", return_value=b"test-image"
        ), patch.object(h, "_upload", side_effect=lambda name, data: name):
            graph = h._load_workflow(job["workflow"])
            graph = h._patch(graph, job)
            graph = h._build_director_timeline(graph, job, audio)
            graph = h._apply_node_params(graph, job["params"])
            graph = h._apply_director_negative(graph, job)
            graph = h._apply_director_postprocessing(graph, job)
            graph = h._strip_prompt_enhancers(graph, job)
        director = graph["724"]["inputs"]
        timeline = json.loads(director["timeline_data"])
        self.assertEqual(director["duration_frames"], 81)
        self.assertTrue(timeline["segments"][-1]["isEndFrame"])
        self.assertEqual(graph["147:18"]["inputs"]["audio_latent"], ["724", 3])
        self.assertEqual(graph["148:2"]["inputs"]["audio"], ["724", 7])
        self.assertEqual(graph["148:2"]["inputs"]["fps"], ["langusta_rife_timing", 1])
        self.assertEqual(graph["148:1"]["inputs"]["temporal_size"], 128)
        self.assertEqual(graph["148:1"]["inputs"]["temporal_overlap"], 16)
        self.assertFalse(director["enhance"])
        self.assertNotIn("enhancer_model", director)
        self.assertEqual(director["model"], ["langusta_video_nag", 0])

    def test_unknown_and_path_traversal_rejected(self):
        with patch.object(h, "WORKFLOWS_DIR", BUNDLE):
            for name in ("", "unknown", "../LTX25-Director.json", "/tmp/file.json"):
                with self.subTest(name=name), self.assertRaisesRegex(
                    RuntimeError, "workflow template not found"
                ):
                    h._load_workflow(name)

    def test_missing_and_modified_templates_fail_closed(self):
        name = "LTX25-Director.json"
        with tempfile.TemporaryDirectory() as root:
            with patch.object(h, "WORKFLOWS_DIR", pathlib.Path(root)):
                with self.assertRaisesRegex(RuntimeError, "Bundled workflow missing"):
                    h._load_workflow(name)
                (pathlib.Path(root) / name).write_bytes((BUNDLE / name).read_bytes() + b"\n")
                with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                    h._load_workflow(name)

    def test_health_reports_bundle_revision(self):
        with patch.object(h, "WORKFLOWS_DIR", BUNDLE), patch(
            "urllib.request.urlopen", side_effect=AssertionError("unexpected network")
        ):
            health = asyncio.run(h.handler({"input": {"action": "health"}}))
        self.assertEqual(health["workflow_source"], "bundled")
        self.assertEqual(health["workflow_revision"], h.WORKFLOW_REVISION)
        self.assertEqual(health["workflows"], sorted(h.WORKFLOW_HASHES))


if __name__ == "__main__":
    unittest.main()
