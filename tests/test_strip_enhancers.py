import copy
import sys
import types
import unittest

sys.modules.setdefault("runpod", types.ModuleType("runpod"))
import handler as h


class StripEnhancerTests(unittest.TestCase):
    def test_qwen_passthrough_preserves_all_text_consumers(self):
        for node_id in ("398:423", "129:232", "future:node"):
            with self.subTest(node_id=node_id):
                prompt_text = 'Both characters listen.\nNo speech. "Thank you."'
                graph = {
                    node_id: {"class_type": "QwenVL_Unified", "inputs": {
                        "prompt": prompt_text, "model_name": "GGUF: missing.gguf",
                        "passthrough": False, "image": ["image", 0]}},
                    "encode": {"class_type": "CLIPTextEncode", "inputs": {
                        "text": [node_id, 0], "clip": ["clip", 0]}},
                    "show": {"class_type": "PixaromaShowText", "inputs": {
                        "source": [node_id, 0], "text": ""}},
                    "concat": {"class_type": "StringConcatenate", "inputs": {
                        "string_a": "", "string_b": [node_id, 0]}},
                    "image": {"class_type": "LoadImage", "inputs": {"image": "input.png"}},
                }
                original = copy.deepcopy(graph)
                self.assertIs(h._strip_prompt_enhancers(graph, {"enhance": False}), graph)
                self.assertEqual(graph[node_id], {
                    "class_type": "PrimitiveStringMultiline", "inputs": {"value": prompt_text}})
                for consumer in ("encode", "show", "concat", "image"):
                    self.assertEqual(graph[consumer], original[consumer])
                self.assertIs(h._strip_prompt_enhancers(graph, {}), graph)

    def test_director_preserves_timeline_lipsync_and_model_links(self):
        graph = {
            "724": {"class_type": "LTXDirector", "inputs": {
                "enhance": True, "enhancer_model": "missing", "enhancer_preset": "missing",
                "model": ["m", 0], "clip": ["c", 0], "audio_vae": ["a", 0],
                "timeline_data": '{"audioSegments":[{"start":12}]}',
                "use_custom_audio": True, "guide_strength": "1.0,1.0",
                "frame_rate": 24, "duration_frames": 121}},
            "148:2": {"class_type": "CreateVideo", "inputs": {"audio": ["724", 7]}},
        }
        original = copy.deepcopy(graph)
        h._strip_prompt_enhancers(graph, {})
        expected = original["724"]["inputs"]
        expected["enhance"] = False
        del expected["enhancer_model"]
        del expected["enhancer_preset"]
        self.assertEqual(graph["724"]["inputs"], expected)
        self.assertEqual(graph["148:2"], original["148:2"])

    def test_manual_params_cannot_restore_enhancer(self):
        graph = {"724": {"class_type": "LTXDirector", "inputs": {}}}
        h._apply_node_params(graph, {"724:enhance": True, "724:enhancer_model": "missing"})
        h._strip_prompt_enhancers(graph, {"enhance": False})
        self.assertEqual(graph["724"]["inputs"], {"enhance": False})

    def test_no_enhancer_is_unchanged(self):
        graph = {"loader": {"class_type": "UNETLoader", "inputs": {"unet_name": "ltx"}}}
        original = copy.deepcopy(graph)
        h._strip_prompt_enhancers(graph, {})
        self.assertEqual(graph, original)

    def test_explicit_enhancement_request_fails(self):
        with self.assertRaisesRegex(ValueError, "disabled on Langusta"):
            h._strip_prompt_enhancers({}, {"enhance": True})

    def test_unexpected_output_fails_rather_than_corrupting_graph(self):
        graph = {
            "q": {"class_type": "QwenVL_Unified", "inputs": {"prompt": "hello"}},
            "c": {"class_type": "Unknown", "inputs": {"source": ["q", 1]}},
        }
        with self.assertRaisesRegex(ValueError, "Unsupported QwenVL output"):
            h._strip_prompt_enhancers(graph, {})

    def test_nonliteral_prompt_fails_clearly(self):
        graph = {"q": {"class_type": "QwenVL_Unified", "inputs": {"prompt": ["text", 0]}}}
        with self.assertRaisesRegex(ValueError, "Expected a string prompt"):
            h._strip_prompt_enhancers(graph, {})


if __name__ == "__main__":
    unittest.main()
