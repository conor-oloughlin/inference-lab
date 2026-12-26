"""Opt-in, download-free cache checks with tiny deterministically initialized models.

Run with PYTHONPATH=src python tests/cache_parity.py after installing the runtime.
"""

import unittest

import torch
import transformers

from inference_lab.contracts import ModelInfo, PreparedPrompt
from inference_lab.runtime.step_backend import TorchStepBackend


class IdTokenizer:
    """Make token IDs observable without using a tokenizer checkpoint."""

    def decode(self, ids, **kwargs):
        return "".join(f"{token} " for token in ids)


class CacheParityTests(unittest.TestCase):
    @torch.inference_mode()
    def check_model(self, config_type, model_type):
        torch.manual_seed(42)
        config = config_type(
            vocab_size=128, hidden_size=48, num_hidden_layers=2, num_attention_heads=6,
            num_key_value_heads=2, intermediate_size=96, max_position_embeddings=32,
            eos_token_id=None, pad_token_id=0, attn_implementation="sdpa",
        )
        model = model_type(config).eval()
        info = ModelInfo("tiny", None, "cpu", "float32", 32)
        engine = TorchStepBackend(torch, transformers, model, IdTokenizer(), info, 4)
        self.addCleanup(engine.close)
        storage = engine._cache.storage
        self.assertEqual(engine.cache_bytes, 2 * 2 * 4 * 32 * 2 * 8 * 4)
        histories = {}

        def start(slot, ids):
            histories[slot] = list(ids)
            engine.start(slot, PreparedPrompt(tuple(ids)), 8)

        def check(slots, predictions):
            for slot, prediction in zip(slots, predictions, strict=True):
                ids = histories[slot]
                uncached = model(input_ids=torch.tensor([ids]), use_cache=False)
                expected = uncached.logits[0, -1].argmax().item()
                self.assertEqual(prediction.text, f"{expected} ")
                ids.append(expected)
            self.assertIs(storage, engine._cache.storage)

        start(0, range(1, 13))
        start(2, [26, 6, 9])
        self.assertEqual(engine.prefill([(0, 5), (2, 1)]), [None, None])
        check([2, 0], engine.prefill([(2, 2), (0, 7)]))
        check([0], engine.decode([0]))
        check([2, 0], engine.decode([2, 0]))
        # Recycle a long slot as a short one while its neighbour is live.
        engine.release(0)
        start(0, [101])
        check([0], engine.prefill([(0, 1)]))
        start(1, [7, 11, 4, 96, 9])
        check([1], engine.prefill([(1, 5)]))
        for _ in range(5):
            check([0, 1, 2], engine.decode([0, 1, 2]))
        for slot in histories:
            engine.release(slot)
        self.assertEqual(engine._cache.lengths, [0] * 4)

    def test_llama(self):
        self.check_model(transformers.LlamaConfig, transformers.LlamaForCausalLM)

    def test_qwen2(self):
        self.check_model(transformers.Qwen2Config, transformers.Qwen2ForCausalLM)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
