import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

from inference_lab.config import Device, HubCheckpoint, LocalCheckpoint, ModelConfig, Precision
from inference_lab.contracts import Failure, GenerationError, GenerationFinished, TextDelta, Usage
from inference_lab.runtime import ModelLoadError, load_backend


class FakeTensor:
    def __init__(self, values, device="cpu"):
        self.values = values
        self.device = SimpleNamespace(type=device)
        self.shape = (1, len(values))

    def reshape(self, *_):
        return self

    def tolist(self):
        return self.values

    def __getitem__(self, key):
        _, indices = key
        return FakeTensor(self.values[indices])


class FakeTextStreamer:
    """Buffer adjacent tokens before emitting text, as a real tokenizer may do."""

    def __init__(self, tokenizer, skip_prompt, **kwargs):
        self.tokenizer = tokenizer
        self.skip_prompt = skip_prompt
        self.pending = []

    def put(self, tensor):
        if self.skip_prompt:
            self.skip_prompt = False
            return
        self.pending.extend(tensor.tolist())
        text = self.tokenizer.decode(self.pending)
        if text.endswith(" "):
            self.pending = []
            self.on_finalized_text(text)
        else:
            self.on_finalized_text("")

    def end(self):
        self.on_finalized_text(self.tokenizer.decode(self.pending), stream_end=True)


class FakeModel:
    EOS = 99
    TOKENIZER_OUTPUT = {3: "café", 4: " ", 5: "tea ", EOS: ""}

    def __init__(self, tokens=(3, 4, 5, EOS)):
        self.tokens = tokens
        self.device = "cpu"
        self.dtype = "torch.float32"
        self.config = SimpleNamespace(max_position_embeddings=64)
        self.generation_config = SimpleNamespace(
            eos_token_id=[self.EOS], pad_token_id=None, bos_token_id=1,
        )
        self.calls = []
        self.before_token = lambda index: None
        self.done = Event()
        self.evaluating = False

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.evaluating = True
        return self

    def parameters(self):
        yield SimpleNamespace(device=SimpleNamespace(type=self.device), dtype=self.dtype)

    def generate(self, **options):
        self.calls.append(options)
        prompt = options["input_ids"].tolist()
        output = list(prompt)
        streamer = options["streamer"]
        criteria = options["stopping_criteria"]
        budget = options["generation_config"].max_new_tokens
        try:
            streamer.put(FakeTensor(prompt))
            for index, token in enumerate(self.tokens[:budget]):
                self.before_token(index)
                output.append(token)
                streamer.put(FakeTensor([token]))
                if token == self.EOS or criteria[0](FakeTensor(output), None):
                    break
            streamer.end()
            return FakeTensor(output)
        finally:
            self.done.set()


class BackendTests(unittest.TestCase):
    REVISION = "a" * 40

    def setUp(self):
        self.model = FakeModel()
        self.tokenizer = SimpleNamespace(
            model_max_length=10**30,
            encode=Mock(return_value=[1, 6, 7]),
            decode=lambda tokens: "".join(self.model.TOKENIZER_OUTPUT[token] for token in tokens),
        )
        torch = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=Mock(return_value=False))),
            float32="torch.float32",
            float16="torch.float16",
            long="long",
            bool="bool",
            tensor=lambda rows, device, **kwargs: FakeTensor(list(rows[0]), device),
            ones_like=lambda tensor: FakeTensor([1] * len(tensor.tolist())),
            full=lambda shape, value, **kwargs: value,
            inference_mode=nullcontext,
        )
        model_loader = Mock(side_effect=self._load)
        self.transformers = SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=self.tokenizer)),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=model_loader),
            TextStreamer=FakeTextStreamer,
            StoppingCriteria=object,
            StoppingCriteriaList=list,
            GenerationConfig=SimpleNamespace,
        )
        self.hub = Mock()
        self.hub.snapshot_download.return_value = f"/test-cache/snapshots/{self.REVISION}"
        library = {"torch": torch, "transformers": self.transformers, "huggingface_hub": self.hub}
        importer = patch("inference_lab.runtime.import_module", side_effect=library.__getitem__)
        self.addCleanup(importer.stop)
        importer.start()
        self.torch = torch
        self.model_loader = model_loader
        self.config = ModelConfig(
            source=HubCheckpoint("test/model", "release"), device=Device.CPU,
        )

    def _load(self, source, dtype, **_):
        self.model.dtype = dtype
        return self.model

    def load(self, config=None):
        backend = load_backend(config or self.config)
        self.addCleanup(backend.close)
        return backend

    def assert_failure(self, reason, call, *args):
        with self.assertRaises(GenerationError) as error:
            call(*args)
        self.assertEqual(error.exception.failure, reason)
        self.assertEqual(str(error.exception), reason.value)

    def test_hub_load_uses_one_snapshot_and_safe_artifacts(self):
        backend = self.load()
        call = self.hub.snapshot_download.call_args
        self.assertEqual(call.kwargs["repo_id"], "test/model")
        self.assertEqual(call.kwargs["revision"], "release")
        self.assertIn("*.safetensors", call.kwargs["allow_patterns"])
        checkpoint = self.hub.snapshot_download.return_value
        self.model_loader.assert_called_once_with(
            checkpoint, trust_remote_code=False, local_files_only=True,
            use_safetensors=True, dtype="torch.float32",
        )
        self.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            checkpoint, trust_remote_code=False, local_files_only=True,
        )
        self.assertTrue(self.model.evaluating)
        self.assertEqual(backend.model_info.revision, self.REVISION)
        self.assertEqual(backend.model_info.alias, "test/model")
        self.assertEqual(backend.model_info.context_window, 64)

    def test_local_load_omits_path_from_info_and_combines_context_limits(self):
        self.tokenizer.model_max_length = 32
        with TemporaryDirectory() as directory:
            backend = self.load(ModelConfig(
                LocalCheckpoint(Path(directory)), Device.CPU, max_context_tokens=40,
            ))
        self.hub.snapshot_download.assert_not_called()
        self.assertIsNone(backend.model_info.revision)
        self.assertEqual(backend.model_info.alias, "local-model")
        self.assertEqual(backend.model_info.context_window, 32)

    def test_unavailable_mps_fails_before_snapshot_resolution(self):
        with self.assertRaisesRegex(ModelLoadError, "MPS is unavailable"):
            self.load(ModelConfig(self.config.source, Device.MPS))
        self.hub.snapshot_download.assert_not_called()

    def test_effective_device_precision_alias_and_context_cap(self):
        self.torch.backends.mps.is_available.return_value = True
        backend = self.load(ModelConfig(
            self.config.source, Device.MPS, alias="another-alias",
            precision=Precision.AUTO, max_context_tokens=16,
        ))
        self.assertEqual(backend.model_info.device, "mps")
        self.assertEqual(backend.model_info.precision, "float16")
        self.assertEqual(backend.model_info.alias, "another-alias")
        self.assertEqual(backend.model_info.context_window, 16)

    def test_context_requires_credible_model_or_tokenizer_metadata(self):
        self.model.config.max_position_embeddings = None
        with self.assertRaisesRegex(ModelLoadError, "context window"):
            self.load()

    def test_load_errors_omit_sensitive_library_error(self):
        self.model_loader.side_effect = RuntimeError("/private/path secret-token")
        with self.assertRaises(ModelLoadError) as error:
            self.load()
        self.assertNotIn("secret-token", str(error.exception))

    def test_prepare_and_generation_preserve_counts_and_greedy_policy(self):
        backend = self.load()
        prompt = backend.prepare("raw prompt")
        self.tokenizer.encode.assert_called_once_with(
            "raw prompt", add_special_tokens=True, truncation=False, padding=False,
        )
        self.assertEqual(prompt.token_ids, (1, 6, 7))
        events = list(backend.generate(prompt, 4, Event()))
        self.assertEqual(events, [
            TextDelta("", 1), TextDelta("café ", 2), TextDelta("tea ", 3),
            TextDelta("", 4), GenerationFinished("stop", Usage(3, 4)),
        ])
        options = self.model.calls[0]
        self.assertEqual(options["attention_mask"].tolist(), [1, 1, 1])
        self.assertFalse(options["generation_config"].do_sample)
        self.assertEqual(options["generation_config"].pad_token_id, self.model.EOS)
        self.assertEqual(events[-1].usage.total_tokens, 7)

    def test_flushes_buffered_unicode_without_increasing_usage(self):
        backend = self.load()
        events = list(backend.generate(backend.prepare("raw prompt"), 1, Event()))
        self.assertEqual(events, [
            TextDelta("", 1), TextDelta("café", 1), GenerationFinished("length", Usage(3, 1)),
        ])

    def test_content_is_available_before_generation_finishes(self):
        blocked = Event()
        release = Event()

        def wait_before_third_token(index):
            if index == 2:
                blocked.set()
                release.wait(2)

        self.model.before_token = wait_before_third_token
        backend = self.load()
        stream = backend.generate(backend.prepare("raw prompt"), 4, Event())
        try:
            self.assertEqual(next(stream), TextDelta("", 1))
            self.assertEqual(next(stream), TextDelta("café ", 2))
            self.assertTrue(blocked.wait(2))
            self.assertFalse(self.model.done.is_set())
        finally:
            release.set()
            stream.close()

    def test_cancel_before_generation_and_reject_invalid_budget(self):
        backend = self.load()
        prompt = backend.prepare("raw prompt")
        cancelled = Event()
        cancelled.set()
        self.assert_failure(Failure.CANCELLED, list, backend.generate(prompt, 4, cancelled))
        self.assert_failure(Failure.TOKEN_LIMIT, list, backend.generate(prompt, 62, Event()))
        self.assertFalse(self.model.calls)

    def test_abandoning_full_handoff_joins_producer_and_allows_reuse(self):
        self.model.tokens = [5] * 24
        attempting_write = Event()
        self.model.before_token = lambda index: attempting_write.set() if index == 9 else None
        backend = self.load()
        stream = backend.generate(backend.prepare("raw prompt"), 24, Event())
        try:
            self.assertEqual(next(stream), TextDelta("tea ", 1))
            self.assertTrue(attempting_write.wait(2))
        finally:
            released = Thread(target=stream.close, daemon=True)
            released.start()
            released.join(2)
        self.assertFalse(released.is_alive())
        self.assertTrue(self.model.done.is_set())
        second_run = list(backend.generate(backend.prepare("again"), 1, Event()))
        self.assertEqual(second_run[-1], GenerationFinished("length", Usage(3, 1)))

    def test_external_cancellation_while_streaming_has_no_finish(self):
        backend = self.load()
        cancelled = Event()
        stream = backend.generate(backend.prepare("raw prompt"), 4, cancelled)
        next(stream)
        cancelled.set()
        self.assert_failure(Failure.CANCELLED, next, stream)
        self.assertTrue(self.model.done.is_set())

    def test_producer_error_before_or_after_content_is_sanitized(self):
        for failed_index in (0, 2):
            with self.subTest(failed_index=failed_index):
                def fail(index):
                    if index == failed_index:
                        raise RuntimeError("private checkpoint message")

                self.model.before_token = fail
                backend = self.load()
                stream = backend.generate(backend.prepare("raw prompt"), 4, Event())
                for _ in range(failed_index):
                    self.assertIsInstance(next(stream), TextDelta)
                self.assert_failure(Failure.BACKEND, next, stream)
                self.assertTrue(self.model.done.is_set())

    def test_model_is_released_before_success_event_is_consumed(self):
        backend = self.load()
        prompt = backend.prepare("raw prompt")
        first = backend.generate(prompt, 1, Event())
        self.addCleanup(first.close)
        for event in first:
            if isinstance(event, GenerationFinished):
                break
        second = list(backend.generate(prompt, 1, Event()))
        self.assertIsInstance(second[-1], GenerationFinished)

    def test_close_is_repeatable_and_prevents_more_work(self):
        backend = self.load()
        prompt = backend.prepare("raw prompt")
        backend.close()
        backend.close()
        self.assert_failure(Failure.NOT_READY, backend.prepare, "raw prompt")
        self.assert_failure(Failure.NOT_READY, list, backend.generate(prompt, 1, Event()))
