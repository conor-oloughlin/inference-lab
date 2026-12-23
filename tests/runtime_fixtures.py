"""Deterministic stand-ins for the PyTorch and Transformers runtime."""

from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from inference_lab.config import Device, HubCheckpoint, ModelConfig
from inference_lab.contracts import GenerationError
from inference_lab.runtime import load_backend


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


class RuntimeFixture:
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
        importer = patch("inference_lab.runtime.loading.import_module", side_effect=library.__getitem__)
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
