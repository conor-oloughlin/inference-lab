import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from inference_lab.config import Device, LocalCheckpoint, ModelConfig, Precision
from inference_lab.runtime import ModelLoadError

from runtime_fixtures import RuntimeFixture


class RuntimeLoadingTests(RuntimeFixture, unittest.TestCase):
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

    def test_batch_loader_rejects_an_unsupported_architecture(self):
        from inference_lab.runtime import load_step_backend
        self.model.config.model_type = "unsupported"
        with self.assertRaisesRegex(ModelLoadError, "full-attention"):
            load_step_backend(self.config, 4)

    def test_context_requires_credible_model_or_tokenizer_metadata(self):
        self.model.config.max_position_embeddings = None
        with self.assertRaisesRegex(ModelLoadError, "context window"):
            self.load()

    def test_load_errors_omit_sensitive_library_error(self):
        self.model_loader.side_effect = RuntimeError("/private/path secret-token")
        with self.assertRaises(ModelLoadError) as error:
            self.load()
        self.assertNotIn("secret-token", str(error.exception))
