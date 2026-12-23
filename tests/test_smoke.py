import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fake_backend import FakeBackend
from inference_lab.config import Device
from inference_lab.runtime import ModelLoadError
from inference_lab.smoke import main


class ProfileSmokeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.profile = Path(directory.name) / "model.toml"
        self.profile.write_text('[model]\nid = "example/model"\ndevice = "mps"\n')

    def test_json_output_has_token_usage_and_effective_model_info(self):
        backend = FakeBackend()
        output = StringIO()
        with (
            patch("inference_lab.smoke.load_backend", return_value=backend) as loader,
            patch("inference_lab.smoke.version", return_value="test"),
            redirect_stdout(output),
        ):
            code = main([str(self.profile), "--device", "cpu", "--prompt", "Say hi", "--json"])

        self.assertEqual(code, 0)
        self.assertIs(loader.call_args.args[0].device, Device.CPU)
        self.assertTrue(backend.closed)
        contents = json.loads(output.getvalue())
        self.assertEqual(contents["text"], "Hello world")
        self.assertEqual(contents["model"]["alias"], "local-model")
        self.assertEqual(contents["usage"], {
            "prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8,
        })

    def test_startup_failure_returns_an_actionable_error(self):
        error = StringIO()
        with (
            patch("inference_lab.smoke.load_backend", side_effect=ModelLoadError("Use CPU.")),
            redirect_stderr(error),
        ):
            code = main([str(self.profile)])

        self.assertEqual(code, 1)
        self.assertIn("Use CPU.", error.getvalue())
