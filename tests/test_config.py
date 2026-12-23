import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from inference_lab.config import (
    ConfigError, Device, HubCheckpoint, LocalCheckpoint, Precision, load_config,
)


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.profile = Path(directory.name) / "model.toml"

    def load_model(self, table):
        self.profile.write_text(f"[model]\n{table}", encoding="utf-8")
        return load_config(self.profile)

    def test_remote_checkpoint_with_revision_and_mps(self):
        config = self.load_model(
            'id = "example/causal-model"\nrevision = "release-v1"\ndevice = "mps"'
        )

        self.assertEqual(config.source, HubCheckpoint("example/causal-model", "release-v1"))
        self.assertEqual(config.device, "mps")
        self.assertIs(config.trust_remote_code, False)

    def test_remote_revision_is_optional(self):
        config = self.load_model('id = "example/causal-model"\ndevice = "cpu"')
        self.assertEqual(config.source, HubCheckpoint("example/causal-model"))

    def test_relative_local_checkpoint_uses_profile_directory(self):
        config = self.load_model('path = "checkpoints/local model"\ndevice = "cpu"')
        self.assertEqual(
            config.source, LocalCheckpoint(self.profile.parent / "checkpoints/local model")
        )
        self.assertEqual(config.device, "cpu")

    def test_absolute_local_checkpoint_stays_absolute(self):
        checkpoint = self.profile.parent / "local-model"
        config = self.load_model(f"path = '{checkpoint}'\ndevice = 'cpu'")
        self.assertEqual(config.source, LocalCheckpoint(checkpoint))

    def test_both_source_fields_are_rejected(self):
        with self.assertRaisesRegex(ConfigError, r"exactly one of model\.id or model\.path"):
            self.load_model('id = "example/model"\npath = "local-model"\ndevice = "cpu"')

    def test_missing_source_field_is_rejected(self):
        with self.assertRaisesRegex(ConfigError, r"exactly one of model\.id or model\.path"):
            self.load_model('device = "cpu"')

    def test_revision_is_only_valid_for_remote_checkpoints(self):
        with self.assertRaisesRegex(ConfigError, r"Remove model\.revision"):
            self.load_model('path = "checkpoint"\nrevision = "main"\ndevice = "cpu"')

    def test_missing_and_invalid_devices_are_rejected(self):
        for setting in ("", 'device = "cuda"', 'device = "auto"', "device = 7"):
            with self.subTest(setting=setting):
                with self.assertRaisesRegex(ConfigError, r"model\.device"):
                    self.load_model(f'id = "example/model"\n{setting}')

    def test_empty_or_non_text_source_and_revision_values_are_rejected(self):
        for table, field in (
            ('id = " "', "id"),
            ("path = 123", "path"),
            ('path = ""', "path"),
            ('id = "example/model"\nrevision = ""', "revision"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ConfigError, rf"model\.{field}"):
                    self.load_model(f'{table}\ndevice = "cpu"')

    def test_paths_and_urls_are_rejected_as_remote_ids(self):
        for model_id in ("../model", "/model", "https://huggingface.co/example/model"):
            with self.subTest(model_id=model_id):
                with self.assertRaisesRegex(ConfigError, r"model\.id"):
                    self.load_model(f'id = "{model_id}"\ndevice = "cpu"')

    def test_repository_supplied_code_cannot_be_enabled(self):
        for value in ("true", "0", '"false"'):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ConfigError, r"model\.trust_remote_code"):
                    self.load_model(
                        'id = "example/model"\ndevice = "cpu"\n'
                        f"trust_remote_code = {value}"
                    )

    def test_explicit_false_is_allowed(self):
        config = self.load_model(
            'id = "example/model"\ndevice = "cpu"\ntrust_remote_code = false'
        )
        self.assertIs(config.trust_remote_code, False)

    def test_unknown_setting_names_the_field(self):
        with self.assertRaisesRegex(ConfigError, r"Unknown setting\(s\): model\.deivce"):
            self.load_model('id = "example/model"\ndeivce = "cpu"')

    def test_missing_model_table(self):
        self.profile.touch()
        with self.assertRaisesRegex(ConfigError, r"Add a \[model\] table"):
            load_config(self.profile)

    def test_file_errors_include_the_profile_path(self):
        for content in (None, b"[model\n", b"\xff"):
            if content is not None:
                self.profile.write_bytes(content)
            with self.subTest(content=content):
                with self.assertRaises(ConfigError) as error:
                    load_config(self.profile)
                self.assertIn(str(self.profile), str(error.exception))

    def test_profiles_without_optional_fields_keep_defaults(self):
        hub = self.load_model('id = "example/model"\ndevice = "cpu"')
        self.assertEqual(hub.public_alias, "example/model")
        self.assertIs(hub.device, Device.CPU)
        self.assertIs(hub.precision, Precision.AUTO)
        self.assertIsNone(hub.max_context_tokens)
        local = self.load_model('path = "private-model-name"\ndevice = "cpu"')
        self.assertEqual(local.public_alias, "local-model")

    def test_extended_settings_are_typed(self):
        config = self.load_model(
            'id = "example/model"\ndevice = "mps"\nalias = "sandbox-model"\n'
            'precision = "float16"\nmax_context_tokens = 128'
        )
        self.assertEqual(config.public_alias, "sandbox-model")
        self.assertIs(config.precision, Precision.FLOAT16)
        self.assertEqual(config.max_context_tokens, 128)

    def test_invalid_optional_settings_name_the_field(self):
        for setting, field in (
            ('alias = "  "', "alias"),
            ('alias = " x "', "alias"),
            ('precision = "float64"', "precision"),
            ('precision = "float16"', "precision"),
            ("max_context_tokens = true", "max_context_tokens"),
            ("max_context_tokens = 0", "max_context_tokens"),
        ):
            with self.subTest(setting=setting):
                with self.assertRaisesRegex(ConfigError, rf"model\.{field}"):
                    self.load_model(f'id = "example/model"\ndevice = "cpu"\n{setting}')

    def test_checked_in_example_profile(self):
        example = Path(__file__).resolve().parents[1] / "configs" / "model.example.toml"
        config = load_config(example)
        self.assertIsInstance(config.source, HubCheckpoint)
        self.assertEqual(config.device, "cpu")
        self.assertIs(config.trust_remote_code, False)


if __name__ == "__main__":
    unittest.main()
