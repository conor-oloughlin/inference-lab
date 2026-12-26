import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from inference_lab.config import Device
from inference_lab.scheduler import SchedulerLimits
from inference_lab.server import BindOptions, ServerOptions, parse_bind_options, parse_server_options


class BindOptionsTests(unittest.TestCase):
    def test_defaults_to_localhost_on_the_documented_port(self):
        self.assertEqual(parse_bind_options([]), BindOptions("127.0.0.1", 8000))

    def test_accepts_explicit_bind_overrides(self):
        self.assertEqual(
            parse_bind_options(["--host", "::1", "--port", "9000"]),
            BindOptions("::1", 9000),
        )

    def test_rejects_invalid_ports_during_argument_parsing(self):
        for port in ("0", "-1", "65536", "words"):
            with self.subTest(port=port), redirect_stderr(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as error:
                    parse_bind_options(["--port", port])
                self.assertEqual(error.exception.code, 2)
                self.assertIn("port", output.getvalue())

    def test_rejects_empty_or_invalid_hosts(self):
        for host in ("", "host name"):
            with self.subTest(host=host), redirect_stderr(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as error:
                    parse_bind_options(["--host", host])
                self.assertEqual(error.exception.code, 2)
                self.assertIn("Host", output.getvalue())


class ServerOptionsTests(unittest.TestCase):
    def test_defaults_preserve_probe_only_mode(self):
        self.assertEqual(
            parse_server_options([]),
            ServerOptions(BindOptions("127.0.0.1", 8000), None, SchedulerLimits(8, 2048, 256)),
        )

    def test_accepts_a_model_profile_and_explicit_limits(self):
        self.assertEqual(
            parse_server_options([
                "--model-config", "model.toml", "--queue-capacity", "0",
                "--max-prompt-tokens", "128", "--max-output-tokens", "32",
            ]),
            ServerOptions(BindOptions(), Path("model.toml"), SchedulerLimits(0, 128, 32)),
        )

    def test_scheduler_selection_and_limits(self):
        defaults = parse_server_options([])
        self.assertEqual(defaults.policy.mode, "serial")
        self.assertEqual(defaults.policy.capacity, 1)
        chosen = parse_server_options(["--scheduler", "continuous", "--max-batch-size", "3",
                                       "--prefill-chunk-tokens", "64", "--batch-window-ms", "0.5"])
        self.assertEqual(chosen.policy.capacity, 3)
        self.assertEqual(chosen.policy.prefill_chunk_tokens, 64)
        self.assertEqual(chosen.policy.batch_window_ms, 0.5)

    def test_rejects_invalid_limits(self):
        for flag, value in (
            ("--scheduler", "other"), ("--batch-window-ms", "nan"), ("--batch-window-ms", "-1"),
            ("--max-batch-size", "0"), ("--prefill-chunk-tokens", "0"), ("--max-request-bytes", "0"),
            ("--queue-capacity", "-1"), ("--max-prompt-tokens", "0"),
            ("--max-output-tokens", "0"), ("--max-output-tokens", "1.5"),
        ):
            with self.subTest(flag=flag, value=value), redirect_stderr(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as error:
                    parse_server_options([flag, value])
                self.assertEqual(error.exception.code, 2)
                self.assertIn(flag, output.getvalue())

    def test_accepts_a_device_override_with_a_profile(self):
        options = parse_server_options(["--model-config", "model.toml", "--device", "cpu"])
        self.assertEqual(options.device, Device.CPU)

    def test_rejects_a_device_without_a_profile(self):
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit):
            parse_server_options(["--device", "cpu"])
        self.assertIn("--device requires --model-config", output.getvalue())


if __name__ == "__main__":
    unittest.main()
