import io
import unittest
from contextlib import redirect_stderr

from inference_lab.server import BindOptions, parse_bind_options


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


if __name__ == "__main__":
    unittest.main()
