import json
import unittest
from pathlib import Path
from threading import Event

from fake_backend import FakeBackend
from inference_lab.contracts import (
    Failure,
    GenerationError,
    GenerationFinished,
    TextDelta,
    Usage,
)


FIXTURES = Path(__file__).parent / "fixtures" / "http"


def read_json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def read_events(name: str) -> list:
    body = (FIXTURES / name).read_text(encoding="utf-8")
    events = []
    for frame in body.split("\n\n"):
        if not frame:
            continue
        data = frame.removeprefix("data: ")
        events.append(data if data == "[DONE]" else json.loads(data))
    return events


class BackendContractTests(unittest.TestCase):
    def test_fake_counts_input_and_output_tokens_and_finishes(self) -> None:
        backend = FakeBackend()
        prompt = backend.prepare("Say hi")
        events = list(backend.generate(prompt, 8, Event()))

        self.assertEqual(prompt.prompt_tokens, 6)
        self.assertEqual(events, [
            TextDelta("Hello", 1),
            TextDelta(" world", 2),
            GenerationFinished("stop", Usage(6, 2)),
        ])
        self.assertEqual(events[-1].usage.total_tokens, 8)

    def test_fake_respects_output_limit(self) -> None:
        backend = FakeBackend()
        events = list(backend.generate(backend.prepare("Say hi"), 1, Event()))

        self.assertEqual(events, [
            TextDelta("Hello", 1),
            GenerationFinished("length", Usage(6, 1)),
        ])

    def test_fake_stops_after_cancellation(self) -> None:
        backend = FakeBackend()
        cancelled = Event()
        generation = backend.generate(backend.prepare("Say hi"), 8, cancelled)
        self.assertEqual(next(generation), TextDelta("Hello", 1))
        cancelled.set()

        with self.assertRaises(GenerationError) as error:
            next(generation)

        self.assertEqual(error.exception.failure, Failure.CANCELLED)
        with self.assertRaises(StopIteration):
            next(generation)

    def test_fake_can_raise_before_or_after_output(self) -> None:
        for fail_after_tokens in (0, 1):
            with self.subTest(fail_after_tokens=fail_after_tokens):
                backend = FakeBackend(fail_after_tokens=fail_after_tokens)
                generation = backend.generate(backend.prepare("Say hi"), 8, Event())
                if fail_after_tokens:
                    self.assertEqual(next(generation), TextDelta("Hello", 1))

                with self.assertRaises(GenerationError) as error:
                    next(generation)

                self.assertEqual(error.exception.failure, Failure.BACKEND)
                with self.assertRaises(StopIteration):
                    next(generation)


class WireFixtureTests(unittest.TestCase):
    def test_json_completion_matches_fake_backend(self) -> None:
        request = read_json("completion-request.json")
        response = read_json("completion-response.json")
        backend = FakeBackend()
        events = list(backend.generate(
            backend.prepare(request["prompt"]), request["max_tokens"], Event()
        ))
        finished = events[-1]

        self.assertEqual(response["model"], backend.model_info.alias)
        self.assertEqual(response["model"], request["model"])
        self.assertEqual(response["object"], "text_completion")
        self.assertEqual(response["choices"], [{
            "text": "".join(event.text for event in events if isinstance(event, TextDelta)),
            "index": 0,
            "finish_reason": finished.reason,
            "logprobs": None,
        }])
        self.assertEqual(response["usage"], {
            "prompt_tokens": finished.usage.prompt_tokens,
            "completion_tokens": finished.usage.completion_tokens,
            "total_tokens": finished.usage.total_tokens,
        })

    def test_successful_stream_has_ordered_text_and_usage_before_done(self) -> None:
        request = read_json("completion-stream-request.json")
        response = read_json("completion-response.json")
        events = read_events("completion-stream.sse")
        content = events[:-3]
        finish, usage, done = events[-3:]

        self.assertTrue(request["stream"])
        self.assertTrue(request["stream_options"]["include_usage"])
        self.assertEqual(done, "[DONE]")
        self.assertEqual(usage["choices"], [])
        self.assertEqual(usage["usage"], response["usage"])
        self.assertEqual(finish["choices"][0]["text"], "")
        self.assertEqual(finish["choices"][0]["finish_reason"], response["choices"][0]["finish_reason"])
        self.assertEqual(
            "".join(chunk["choices"][0]["text"] for chunk in content),
            response["choices"][0]["text"],
        )
        for chunk in content:
            self.assertIsNone(chunk["choices"][0]["finish_reason"])
        for chunk in events[:-2]:
            self.assertIsNone(chunk["usage"])
        for chunk in events[:-1]:
            for key in ("id", "model", "object", "created"):
                self.assertEqual(chunk[key], response[key])

    def test_failure_fixtures_use_stable_codes_and_have_no_success_marker(self) -> None:
        error_response = read_json("queue-full-response.json")
        self.assertEqual(error_response["error"]["code"], Failure.OVERLOADED.value)
        events = read_events("completion-failure.sse")
        self.assertEqual(events[0]["choices"][0]["text"], "Hello")
        self.assertEqual(events[-1]["error"]["code"], Failure.BACKEND.value)
        self.assertNotIn("[DONE]", events)
        self.assertNotIn("usage", events[-1])
