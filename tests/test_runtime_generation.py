import unittest
from threading import Event, Thread

from inference_lab.contracts import Failure, GenerationFinished, TextDelta, Usage

from runtime_fixtures import RuntimeFixture


class RuntimeGenerationTests(RuntimeFixture, unittest.TestCase):
    def test_prepare_and_generation_preserve_counts_and_greedy_policy(self):
        self.model.generation_config.do_sample = True
        self.model.generation_config.num_beams = 3
        self.model.generation_config.use_cache = False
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
        self.assertIs(options["use_model_defaults"], False)
        self.assertFalse(options["generation_config"].do_sample)
        self.assertTrue(options["generation_config"].use_cache)
        self.assertEqual(options["generation_config"].num_beams, 1)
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
