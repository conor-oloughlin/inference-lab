import asyncio
import unittest
from threading import Event, current_thread
from time import monotonic
from unittest.mock import patch

from fake_backend import FakeBackend
from inference_lab.contracts import (
    Failure, GenerationError, GenerationFinished, GenerationRequest, ModelInfo,
    PreparedPrompt, TextDelta, Usage,
)
from inference_lab.scheduler import InferenceScheduler, SchedulerLimits

WAIT_LIMIT = 3.0


class RecordingBackend(FakeBackend):
    def __init__(self):
        super().__init__()
        self.prepared = []
        self.generated = []
        self.closed_on = []

    def prepare(self, prompt):
        self.prepared.append(prompt)
        return super().prepare(prompt)

    def generate(self, prompt, max_tokens, cancelled):
        self.generated.append((prompt, max_tokens))
        yield from super().generate(prompt, max_tokens, cancelled)

    def close(self):
        self.closed_on.append(current_thread().name)
        super().close()


class GatedBackend(RecordingBackend):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.release = Event()

    def generate(self, prompt, max_tokens, cancelled):
        if prompt == PreparedPrompt(tuple(b"active")):
            self.started.set()
            if not self.release.wait(WAIT_LIMIT * 2):
                raise RuntimeError("The test did not release the worker.")
        yield from super().generate(prompt, max_tokens, cancelled)


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    def start_worker(self, backend, limits=SchedulerLimits()):
        worker = InferenceScheduler(backend, limits)
        self.addAsyncCleanup(asyncio.to_thread, worker.close)
        return worker

    def submit(self, worker, prompt, max_tokens=2, deadline=None):
        if deadline is None:
            deadline = monotonic() + WAIT_LIMIT * 2
        return worker.submit(GenerationRequest(prompt, prompt, max_tokens, deadline))

    async def wait_for_thread(self, event):
        self.assertTrue(await asyncio.to_thread(event.wait, WAIT_LIMIT))

    async def collect(self, handle):
        async def collect_events():
            return [event async for event in handle]

        return await asyncio.wait_for(collect_events(), WAIT_LIMIT)

    async def assert_failure(self, handle, failure):
        with self.assertRaises(GenerationError) as error:
            await self.collect(handle)
        self.assertIs(error.exception.failure, failure)

    async def test_concurrent_admission_is_bounded_and_waiting_runs_in_fifo_order(self):
        backend = GatedBackend()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=2))
        active = self.submit(worker, "active")
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)

        async def attempt(prompt):
            try:
                return self.submit(worker, prompt)
            except GenerationError as error:
                return error.failure

        first, second, rejected = await asyncio.wait_for(
            asyncio.gather(attempt("first"), attempt("second"), attempt("rejected")),
            WAIT_LIMIT,
        )
        self.assertIs(rejected, Failure.OVERLOADED)
        self.assertTrue(worker.available)
        self.assertEqual(backend.prepared, ["active"])
        backend.release.set()
        for handle in (active, first, second):
            self.assertIsInstance((await self.collect(handle))[-1], GenerationFinished)
        self.assertEqual(backend.prepared, ["active", "first", "second"])
        self.assertEqual(len(backend.generated), 3)
        await self.collect(self.submit(worker, "later"))
        self.assertEqual(backend.prepared[-1], "later")

    def test_thread_start_failure_closes_the_loaded_backend(self):
        backend = RecordingBackend()
        with patch("inference_lab.scheduler.worker.Thread.start", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                InferenceScheduler(backend, SchedulerLimits())
        self.assertEqual(backend.closed_on, [current_thread().name])

    async def test_zero_waiting_slots_still_accepts_one_request(self):
        backend = GatedBackend()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=0))
        active = self.submit(worker, "active")
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        with self.assertRaises(GenerationError) as error:
            self.submit(worker, "busy")
        self.assertIs(error.exception.failure, Failure.OVERLOADED)
        backend.release.set()
        await self.collect(active)
        await self.collect(self.submit(worker, "later"))
        self.assertEqual(backend.prepared, ["active", "later"])

    async def test_output_prompt_and_context_limits_use_exact_token_counts(self):
        class SpecialTokenBackend(RecordingBackend):
            model_info = ModelInfo("local-model", None, "cpu", "test", 6)

            def prepare(self, prompt):
                prepared = super().prepare(prompt)
                return PreparedPrompt((0, *prepared.token_ids))

        backend = SpecialTokenBackend()
        worker = self.start_worker(
            backend, SchedulerLimits(max_prompt_tokens=4, max_output_tokens=3)
        )

        for prompt, output, prompt_count in (("abc", 2, 4), ("ab", 3, 3), ("é", 3, 3)):
            with self.subTest(prompt=prompt, output=output):
                events = await self.collect(self.submit(worker, prompt, output))
                self.assertEqual(events[-1].usage.prompt_tokens, prompt_count)
                self.assertEqual(backend.generated[-1][1], output)

        for prompt, output in (("abcd", 1), ("abc", 3), ("a", 4), ("a", 0), ("a", True)):
            with self.subTest(prompt=prompt, output=output):
                await self.assert_failure(self.submit(worker, prompt, output), Failure.TOKEN_LIMIT)

        self.assertEqual(backend.prepared, ["abc", "ab", "é", "abcd", "abc"])
        self.assertEqual(len(backend.generated), 3)

    async def test_cancelled_and_expired_waiting_requests_do_not_reach_backend(self):
        backend = GatedBackend()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=1))
        active = self.submit(worker, "active")
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        cancelled = self.submit(worker, "cancelled")
        cancelled.cancel()
        cancelled.cancel()
        expired = self.submit(worker, "expired", deadline=0.0)
        backend.release.set()
        await self.collect(active)
        await self.assert_failure(cancelled, Failure.CANCELLED)
        await self.assert_failure(expired, Failure.TIMEOUT)
        await self.collect(self.submit(worker, "later"))
        self.assertEqual(backend.prepared, ["active", "later"])

    async def test_ordered_deltas_are_delivered_before_sanitized_backend_failure(self):
        class FailingBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                if prompt == PreparedPrompt(tuple(b"fail")):
                    yield TextDelta("", 1)
                    yield TextDelta("partial", 2)
                    raise ValueError("private backend detail")
                yield from super().generate(prompt, max_tokens, cancelled)

        worker = self.start_worker(FailingBackend())
        handle = self.submit(worker, "fail")
        events = handle.__aiter__()
        self.assertEqual(await asyncio.wait_for(anext(events), WAIT_LIMIT), TextDelta("", 1))
        self.assertEqual(await asyncio.wait_for(anext(events), WAIT_LIMIT), TextDelta("partial", 2))
        with self.assertRaisesRegex(GenerationError, "^inference_failed$"):
            await asyncio.wait_for(anext(events), WAIT_LIMIT)
        self.assertEqual(await self.collect(self.submit(worker, "later")), [
            TextDelta("Hello", 1),
            TextDelta(" world", 2),
            GenerationFinished("stop", Usage(5, 2)),
        ])

    async def test_draining_a_full_result_buffer_resumes_production(self):
        ninth = Event()

        class ManyDeltasBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                for index in range(1, max_tokens + 1):
                    if index == 9:
                        ninth.set()
                    yield TextDelta("a", index)
                yield GenerationFinished("length", Usage(prompt.prompt_tokens, max_tokens))

        worker = self.start_worker(ManyDeltasBackend())
        handle = self.submit(worker, "buffer", max_tokens=12)
        await self.wait_for_thread(ninth)
        self.assertEqual(await self.collect(handle), [
            *(TextDelta("a", index) for index in range(1, 13)),
            GenerationFinished("length", Usage(6, 12)),
        ])

    async def test_full_result_buffer_can_be_cancelled_and_worker_waits_for_iterator(self):
        class BackpressureBackend(RecordingBackend):
            def __init__(self):
                super().__init__()
                self.ninth = Event()
                self.tenth = Event()
                self.unwinding = Event()
                self.release = Event()

            def generate(self, prompt, max_tokens, cancelled):
                if prompt != PreparedPrompt(tuple(b"full")):
                    yield from super().generate(prompt, max_tokens, cancelled)
                    return
                try:
                    for index in range(1, 11):
                        if index == 9:
                            self.ninth.set()
                        if index == 10:
                            self.tenth.set()
                        yield TextDelta("a", index)
                finally:
                    self.unwinding.set()
                    if not self.release.wait(WAIT_LIMIT * 2):
                        raise RuntimeError("The test did not release the iterator.")

        backend = BackpressureBackend()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=1))
        handle = self.submit(worker, "full", max_tokens=10)
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.ninth)
        self.assertFalse(backend.tenth.is_set())
        handle.cancel()
        await self.assert_failure(handle, Failure.CANCELLED)
        await self.wait_for_thread(backend.unwinding)
        subsequent = self.submit(worker, "later")
        with self.assertRaises(GenerationError) as error:
            self.submit(worker, "no room")
        self.assertIs(error.exception.failure, Failure.OVERLOADED)
        self.assertEqual(backend.prepared, ["full"])
        backend.release.set()
        await self.collect(subsequent)
        self.assertEqual(backend.prepared, ["full", "later"])

    async def test_shutdown_signals_work_waits_for_exit_and_closes_backend_once(self):
        backend = GatedBackend()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=1))
        active = self.submit(worker, "active")
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        queued = self.submit(worker, "queued")
        stopping = asyncio.create_task(asyncio.to_thread(worker.close))
        try:
            await self.assert_failure(active, Failure.CANCELLED)
            await self.assert_failure(queued, Failure.CANCELLED)
            self.assertFalse(stopping.done())
            self.assertFalse(backend.closed)
            with self.assertRaises(GenerationError) as error:
                self.submit(worker, "late")
            self.assertIs(error.exception.failure, Failure.NOT_READY)
        finally:
            backend.release.set()
            await asyncio.wait_for(stopping, WAIT_LIMIT)
        await asyncio.to_thread(worker.close)
        self.assertEqual(backend.closed_on, ["inference-lab-worker"])
        self.assertEqual(backend.prepared, ["active"])
