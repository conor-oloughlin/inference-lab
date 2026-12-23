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
from inference_lab.metrics import ServingMetrics
from inference_lab.scheduler import InferenceScheduler, SchedulerLimits

WAIT_LIMIT = 3.0
TIMER_DELAY = 0.02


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
        self.cancellation = None

    def generate(self, prompt, max_tokens, cancelled):
        if prompt == PreparedPrompt(tuple(b"active")):
            self.cancellation = cancelled
            self.started.set()
            if not self.release.wait(WAIT_LIMIT * 2):
                raise RuntimeError("The test did not release the worker.")
        yield from super().generate(prompt, max_tokens, cancelled)


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    def start_worker(self, backend, limits=SchedulerLimits(), *, metrics=None):
        worker = InferenceScheduler(backend, limits, metrics=metrics)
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

    def freeze_scheduler_clock(self):
        return self.enterContext(
            patch("inference_lab.scheduler.worker.monotonic", return_value=monotonic())
        )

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

    async def test_cancelled_and_expired_waiting_requests_free_capacity_before_dispatch(self):
        clock = self.freeze_scheduler_clock()
        backend = GatedBackend()
        metrics = ServingMetrics()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=2), metrics=metrics)
        active = self.submit(worker, "active")
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        first = self.submit(worker, "first")
        cancelled = self.submit(worker, "cancelled")
        self.assertEqual(metrics.snapshot().queue_depth, 2)
        cancelled.cancel()
        cancelled.cancel()
        self.assertEqual(metrics.snapshot().queue_depth, 1)
        deadline = clock.return_value + TIMER_DELAY
        expired = self.submit(worker, "expired", deadline=deadline)
        clock.return_value = deadline
        await self.assert_failure(cancelled, Failure.CANCELLED)
        await self.assert_failure(expired, Failure.TIMEOUT)
        self.assertEqual(metrics.snapshot().queue_depth, 1)
        self.assertEqual(metrics.snapshot().queue_wait_seconds.count, 1)
        last = self.submit(worker, "last")
        self.assertEqual(backend.prepared, ["active"])
        self.assertFalse(backend.cancellation.is_set())
        backend.release.set()
        for handle in (active, first, last):
            await self.collect(handle)
        self.assertEqual(backend.prepared, ["active", "first", "last"])
        snapshot = metrics.snapshot()
        self.assertEqual(snapshot.queue_depth, 0)
        self.assertEqual(snapshot.queue_wait_seconds.count, 3)

    async def test_already_expired_request_never_reserves_the_slot(self):
        backend = RecordingBackend()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=0))
        expired = self.submit(worker, "expired", deadline=monotonic() - 1)
        next_request = self.submit(worker, "next")
        await self.assert_failure(expired, Failure.TIMEOUT)
        await self.collect(next_request)
        self.assertEqual(backend.prepared, ["next"])

    async def test_admission_discards_expired_waiters_before_reporting_overload(self):
        clock = self.freeze_scheduler_clock()
        deadline = clock.return_value + 60
        backend = GatedBackend()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=1))
        active = self.submit(worker, "active", deadline=deadline + 1)
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        expired = self.submit(worker, "expired", deadline=deadline)
        clock.return_value = deadline
        replacement = self.submit(worker, "replacement", deadline=deadline + 1)
        await self.assert_failure(expired, Failure.TIMEOUT)
        backend.release.set()
        await self.collect(active)
        await self.collect(replacement)
        self.assertEqual(backend.prepared, ["active", "replacement"])

    async def test_worker_skips_an_expired_waiter_before_its_timer_runs(self):
        clock = self.freeze_scheduler_clock()
        deadline = clock.return_value + 60
        backend = GatedBackend()
        worker = self.start_worker(backend)
        active = self.submit(worker, "active", deadline=deadline + 1)
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        expired = self.submit(worker, "expired", deadline=deadline)
        replacement = self.submit(worker, "replacement", deadline=deadline + 1)
        clock.return_value = deadline
        backend.release.set()
        await self.collect(active)
        await self.assert_failure(expired, Failure.TIMEOUT)
        await self.collect(replacement)
        self.assertEqual(backend.prepared, ["active", "replacement"])

    async def test_cancellation_during_prepare_prevents_generation(self):
        await self.check_prepare_interruption(Failure.CANCELLED)

    async def test_timeout_during_prepare_prevents_generation(self):
        await self.check_prepare_interruption(Failure.TIMEOUT)

    async def check_prepare_interruption(self, failure):
        started = Event()
        release = Event()

        class GatedPreparationBackend(RecordingBackend):
            def prepare(self, prompt):
                if prompt == "active":
                    started.set()
                    if not release.wait(WAIT_LIMIT * 2):
                        raise RuntimeError("The test did not release tokenization.")
                return super().prepare(prompt)

        clock = self.freeze_scheduler_clock()
        deadline = clock.return_value + TIMER_DELAY
        backend = GatedPreparationBackend()
        worker = self.start_worker(backend)
        active = self.submit(worker, "active", deadline=deadline)
        self.addCleanup(release.set)
        await self.wait_for_thread(started)
        if failure is Failure.CANCELLED:
            active.cancel()
        else:
            clock.return_value = deadline
        await self.assert_failure(active, failure)
        next_request = self.submit(worker, "next")
        self.assertEqual(backend.prepared, [])
        release.set()
        await self.collect(next_request)
        self.assertEqual(backend.prepared, ["active", "next"])
        self.assertEqual(backend.generated, [(PreparedPrompt(tuple(b"next")), 2)])

    async def test_worker_rechecks_deadline_after_prepare_and_after_generation(self):
        clock = self.freeze_scheduler_clock()
        first_deadline = clock.return_value + 60
        second_deadline = first_deadline + 60

        class LateBackend(RecordingBackend):
            def prepare(self, prompt):
                prepared = super().prepare(prompt)
                if prompt == "late prepare":
                    clock.return_value = first_deadline
                return prepared

            def generate(self, prompt, max_tokens, cancelled):
                try:
                    yield from super().generate(prompt, max_tokens, cancelled)
                finally:
                    if prompt == PreparedPrompt(tuple(b"late finish")):
                        # Simulate a deadline passing in iterator cleanup before the timer runs.
                        clock.return_value = second_deadline

        backend = LateBackend()
        worker = self.start_worker(backend)
        late_prepare = self.submit(worker, "late prepare", deadline=first_deadline)
        await self.assert_failure(late_prepare, Failure.TIMEOUT)
        self.assertEqual(backend.generated, [])
        await self.collect(self.submit(worker, "next", deadline=second_deadline))
        late_finish = self.submit(worker, "late finish", deadline=second_deadline)
        await self.assert_failure(late_finish, Failure.TIMEOUT)
        await self.collect(self.submit(worker, "last", deadline=second_deadline + 1))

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
        await self.check_backpressure_recovery(Failure.CANCELLED)

    async def test_full_result_buffer_times_out_and_worker_waits_for_iterator(self):
        await self.check_backpressure_recovery(Failure.TIMEOUT)

    async def check_backpressure_recovery(self, failure):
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
        clock = self.freeze_scheduler_clock()
        deadline = clock.return_value + TIMER_DELAY
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=1))
        handle = self.submit(worker, "full", max_tokens=10, deadline=deadline)
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.ninth)
        self.assertFalse(backend.tenth.is_set())
        if failure is Failure.CANCELLED:
            handle.cancel()
        else:
            clock.return_value = deadline
        await self.assert_failure(handle, failure)
        await self.wait_for_thread(backend.unwinding)
        subsequent = self.submit(worker, "later")
        with self.assertRaises(GenerationError) as error:
            self.submit(worker, "no room")
        self.assertIs(error.exception.failure, Failure.OVERLOADED)
        self.assertEqual(backend.prepared, ["full"])
        backend.release.set()
        await self.collect(subsequent)
        self.assertEqual(backend.prepared, ["full", "later"])

    async def test_active_timeout_signals_backend_and_preserves_the_first_outcome(self):
        clock = self.freeze_scheduler_clock()
        deadline = clock.return_value + TIMER_DELAY
        backend = GatedBackend()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=1))
        active = self.submit(worker, "active", deadline=deadline)
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        clock.return_value = deadline
        await self.assert_failure(active, Failure.TIMEOUT)
        self.assertTrue(backend.cancellation.is_set())
        next_request = self.submit(worker, "next")
        with self.assertRaises(GenerationError) as error:
            self.submit(worker, "still busy")
        self.assertIs(error.exception.failure, Failure.OVERLOADED)
        self.assertEqual(backend.prepared, ["active"])
        backend.release.set()
        await self.collect(next_request)
        await self.assert_failure(active, Failure.TIMEOUT)
        self.assertEqual(backend.prepared, ["active", "next"])

    async def test_success_disarms_deadline_and_late_cancel_keeps_the_finish(self):
        backend = GatedBackend()
        worker = self.start_worker(backend)
        active = self.submit(worker, "active")
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        timer = active._deadline_timer
        backend.release.set()
        events = await self.collect(active)
        await asyncio.sleep(0)
        self.assertTrue(timer.cancelled())
        active.cancel()
        self.assertFalse(backend.cancellation.is_set())
        self.assertEqual(await self.collect(active), [events[-1]])

    async def test_shutdown_signals_work_waits_for_exit_and_closes_backend_once(self):
        backend = GatedBackend()
        metrics = ServingMetrics()
        worker = self.start_worker(backend, SchedulerLimits(queue_capacity=1), metrics=metrics)
        active = self.submit(worker, "active")
        self.addCleanup(backend.release.set)
        await self.wait_for_thread(backend.started)
        queued = self.submit(worker, "queued")
        self.assertEqual(metrics.snapshot().queue_depth, 1)
        timers = (active._deadline_timer, queued._deadline_timer)
        stopping = asyncio.create_task(asyncio.to_thread(worker.close))
        try:
            await self.assert_failure(active, Failure.CANCELLED)
            await self.assert_failure(queued, Failure.CANCELLED)
            self.assertEqual(metrics.snapshot().queue_depth, 0)
            self.assertEqual(metrics.snapshot().queue_wait_seconds.count, 1)
            await asyncio.sleep(0)
            self.assertTrue(all(timer.cancelled() for timer in timers))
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
