import asyncio
import unittest
from time import monotonic

from inference_lab.contracts import (
    Failure, GenerationError, GenerationFinished, GenerationRequest, TextDelta, Usage,
)
from inference_lab.metrics import ServingMetrics
from inference_lab.scheduler import BatchPolicy, InferenceScheduler, SchedulerLimits
from step_fixtures import FakeSteps


class BatchSchedulerTests(unittest.IsolatedAsyncioTestCase):
    def start(self, mode="continuous", *, size=2, chunk=8, window=10, queue=2):
        self.backend = FakeSteps(size)
        self.metrics = ServingMetrics()
        self.worker = InferenceScheduler(
            self.backend, SchedulerLimits(queue_capacity=queue, max_output_tokens=32),
            policy=BatchPolicy(mode, size, window, chunk), metrics=self.metrics,
        )
        self.addAsyncCleanup(asyncio.to_thread, self.worker.close)
        self.addCleanup(self.backend.resume.set)

    def submit(self, prompt, tokens=3, timeout=4):
        return self.worker.submit(GenerationRequest(prompt, prompt, tokens, monotonic() + timeout))

    async def collect(self, handle):
        async with asyncio.timeout(3):
            return [event async for event in handle]

    async def failed(self, handle, failure):
        with self.assertRaises(GenerationError) as raised:
            await self.collect(handle)
        self.assertEqual(raised.exception.failure, failure)

    async def blocked(self):
        self.assertTrue(await asyncio.to_thread(self.backend.entered.wait, 2))

    async def test_fixed_dispatch_by_size_independent_budgets_and_eos(self):
        self.start("fixed", window=5000)
        a, b = self.submit("alpha", 3), self.submit("eos", 6)
        first, second = await asyncio.gather(self.collect(a), self.collect(b))
        self.assertEqual(first, [TextDelta("a", n) for n in range(1, 4)] + [
            GenerationFinished("length", Usage(5, 3))])
        self.assertEqual(second, [TextDelta("e", 1), GenerationFinished("stop", Usage(3, 1))])
        self.assertIn(("prefill", ((0, 5), (1, 3))), self.backend.events)
        self.assertEqual(self.backend.rows, {})
        snapshot = self.metrics.snapshot()
        self.assertEqual(snapshot.first_token_seconds.count, 2)
        self.assertEqual(snapshot.inter_token_seconds.count, 2)
        self.assertEqual(snapshot.engine.prefill_tokens, 8)
        self.assertEqual(snapshot.engine.decode_tokens, 2)
        self.assertEqual(snapshot.engine.batch_rows, 4)
        self.assertEqual(snapshot.engine.steps, 3)
        self.assertEqual(snapshot.engine.kv_allocated_bytes, 512)

    async def test_fixed_window_expires_and_batch_stays_sealed(self):
        self.start("fixed", window=20)
        self.backend.block = "decode"
        first = self.submit("one")
        await self.blocked()
        second = self.submit("two")
        self.assertEqual(self.metrics.snapshot().queue_depth, 1)
        self.backend.resume.set()
        await asyncio.gather(self.collect(first), self.collect(second))
        self.assertLess(self.backend.events.index(("release", 0)),
                        self.backend.events.index(("start", 0, "two")))

    async def test_continuous_joins_at_step_boundary_and_reuses_slot(self):
        self.start()
        self.backend.block = "decode"
        first = self.submit("long", 12)
        await self.blocked()
        second, third = self.submit("short", 2), self.submit("next", 1)
        self.backend.resume.set()
        for handle, letter in ((second, "s"), (third, "n")):
            result = await self.collect(handle)
            self.assertEqual(result[0], TextDelta(letter, 1))
        # The first stream's full buffer cannot strand either fast consumer.
        self.assertIn(("decode", (0, 1)), self.backend.events)
        self.assertIn(("start", 1, "next"), self.backend.events)
        self.assertNotIn(("release", 0), self.backend.events)
        self.assertEqual((await self.collect(first))[-1].usage.completion_tokens, 12)

    async def test_chunked_prefill_alternates_with_decode(self):
        self.start(chunk=3)
        self.backend.block = "decode"
        first = self.submit("a", 7)
        await self.blocked()
        second = self.submit("12345678", 1)
        self.backend.resume.set()
        await asyncio.gather(self.collect(first), self.collect(second))
        events = [e for e in self.backend.events if e[0] in {"decode", "prefill"}]
        positions = [i for i, e in enumerate(events) if e[0] == "prefill"][1:]
        self.assertEqual([events[i][1][0][1] for i in positions], [3, 3, 2])
        self.assertTrue(all(events[i-1][0] == "decode" for i in positions))

    async def test_cancel_during_prefill_and_decode_holds_slot_until_cleanup(self):
        for stage in ("prefill", "decode"):
            with self.subTest(stage=stage):
                self.start(size=1, chunk=2, queue=1)
                self.backend.block = stage
                active = self.submit("hello")
                await self.blocked()
                active.cancel()
                await self.failed(active, Failure.CANCELLED)
                waiting = self.submit("next")
                with self.assertRaises(GenerationError):
                    self.submit("overflow")
                self.backend.resume.set()
                self.assertEqual((await self.collect(waiting))[0], TextDelta("n", 1))
                self.assertEqual(self.backend.rows, {})
                await asyncio.to_thread(self.worker.close)

    async def test_invalid_budget_does_not_displace_valid_waiter(self):
        self.start(size=1, queue=1)
        self.backend.block = "prefill"
        first = self.submit("one")
        await self.blocked()
        await self.failed(self.submit("bad", 33), Failure.TOKEN_LIMIT)
        self.assertEqual(self.metrics.snapshot().queue_depth, 0)
        second = self.submit("two")
        await self.failed(self.submit("bad", 33), Failure.TOKEN_LIMIT)
        self.backend.resume.set()
        await asyncio.gather(self.collect(first), self.collect(second))

    async def test_deadlines_free_waiters_and_release_active_slots_after_forward(self):
        self.start(size=1, queue=1)
        self.backend.block = "decode"
        active = self.submit("one", timeout=0.15)
        await self.blocked()
        expired = self.submit("expired", timeout=0.03)
        await self.failed(expired, Failure.TIMEOUT)
        waiting = self.submit("waiting")
        await self.failed(active, Failure.TIMEOUT)
        self.assertEqual(self.metrics.snapshot().queue_depth, 1)
        self.backend.resume.set()
        await self.collect(waiting)
        self.assertNotIn(("start", 0, "expired"), self.backend.events)

    async def test_local_errors_and_failed_batch_cleanup(self):
        self.start("fixed")
        invalid, good = self.submit("broken"), self.submit("good")
        await self.failed(invalid, Failure.BACKEND)
        self.assertEqual((await self.collect(good))[0].text, "g")
        await self.failed(self.submit("z" * 63), Failure.TOKEN_LIMIT)
        for stage in ("prefill", "decode"):
            self.backend.fail = stage
            a, b = self.submit("aa"), self.submit("bb")
            await asyncio.gather(self.failed(a, Failure.BACKEND), self.failed(b, Failure.BACKEND))
            self.assertEqual(self.backend.rows, {})
            self.assertEqual((await self.collect(self.submit("ok")))[0].text, "o")

    async def test_shutdown_while_all_rows_backpressured(self):
        self.start()
        first, second = self.submit("abc", 15), self.submit("def", 15)
        async with asyncio.timeout(2):
            while self.metrics.snapshot().generated_tokens_total != 16:
                await asyncio.sleep(0.002)
        await asyncio.wait_for(asyncio.to_thread(self.worker.close), 2)
        await self.failed(first, Failure.CANCELLED)
        await self.failed(second, Failure.CANCELLED)
        self.assertTrue(self.backend.closed)
        self.assertEqual(self.metrics.snapshot().engine.active_sequences, 0)

    async def test_short_prompt_can_join_an_unfinished_prefill(self):
        self.start(chunk=2)
        self.backend.block = "prefill"
        long = self.submit("long prompt", 1)
        await self.blocked()
        short = self.submit("q", 1)
        self.backend.resume.set()
        await asyncio.gather(self.collect(long), self.collect(short))
        self.assertIn(("prefill", ((1, 1), (0, 1))), self.backend.events)
        self.assertLess(self.backend.events.index(("release", 1)), self.backend.events.index(("release", 0)))

    async def test_cancel_one_row_while_others_continue(self):
        self.start("fixed", window=1000)
        self.backend.block = "decode"
        a, b = self.submit("first", 6), self.submit("second", 5)
        await self.blocked()
        a.cancel()
        self.backend.resume.set()
        await self.failed(a, Failure.CANCELLED)
        self.assertEqual((await self.collect(b))[-1], GenerationFinished("length", Usage(6, 5)))
        self.assertEqual(self.backend.rows, {})
