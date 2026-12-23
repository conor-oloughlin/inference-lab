import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from inference_lab.metrics import ServingMetrics


class MetricsTests(unittest.TestCase):
    def test_snapshot_is_stable_and_histogram_bounds_are_inclusive(self):
        metrics = ServingMetrics()
        empty = metrics.snapshot()
        metrics.record_request("invalid", 0.001)
        metrics.record_request("success", 0.0015)
        metrics.record_request("success", 121.0)
        metrics.set_queue_depth(2)
        metrics.record_queue_wait(0.0)
        metrics.record_generated_tokens(3)
        snapshot = metrics.snapshot()

        self.assertEqual(snapshot.schema_version, 1)
        self.assertEqual(snapshot.instance_id, empty.instance_id)
        self.assertEqual(snapshot.started_at, empty.started_at)
        self.assertEqual(snapshot.started_at.utcoffset(), timedelta(0))
        self.assertGreaterEqual(snapshot.collected_at, empty.collected_at)
        self.assertEqual(snapshot.request_outcomes["invalid"], 1)
        self.assertEqual(snapshot.request_outcomes["success"], 2)
        self.assertEqual(empty.request_outcomes["success"], 0)
        self.assertEqual(empty.request_duration_seconds.count, 0)
        self.assertEqual(snapshot.queue_depth, 2)
        self.assertEqual(snapshot.generated_tokens_total, 3)
        histogram = snapshot.request_duration_seconds
        self.assertEqual(histogram.count, 3)
        self.assertAlmostEqual(histogram.sum_seconds, 121.0025)
        self.assertEqual(histogram.buckets[0].upper_bound_seconds, 0.001)
        self.assertEqual([bucket.cumulative_count for bucket in histogram.buckets], [1] + [2] * 14 + [3])
        self.assertIsNone(histogram.buckets[-1].upper_bound_seconds)
        self.assertEqual(snapshot.queue_wait_seconds.count, 1)

    def test_request_counters_and_histogram_agree_during_concurrent_collection(self):
        metrics = ServingMetrics()

        def record_requests():
            for _ in range(100):
                metrics.record_request("success", 0.002)
                metrics.record_generated_tokens(1)

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(record_requests) for _ in range(2)]
            for _ in range(100):
                snapshot = metrics.snapshot()
                self.assertEqual(snapshot.request_outcomes["success"], snapshot.request_duration_seconds.count)
            for future in futures:
                future.result()

        snapshot = metrics.snapshot()
        self.assertEqual(snapshot.request_outcomes["success"], 200)
        self.assertEqual(snapshot.request_duration_seconds.count, 200)
        self.assertEqual(snapshot.generated_tokens_total, 200)
