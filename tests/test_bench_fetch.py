import importlib.util
import io
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

BENCH_PATH = Path(__file__).resolve().parents[1] / "bench" / "run.py"
SPEC = importlib.util.spec_from_file_location("bench_run", BENCH_PATH)
bench_run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench_run)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class BenchFetchTests(unittest.TestCase):
    def test_retries_transient_503_then_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "mix.wav"
            calls = []
            sleeps = []

            def fake_urlopen(req, timeout=None):
                calls.append((req.full_url, req.get_header("User-agent"), timeout))
                if len(calls) < 3:
                    raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
                return _FakeResponse(b"RIFFdata")

            with mock.patch.object(bench_run.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(bench_run.time, "sleep", side_effect=sleeps.append):
                result = bench_run.fetch("https://example.test/mix.wav", target, attempts=4, backoff=1.0, timeout=30)

            self.assertEqual(result, target)
            self.assertEqual(target.read_bytes(), b"RIFFdata")
            self.assertFalse(target.with_suffix(".part").exists())
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0][1], "omarchy-meeting-recorder-bench")
            self.assertEqual(calls[0][2], 30)
            self.assertEqual(sleeps, [1.0, 2.0])

    def test_does_not_retry_permanent_404_and_cleans_part(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "missing.wav"
            calls = []

            def fake_urlopen(req, timeout=None):
                calls.append(req.full_url)
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

            with mock.patch.object(bench_run.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(bench_run.time, "sleep") as sleep_mock:
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    bench_run.fetch("https://example.test/missing.wav", target, attempts=4, backoff=1.0)

            self.assertEqual(ctx.exception.code, 404)
            self.assertEqual(len(calls), 1)
            sleep_mock.assert_not_called()
            self.assertFalse(target.exists())
            self.assertFalse(target.with_suffix(".part").exists())

    def test_exhausted_503_raises_and_leaves_no_partial_file(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "mix.wav"
            sleeps = []

            def fake_urlopen(req, timeout=None):
                raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)

            with mock.patch.object(bench_run.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(bench_run.time, "sleep", side_effect=sleeps.append):
                with self.assertRaises(urllib.error.HTTPError):
                    bench_run.fetch("https://example.test/mix.wav", target, attempts=3, backoff=0.5)

            self.assertEqual(sleeps, [0.5, 1.0])
            self.assertFalse(target.exists())
            self.assertFalse(target.with_suffix(".part").exists())

    def test_existing_target_skips_network(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "mix.wav"
            target.write_bytes(b"cached")
            with mock.patch.object(bench_run.urllib.request, "urlopen") as urlopen_mock:
                result = bench_run.fetch("https://example.test/mix.wav", target)
            self.assertEqual(result, target)
            urlopen_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
