"""Exercise the watcher with a fake clock, recorder, desktop and notification sink."""

import json
import runpy
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

script = Path(__file__).resolve().parents[1] / "scripts/meeting-recorder-watch"
watch = runpy.run_path(str(script))["Watcher"].tick.__globals__
SESSION = "a" * 32
OTHER = "b" * 32
ACTIVE = {"state": "recording", "recording_id": SESSION, "mic": 0.7, "computer": 0.4}


class WatcherTests(unittest.TestCase):
    def setUp(self):
        self.clock = Mock(return_value=100)
        self.notify = Mock()
        self.proc = Mock()
        self.proc.SubprocessError = subprocess.SubprocessError
        self.enterContext(patch.dict(watch, time=Mock(monotonic=self.clock),
                                     subprocess=self.proc, notify=self.notify,
                                     current_windows=Mock(return_value=[]),
                                     source_outputs=Mock(return_value=[])))
        self.watcher = watch["Watcher"]()
        self.call = watch["Call"]("zoom", "Test")
        self.ours = watch["Ours"](self.call, SESSION, confirmed=True)
        self.watcher.ours = self.ours
        self.proc.run.return_value = subprocess.CompletedProcess([], 0)

    def tick(self, status):
        with patch.dict(watch, watch_status=lambda: status):
            self.watcher.tick()

    def headlines(self):
        return [args[0] for args, _ in self.notify.call_args_list]

    def test_status_failures_and_disconnect_do_not_release_ownership(self):
        for failure in [OSError(), subprocess.TimeoutExpired("status", 3),
                        subprocess.CalledProcessError(2, "status")]:
            self.proc.run.side_effect = failure
            self.watcher.tick()
            self.assertIs(self.watcher.ours, self.ours)
        self.proc.run.side_effect = None
        for text in ["", "{", "[]", "null", '{"state":"recording"}',
                     '{"state":"off"}', '{"state":[]}', '{"state":"unknown"}']:
            self.proc.run.return_value.stdout = text
            self.watcher.tick()
            self.assertIs(self.watcher.ours, self.ours)
        self.assertIn("Recording status unknown. Checking again.", self.headlines())
        self.proc.run.return_value.stdout = json.dumps(ACTIVE)
        self.watcher.tick()
        self.clock.return_value += watch["STOP_GRACE"]
        self.watcher.tick()
        self.assertEqual(self.proc.run.call_args.args[0][1:], ["stop-owned", SESSION])

    def test_stop_failure_and_successful_send_both_wait_for_confirmation(self):
        self.proc.run.return_value.returncode = 17
        self.watcher.stop_ours("call ended")
        self.assertIs(self.watcher.ours, self.ours)
        self.assertNotIn("Recording stopped", self.headlines())
        self.assertEqual(self.notify.call_args.args[-1], "critical")
        self.proc.run.return_value.returncode = 0
        self.tick(ACTIVE)
        self.assertEqual(self.proc.run.call_count, 1)
        for delay in [5, 10, 20, 30, 30]:
            self.clock.return_value += delay
            self.tick(ACTIVE)
            self.assertIs(self.watcher.ours, self.ours)
        self.assertEqual(self.proc.run.call_count, 6)
        self.tick({"state": "stopping", "recording_id": SESSION})
        self.assertIs(self.watcher.ours, self.ours)
        self.tick({"state": "done", "recording_id": OTHER})
        self.tick({"state": "off"})
        self.assertIs(self.watcher.ours, self.ours)
        self.assertNotIn("Recording stopped", self.headlines())
        self.tick({"state": "transcribing", "recording_id": SESSION})
        self.assertIsNone(self.watcher.ours)
        self.assertEqual(self.headlines().count("Recording stopped"), 1)

    def test_timed_out_stop_reconciles_after_window_changes(self):
        self.proc.run.side_effect = subprocess.TimeoutExpired("stop-owned", 3)
        self.watcher.stop_ours("quiet")
        self.assertIs(self.watcher.ours, self.ours)
        self.tick({"state": "idle", "last_stopped_id": SESSION})
        self.assertIsNone(self.watcher.ours)
        self.assertIn("Recording stopped", self.headlines())

    def test_a_manual_recording_is_never_stopped(self):
        self.ours.stop_reason = "call ended"
        self.tick(dict(ACTIVE, recording_id=OTHER))
        self.assertIsNone(self.watcher.ours)
        self.proc.run.assert_not_called()
        self.assertNotIn("Recording stopped", self.headlines())

    def test_cold_start_keeps_its_id_across_a_missing_snapshot(self):
        self.watcher.ours = None
        with patch.dict(watch, watch_status=lambda: {"state": "off"}):
            self.watcher.start_recording(self.call, {"zoom"})
        args = self.proc.Popen.call_args.args[0]
        self.assertEqual(args[1], "start-owned")
        self.assertEqual(self.watcher.ours.recording_id, args[2])
        self.tick({"state": "unknown"})
        self.tick({"state": "starting", "recording_id": args[2]})
        self.assertNotIn("Recording", self.headlines())
        self.tick(dict(ACTIVE, recording_id=args[2]))
        self.assertIn("Recording", self.headlines())
        self.proc.Popen.assert_called_once()

    def test_capture_fault_is_visible_without_abandoning_the_recording(self):
        self.tick(dict(ACTIVE, error="Microphone: disk full"))
        self.assertTrue(any("disk full" in msg for msg in self.headlines()))
        self.assertIs(self.watcher.ours, self.ours)

    def test_next_call_waits_for_previous_stop(self):
        second = watch["Call"]("huddle:team huddle", "Next")
        self.watcher.start_recording(second, {second.key})
        self.tick(ACTIVE)
        self.proc.Popen.assert_not_called()
        watch["current_windows"].return_value = [("1", "slack", "Team Huddle")]
        self.tick({"state": "transcribing", "recording_id": SESSION})
        self.proc.Popen.assert_called_once()
