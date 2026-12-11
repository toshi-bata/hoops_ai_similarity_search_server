"""SDK-free unit tests for the job store and async registration endpoints (PR B).

Covers:
  * JobStore persistence, TTL/count GC, cancellation, error capping
  * core.run_index_add_job progress, tuning, per-file failure accounting
  * worker auto-sizing and embed_shape_batch specifications
  * POST/GET/DELETE /similarity/index/{name}/jobs[...]
  * server_paths gating

Nothing here touches the SDK: add_to_index is replaced by a fake.
"""

import io
import json
import os
import pathlib
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import core
import jobs
import assembly
import index_registry
import storage
import config
import jobstore
from fastapi.testclient import TestClient


class _StoreBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.store = jobstore.JobStore(self.root, max_workers=1, ttl_seconds=3600)

    def tearDown(self):
        self.store.shutdown(wait=True)
        self._tmp.cleanup()


class TestJobRecords(_StoreBase):
    def test_create_returns_a_queued_record(self):
        rec = self.store.create(kind="index_add")
        self.assertEqual(rec["status"], jobstore.STATUS_QUEUED)

    def test_record_is_persisted_to_disk(self):
        rec = self.store.create(kind="index_add")
        self.assertTrue((self.root / f"{rec['job_id']}.json").is_file())

    def test_record_survives_a_new_store_instance(self):
        rec = self.store.create(kind="index_add", index_name="a")
        reopened = jobstore.JobStore(self.root)
        self.assertEqual(reopened.get(rec["job_id"])["index_name"], "a")

    def test_unknown_job_raises(self):
        with self.assertRaises(jobstore.JobNotFound):
            self.store.get("nope")

    def test_path_traversal_job_id_is_rejected(self):
        with self.assertRaises(jobstore.JobNotFound):
            self.store.get("../../etc/passwd")

    def test_update_merges_dict_sections(self):
        rec = self.store.create(kind="k")
        self.store.update(rec["job_id"], progress={"phase": "embedding"})
        got = self.store.get(rec["job_id"])["progress"]
        self.assertEqual(got["phase"], "embedding")
        self.assertEqual(got["done"], 0)

    def test_increment_progress_accumulates(self):
        rec = self.store.create(kind="k")
        self.store.increment_progress(rec["job_id"], done=3, errors=1)
        self.store.increment_progress(rec["job_id"], done=2)
        got = self.store.get(rec["job_id"])["progress"]
        self.assertEqual((got["done"], got["errors"]), (5, 1))

    def test_errors_are_capped(self):
        store = jobstore.JobStore(self.root, max_errors_per_job=3)
        rec = store.create(kind="k")
        store.append_errors(rec["job_id"], [{"file_id": str(i)} for i in range(10)])
        got = store.get(rec["job_id"])
        self.assertEqual(len(got["errors"]), 3)
        self.assertTrue(got["errors_truncated"])

    def test_appending_no_errors_is_a_noop(self):
        rec = self.store.create(kind="k")
        self.store.append_errors(rec["job_id"], [])
        self.assertFalse(self.store.get(rec["job_id"])["errors_truncated"])

    def test_list_is_newest_first_and_paginated(self):
        for _ in range(3):
            self.store.create(kind="k", index_name="i")
            time.sleep(0.01)
        page, total = self.store.list(kind="k", index_name="i", limit=2)
        self.assertEqual((len(page), total), (2, 3))

    def test_list_filters_by_index(self):
        self.store.create(kind="k", index_name="a")
        self.store.create(kind="k", index_name="b")
        _, total = self.store.list(kind="k", index_name="a")
        self.assertEqual(total, 1)



class TestWriteRetry(_StoreBase):
    """os.replace hits WinError 5 while a reader holds the record open."""

    def _flaky_replace(self, failures):
        real = os.replace
        calls = {"n": 0}

        def replace(src, dst):
            calls["n"] += 1
            if calls["n"] <= failures:
                raise PermissionError(13, "Access is denied", str(dst))
            return real(src, dst)

        return replace, calls

    def test_a_transient_sharing_violation_is_retried(self):
        rec = self.store.create(kind="k")
        replace, calls = self._flaky_replace(3)
        with patch.object(jobstore.os, "replace", replace), \
                patch.object(jobstore.time, "sleep") as sleep:
            self.store.update(rec["job_id"], summary={"added": 993})
        self.assertEqual(calls["n"], 4)
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(self.store.get(rec["job_id"])["summary"]["added"], 993)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_the_error_is_raised_once_the_attempts_run_out(self):
        rec = self.store.create(kind="k")
        limit = jobstore.JobStore._REPLACE_ATTEMPTS
        replace, calls = self._flaky_replace(limit)
        with patch.object(jobstore.os, "replace", replace), \
                patch.object(jobstore.time, "sleep"):
            with self.assertRaises(PermissionError):
                self.store.update(rec["job_id"], summary={"added": 993})
        self.assertEqual(calls["n"], limit)
        self.assertEqual(list(self.root.glob("*.tmp")), [])
        self.assertEqual(self.store.get(rec["job_id"])["summary"].get("added", 0), 0)


class TestJobExecution(_StoreBase):
    def _run(self, fn, timeout=5.0):
        rec = self.store.create(kind="k")
        self.store.submit(rec["job_id"], fn)
        deadline = time.time() + timeout
        while time.time() < deadline:
            got = self.store.get(rec["job_id"])
            if got["status"] in jobstore.TERMINAL_STATUSES:
                return got
            time.sleep(0.01)
        self.fail("job did not finish")

    def test_successful_job_is_done(self):
        self.assertEqual(self._run(lambda ctx: None)["status"], jobstore.STATUS_DONE)

    def test_failing_job_records_the_reason(self):
        def boom(ctx):
            raise ValueError("bad input")

        got = self._run(boom)
        self.assertEqual(got["status"], jobstore.STATUS_FAILED)
        self.assertIn("bad input", got["detail"])

    def test_total_seconds_is_recorded(self):
        self.assertIn("total_seconds", self._run(lambda ctx: None)["timings"])

    def test_context_reports_progress(self):
        def body(ctx):
            ctx.set_total(4)
            ctx.advance(done=4, errors=1)
            ctx.set_summary(added=3)

        got = self._run(body)
        self.assertEqual(got["progress"]["total"], 4)
        self.assertEqual(got["progress"]["errors"], 1)
        self.assertEqual(got["summary"]["added"], 3)

    def test_finished_at_is_set(self):
        self.assertIsNotNone(self._run(lambda ctx: None)["finished_at"])


class TestCancellation(_StoreBase):
    def test_queued_job_is_canceled_immediately(self):
        rec = self.store.create(kind="k")
        got = self.store.request_cancel(rec["job_id"])
        self.assertEqual(got["status"], jobstore.STATUS_CANCELED)

    def test_canceled_queued_job_never_runs(self):
        rec = self.store.create(kind="k")
        self.store.request_cancel(rec["job_id"])
        ran = []
        self.store.submit(rec["job_id"], lambda ctx: ran.append(1))
        time.sleep(0.2)
        self.assertEqual(ran, [])

    def test_running_job_stops_at_a_checkpoint(self):
        rec = self.store.create(kind="k")
        steps = []

        def body(ctx):
            for i in range(20):
                ctx.check_canceled()
                steps.append(i)
                if i == 2:
                    self.store.request_cancel(rec["job_id"])
                time.sleep(0.01)

        self.store.submit(rec["job_id"], body)
        deadline = time.time() + 5
        while time.time() < deadline:
            if self.store.get(rec["job_id"])["status"] in jobstore.TERMINAL_STATUSES:
                break
            time.sleep(0.01)
        got = self.store.get(rec["job_id"])
        self.assertEqual(got["status"], jobstore.STATUS_CANCELED)
        self.assertLess(len(steps), 20)

    def test_cancelling_a_finished_job_leaves_it_alone(self):
        rec = self.store.create(kind="k")
        self.store.update(rec["job_id"], status=jobstore.STATUS_DONE)
        got = self.store.request_cancel(rec["job_id"])
        self.assertEqual(got["status"], jobstore.STATUS_DONE)


class TestGarbageCollection(_StoreBase):
    def _aged(self, status, age_seconds):
        rec = self.store.create(kind="k")
        self.store.update(rec["job_id"], status=status)
        path = self.root / f"{rec['job_id']}.json"
        stamp = time.time() - age_seconds
        os.utime(path, (stamp, stamp))
        return rec["job_id"], path

    def test_old_terminal_records_are_removed(self):
        _, path = self._aged(jobstore.STATUS_DONE, 7200)
        self.store.collect_garbage()
        self.assertFalse(path.exists())

    def test_fresh_terminal_records_are_kept(self):
        _, path = self._aged(jobstore.STATUS_DONE, 10)
        self.store.collect_garbage()
        self.assertTrue(path.exists())

    def test_running_records_are_never_collected(self):
        _, path = self._aged(jobstore.STATUS_RUNNING, 999999)
        self.store.collect_garbage()
        self.assertTrue(path.exists())

    def test_queued_records_are_never_collected(self):
        _, path = self._aged(jobstore.STATUS_QUEUED, 999999)
        self.store.collect_garbage()
        self.assertTrue(path.exists())

    def test_zero_ttl_disables_the_age_sweep(self):
        store = jobstore.JobStore(self.root, ttl_seconds=0)
        rec = store.create(kind="k")
        store.update(rec["job_id"], status=jobstore.STATUS_DONE)
        path = self.root / f"{rec['job_id']}.json"
        stamp = time.time() - 999999
        os.utime(path, (stamp, stamp))
        store.collect_garbage()
        self.assertTrue(path.exists())

    def test_record_count_is_capped(self):
        store = jobstore.JobStore(self.root, max_records=2)
        for _ in range(5):
            rec = store.create(kind="k")
            store.update(rec["job_id"], status=jobstore.STATUS_DONE)
            time.sleep(0.01)
        store.collect_garbage()
        self.assertLessEqual(len(list(self.root.glob("*.json"))), 2)

    def test_corrupt_records_are_dropped(self):
        bad = self.root / "corrupt.json"
        self.root.mkdir(parents=True, exist_ok=True)
        bad.write_text("{ not json")
        self.store.collect_garbage()
        self.assertFalse(bad.exists())


class TestRecovery(_StoreBase):
    """A restart must not leave records claiming to be in progress forever."""

    def test_running_records_become_failed(self):
        rec = self.store.create(kind="k")
        self.store.update(rec["job_id"], status=jobstore.STATUS_RUNNING)
        reopened = jobstore.JobStore(self.root)
        self.assertEqual(reopened.recover_interrupted(), 1)
        self.assertEqual(reopened.get(rec["job_id"])["status"], jobstore.STATUS_FAILED)

    def test_queued_records_become_failed(self):
        rec = self.store.create(kind="k")
        jobstore.JobStore(self.root).recover_interrupted()
        self.assertEqual(self.store.get(rec["job_id"])["status"], jobstore.STATUS_FAILED)

    def test_recovered_records_explain_why(self):
        rec = self.store.create(kind="k")
        jobstore.JobStore(self.root).recover_interrupted()
        self.assertIn("Interrupted", self.store.get(rec["job_id"])["detail"])

    def test_finished_records_are_left_alone(self):
        rec = self.store.create(kind="k")
        self.store.update(rec["job_id"], status=jobstore.STATUS_DONE, detail="ok")
        jobstore.JobStore(self.root).recover_interrupted()
        got = self.store.get(rec["job_id"])
        self.assertEqual((got["status"], got["detail"]), (jobstore.STATUS_DONE, "ok"))

    def test_recovery_on_an_empty_store_is_a_noop(self):
        self.assertEqual(jobstore.JobStore(self.root / "none").recover_interrupted(), 0)


class _FakeCtx:
    """Records what a job body reports, without touching disk."""

    def __init__(self, cancel_after=None):
        self.job_id = "fakejob"
        self.phases = []
        self.total = 0
        self.done = 0
        self.errors = 0
        self.heavy = 0
        self.summary = {}
        self.timings = {}
        self.error_items = []
        self.on_progress = None
        self._checks = 0
        self._cancel_after = cancel_after

    def check_canceled(self):
        self._checks += 1
        if self._cancel_after is not None and self._checks > self._cancel_after:
            raise jobstore.JobCanceled("canceled")

    def set_phase(self, phase):
        self.phases.append(phase)

    def set_progress(self, **fields):
        # Mirrors JobContext.set_progress: absolute values merged in.
        if self.on_progress is not None:
            self.on_progress(**fields)
        self.heavy = fields.get("heavy", self.heavy)
        self.done = fields.get("done", self.done)
        self.errors = fields.get("errors", self.errors)
        if "phase" in fields:
            self.phases.append(fields["phase"])

    def set_total(self, total):
        self.total = total

    def advance(self, done=0, errors=0):
        self.done += done
        self.errors += errors

    def set_summary(self, **fields):
        self.summary.update(fields)

    def set_timings(self, **fields):
        self.timings.update(fields)

    def add_errors(self, errors):
        self.error_items.extend(errors)


class _FakeStore:
    """Just enough of JobStore for the job body's artefact directory."""

    def __init__(self, root):
        self.root = pathlib.Path(root)

    def artifacts_dir(self, job_id):
        return self.root / job_id


class TestRunIndexAddJob(unittest.TestCase):
    def setUp(self):
        self._orig = index_registry.add_to_index
        self._orig_store = jobs.get_index_job_store
        self._orig_heavy = storage.read_too_heavy_files
        self._orig_prewarm = assembly.prewarm_assembly_matcher
        self._tmp = tempfile.TemporaryDirectory()
        jobs.get_index_job_store = lambda: _FakeStore(self._tmp.name)
        # The SDK's side-effect log lands next to the job; never read the
        # developer's leftovers from the working directory.
        storage.read_too_heavy_files = lambda *a, **k: []
        self.prewarmed = []
        assembly.prewarm_assembly_matcher = lambda name: (
            self.prewarmed.append(name) or True
        )
        self.calls = []

    def tearDown(self):
        index_registry.add_to_index = self._orig
        jobs.get_index_job_store = self._orig_store
        storage.read_too_heavy_files = self._orig_heavy
        assembly.prewarm_assembly_matcher = self._orig_prewarm
        self._tmp.cleanup()

    def _fake(self, errors_for=(), detail="boom", progress=()):
        def add_to_index(
            name, file_ids, num_workers=None, time_limit=None,
            log_dir=None, progress_cb=None,
        ):
            self.calls.append(
                {
                    "files": list(file_ids),
                    "workers": num_workers,
                    "limit": time_limit,
                    "log_dir": log_dir,
                    "progress_cb": progress_cb,
                }
            )
            for tick in progress:
                progress_cb(*tick)
            errs = [{"file_id": f, "detail": detail} for f in file_ids if f in errors_for]
            return {
                "name": name,
                "added": len(file_ids) - len(errs),
                "updated": 0,
                "index_count": 99,
                "errors": errs,
            }

        index_registry.add_to_index = add_to_index

    def test_whole_input_goes_to_one_sdk_call(self):
        # Splitting into chunks re-spawns the worker pool and reloads the
        # checkpoint in every worker, which measured ~30% of total runtime.
        self._fake()
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", [str(i) for i in range(5)])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.calls[0]["files"]), 5)

    def test_total_and_done_match_the_input(self):
        self._fake()
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", [str(i) for i in range(5)])
        self.assertEqual((ctx.total, ctx.done), (5, 5))

    def test_failures_are_reported_per_file(self):
        self._fake(errors_for={"1", "3"})
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", [str(i) for i in range(5)])
        self.assertEqual(len(ctx.error_items), 2)
        self.assertEqual(ctx.summary["failed"], 2)
        self.assertEqual(ctx.errors, 2)

    def test_added_count_is_reported(self):
        self._fake()
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", [str(i) for i in range(5)])
        self.assertEqual(ctx.summary["added"], 5)

    def test_embed_time_is_recorded(self):
        self._fake()
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["a"])
        self.assertIn("embed_seconds", ctx.timings)

    def test_tuning_is_recorded_in_timings(self):
        self._fake()
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["a"], num_workers=3, time_limit=900)
        self.assertEqual(ctx.timings["num_workers"], 3)
        self.assertEqual(ctx.timings["time_limit"], 900)

    def test_explicit_tuning_reaches_the_sdk_call(self):
        self._fake()
        core.run_index_add_job(_FakeCtx(), "idx", ["a"], num_workers=3, time_limit=900)
        self.assertEqual(self.calls[0]["workers"], 3)
        self.assertEqual(self.calls[0]["limit"], 900)

    def test_explicit_tuning_is_not_clamped_by_the_cap(self):
        # The cap picks a safe default; it must not overrule a deliberate choice.
        self._fake()
        core.run_index_add_job(_FakeCtx(), "idx", ["a"], num_workers=12)
        self.assertEqual(self.calls[0]["workers"], 12)

    def test_workers_are_sized_automatically_when_unset(self):
        self._fake()
        core.run_index_add_job(_FakeCtx(), "idx", ["a"])
        self.assertGreaterEqual(self.calls[0]["workers"], 1)

    def test_cancellation_is_checked_before_embedding(self):
        self._fake()
        ctx = _FakeCtx(cancel_after=0)
        with self.assertRaises(jobstore.JobCanceled):
            core.run_index_add_job(ctx, "idx", [str(i) for i in range(10)])
        self.assertEqual(self.calls, [])

    def test_empty_input_finishes_cleanly(self):
        self._fake()
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", [])
        self.assertEqual(ctx.phases[-1], "done")


class TestFailureReporting(TestRunIndexAddJob):
    """The reason and retryable flag that let a client run its own retry pass."""

    def test_a_timeout_is_marked_retryable(self):
        self._fake(errors_for={"1"}, detail="Timeout (CUMULATIVE) after 120s")
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertTrue(ctx.error_items[0]["retryable"])
        self.assertEqual(ctx.summary["retryable"], 1)

    def test_a_cad_error_is_not_retryable(self):
        self._fake(errors_for={"1"}, detail="Failed to load: unsupported entity")
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertFalse(ctx.error_items[0]["retryable"])
        self.assertEqual(ctx.summary["retryable"], 0)

    def test_the_reason_is_preserved_verbatim(self):
        self._fake(errors_for={"1"}, detail="Failed to load: NoRootInModel")
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertEqual(ctx.error_items[0]["detail"], "Failed to load: NoRootInModel")

    def test_the_job_stays_a_single_sdk_call(self):
        # Without retry_timeouts the retry pass belongs to the client, so a
        # timeout must not make the server embed twice.
        self._fake(errors_for={"1"}, detail="Timeout (CUMULATIVE) after 120s")
        core.run_index_add_job(_FakeCtx(), "idx", ["0", "1"])
        self.assertEqual(len(self.calls), 1)

    def test_heavy_flagged_files_are_counted(self):
        storage.read_too_heavy_files = lambda *a, **k: ["C:/cad/big.stp"]
        self._fake()
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["a"])
        self.assertEqual(ctx.summary["heavy_flagged"], 1)
        self.assertEqual(ctx.heavy, 1)

    def test_a_log_dir_is_passed_so_the_heavy_log_can_be_read_back(self):
        self._fake()
        core.run_index_add_job(_FakeCtx(), "idx", ["a"])
        self.assertIsNotNone(self.calls[0]["log_dir"])

    def test_report_lists_the_three_groups(self):
        self._fake(errors_for={"1"})
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        text = (pathlib.Path(self._tmp.name) / ctx.job_id / "report.txt").read_text(
            encoding="utf-8"
        )
        for group in ("[ADDED]", "[FAILED]", "[HEAVY-FLAGGED]"):
            self.assertIn(group, text)
        self.assertTrue(ctx.summary.get("report"))

    def test_a_report_failure_does_not_fail_the_job(self):
        self._fake()
        jobs.get_index_job_store = lambda: _FakeStore(
            pathlib.Path(self._tmp.name) / "nope" / "\0bad"
        )
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["a"])
        self.assertEqual(ctx.phases[-1], "done")
        self.assertFalse(ctx.summary.get("report"))


    def _ctx_failing_summary(self, failures):
        ctx = _FakeCtx()
        real = ctx.set_summary
        left = {"n": failures}

        def set_summary(**fields):
            if self.calls and left["n"]:  # only once the files are in the index
                left["n"] -= 1
                raise PermissionError(13, "Access is denied", "job.json")
            real(**fields)

        ctx.set_summary = set_summary
        return ctx

    def test_a_record_write_failure_after_registration_is_retried(self):
        # Seen live: the summary write hit WinError 5 and the job ended
        # "failed" with added: 0 although the files were in the index.
        self._fake()
        ctx = self._ctx_failing_summary(1)
        with self.assertLogs(jobs.logger, level="WARNING"):
            core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertEqual(ctx.summary["added"], 2)
        self.assertEqual(ctx.phases[-1], "done")

    def test_a_record_write_that_keeps_failing_does_not_fail_the_job(self):
        self._fake()
        ctx = self._ctx_failing_summary(100)
        with self.assertLogs(jobs.logger, level="ERROR"):
            core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertEqual(ctx.phases[-1], "done")


class TestLiveProgress(TestRunIndexAddJob):
    """Counters parsed from the SDK's bar reach the job record while it runs."""

    def test_the_sdk_call_receives_a_progress_callback(self):
        self._fake()
        core.run_index_add_job(_FakeCtx(), "idx", ["0", "1"])
        self.assertIsNotNone(self.calls[0]["progress_cb"])

    def test_counters_advance_before_the_batch_ends(self):
        seen = []
        self._fake(progress=[("embedding", 1, 2, 0, 0)])
        ctx = _FakeCtx()
        ctx.on_progress = lambda **f: seen.append(dict(f))
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertIn(
            {"phase_done": 1, "phase_total": 2, "sdk_phase": "embedding",
             "done": 1, "errors": 0, "heavy": 0},
            seen,
        )

    def test_the_final_count_is_absolute_not_incremental(self):
        # The live callback already moved done/errors; the closing update must
        # set them, not add to them.
        self._fake(
            errors_for={"1"},
            progress=[("embedding", 1, 2, 0, 0), ("embedding", 2, 2, 1, 0)],
        )
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertEqual((ctx.done, ctx.errors), (2, 1))

    def test_the_heavy_fallback_is_surfaced_as_a_phase(self):
        self._fake(progress=[("heavy", 1, 2, 0, 1)])
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertIn("heavy", ctx.phases)

    def test_a_bar_total_never_overrides_the_submitted_count(self):
        # The bar counts whatever the SDK iterates; progress.total stays the
        # number of files the client submitted.
        self._fake(progress=[("embedding", 1, 999, 0, 0)])
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertEqual(ctx.total, 2)

    def test_the_heavy_bar_total_is_kept_as_phase_total(self):
        # hoops_ai 1.2: the retry of failed packs counts only those files.
        seen = []
        self._fake(progress=[("embedding", 4, 4, 1, 0), ("heavy", 1, 3, 1, 0)])
        ctx = _FakeCtx()
        ctx.on_progress = lambda **f: seen.append(dict(f))
        core.run_index_add_job(ctx, "idx", ["0", "1", "2", "3"])
        heavy = [f for f in seen if f.get("phase") == "heavy"]
        self.assertEqual((heavy[0]["done"], heavy[0]["phase_total"]), (1, 3))
        self.assertEqual(ctx.total, 4)

    def test_inference_batches_never_overwrite_the_file_count(self):
        seen = []
        self._fake(progress=[("embedding", 2, 2, 0, 0), ("inference", 1, 40, -1, -1)])
        ctx = _FakeCtx()
        ctx.on_progress = lambda **f: seen.append(dict(f))
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        inference = next(f for f in seen if f.get("phase") == "inference")
        self.assertNotIn("done", inference)
        self.assertEqual((inference["phase_done"], inference["phase_total"]), (1, 40))

    def test_phase_total_is_published_on_the_job_progress(self):
        from routers import index_jobs

        record = {"job_id": "j", "progress": {"phase": "heavy", "done": 1, "total": 4}}
        self.assertEqual(index_jobs._public_job(record).progress.phase_total, 0)
        record["progress"]["phase_total"] = 3
        self.assertEqual(index_jobs._public_job(record).progress.phase_total, 3)

    def test_every_bar_update_carries_the_sdk_phase(self):
        seen = []
        self._fake(progress=[("embedding", 2, 2, 0, 0), ("heavy", 1, 1, 0, 0),
                             ("inference", 1, 40, -1, -1)])
        ctx = _FakeCtx()
        ctx.on_progress = lambda **f: seen.append(dict(f))
        core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertEqual(
            [f["sdk_phase"] for f in seen if "sdk_phase" in f and "pass" not in f],
            ["embedding", "heavy", "inference"],
        )

    def test_sdk_phase_is_published_and_empty_on_an_older_record(self):
        from routers import index_jobs

        record = {"job_id": "j", "progress": {"phase": "retry", "done": 1, "total": 4}}
        self.assertEqual(index_jobs._public_job(record).progress.sdk_phase, "")
        record["progress"]["sdk_phase"] = "inference"
        self.assertEqual(index_jobs._public_job(record).progress.sdk_phase, "inference")


    def test_the_1_2_bar_sequence_records_inference(self):
        # Encoding -> one-by-one retry -> inference, as drawn on Windows,
        # through the real shim, _on_progress and a JobStore record on disk.
        lines = (
            "\rEncoding CAD packs: 100%|██████████| 994/994 "
            "[11:08<00:00,  1.49it/s, pool=1, errors=9, heavy=0]",
            "\rEncoding CAD packs:  50%|█████     | 4/8 "
            "[00:20<00:20,  5.00s/it, pool=1, errors=1, heavy=0]",
            "\rEncoding CAD packs: 100%|██████████| 8/8 "
            "[00:40<00:00,  5.00s/it, pool=1, errors=1, heavy=0]",
            "\rEmbedding bodies:   3%|▎         | 36/1268 [00:38<15:02,  1.36it/s]",
        )
        snapshots = []

        def add_to_index(name, file_ids, num_workers=None, time_limit=None,
                         log_dir=None, progress_cb=None):
            with index_registry.capture_embed_progress(progress_cb):
                for line in lines:
                    sys.stderr.write(line)
                    snapshots.append(dict(store.get(rec["job_id"])["progress"]))
            return {"name": name, "added": len(file_ids), "updated": 0,
                    "index_count": len(file_ids), "errors": []}

        index_registry.add_to_index = add_to_index
        with tempfile.TemporaryDirectory() as tmp:
            store = jobstore.JobStore(pathlib.Path(tmp))
            rec = store.create(kind="index_add")
            ctx = jobstore.JobContext(store, rec["job_id"])
            core.run_index_add_job(ctx, "idx", ["0", "1"])
        self.assertEqual(
            [s.get("sdk_phase") for s in snapshots],
            ["embedding", "heavy", "heavy", "inference"],
        )
        last = snapshots[-1]
        self.assertEqual(last["phase"], "inference")
        self.assertEqual((last["phase_done"], last["phase_total"]), (36, 1268))
        self.assertEqual(last["done"], 8)  # the file count is not overwritten


class TestSecondPass(unittest.TestCase):
    """retry_timeouts: Pass 2 over the retryable failures of Pass 1."""

    TIMEOUT = "Timeout (CUMULATIVE) after 120s"

    def setUp(self):
        self._orig = index_registry.add_to_index
        self._orig_store = jobs.get_index_job_store
        self._orig_heavy = storage.read_too_heavy_files
        self._orig_prewarm = assembly.prewarm_assembly_matcher
        self._orig_plan = index_registry.plan_embedding_run
        self._tmp = tempfile.TemporaryDirectory()
        jobs.get_index_job_store = lambda: _FakeStore(self._tmp.name)
        assembly.prewarm_assembly_matcher = lambda name: True
        index_registry.plan_embedding_run = lambda n=None: {
            "retry_pass": {"workers": 6, "time_limit": 1200}
        }
        self.calls = []
        self.heavy_reads = 0
        self.heavy_lines = []

        def read_heavy(*a, **k):
            self.heavy_reads += 1
            return list(self.heavy_lines)

        storage.read_too_heavy_files = read_heavy

    def tearDown(self):
        index_registry.add_to_index = self._orig
        jobs.get_index_job_store = self._orig_store
        storage.read_too_heavy_files = self._orig_heavy
        assembly.prewarm_assembly_matcher = self._orig_prewarm
        index_registry.plan_embedding_run = self._orig_plan
        self._tmp.cleanup()

    def _fake(self, first=None, second=None):
        """first / second: {file_id: detail} of the files that fail in that call."""
        plans = [first or {}, second or {}]

        def add_to_index(name, file_ids, num_workers=None, time_limit=None,
                         log_dir=None, progress_cb=None):
            fails = plans[min(len(self.calls), 1)]
            self.calls.append({"files": list(file_ids), "workers": num_workers,
                               "limit": time_limit})
            errs = [{"file_id": f, "detail": fails[f]} for f in file_ids if f in fails]
            return {"added": len(file_ids) - len(errs), "updated": 0,
                    "index_count": 50 + len(self.calls), "errors": errs}

        index_registry.add_to_index = add_to_index

    def _run(self, ids, ctx=None, **kw):
        ctx = ctx or _FakeCtx()
        core.run_index_add_job(ctx, "idx", ids, num_workers=4, time_limit=120, **kw)
        return ctx

    def _report(self, ctx):
        return (pathlib.Path(self._tmp.name) / ctx.job_id / "report.txt").read_text(
            encoding="utf-8")

    def test_without_the_flag_there_is_one_call_and_the_old_report(self):
        self._fake(first={"1": self.TIMEOUT})
        ctx = self._run(["0", "1"])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual([p["pass"] for p in ctx.summary["passes"]], [1])
        text = self._report(ctx)
        self.assertNotIn("# Pass", text)
        self.assertNotIn("[RECOVERED IN PASS 2]", text)

    def test_pass_two_retries_only_the_retryable_files(self):
        self._fake(first={"1": self.TIMEOUT, "2": "Failed to load: bad"})
        self._run(["0", "1", "2"], retry_timeouts=True)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[1]["files"], ["1"])

    def test_pass_two_uses_the_plan_and_never_more_workers_than_files(self):
        self._fake(first={"1": self.TIMEOUT, "2": self.TIMEOUT})
        self._run(["0", "1", "2"], retry_timeouts=True)
        self.assertEqual(self.calls[1]["workers"], 2)  # plan says 6, 2 files
        self.assertEqual(self.calls[1]["limit"], 1200)

    def test_explicit_retry_values_win(self):
        self._fake(first={"1": self.TIMEOUT, "2": self.TIMEOUT, "3": self.TIMEOUT})
        self._run(["0", "1", "2", "3"], retry_timeouts=True,
                  retry_workers=3, retry_time_limit=900)
        self.assertEqual((self.calls[1]["workers"], self.calls[1]["limit"]), (3, 900))

    def test_recovered_files_leave_the_failures_and_add_up(self):
        self._fake(first={"1": self.TIMEOUT, "2": self.TIMEOUT},
                   second={"2": self.TIMEOUT})
        ctx = self._run(["0", "1", "2"], retry_timeouts=True)
        s = ctx.summary
        self.assertEqual((s["added"], s["failed"], s["retryable"]), (2, 1, 1))
        self.assertEqual(s["index_count"], 52)
        self.assertEqual([e["file_id"] for e in ctx.error_items], ["2"])
        self.assertIn("time_limit=1200s", ctx.error_items[0]["detail"])
        p1, p2 = s["passes"]
        self.assertEqual((p1["pass"], p1["submitted"], p1["added"], p1["failed"]), (1, 3, 1, 2))
        self.assertEqual((p2["pass"], p2["submitted"], p2["added"], p2["failed"]), (2, 2, 1, 1))
        self.assertEqual((ctx.total, ctx.done, ctx.errors), (3, 3, 1))

    def test_the_report_lists_passes_and_recovered_files(self):
        self._fake(first={"1": self.TIMEOUT, "2": self.TIMEOUT},
                   second={"2": self.TIMEOUT})
        text = self._report(self._run(["0", "1", "2"], retry_timeouts=True))
        self.assertIn("# Pass 1: workers=4 time_limit=120s submitted=3 added=1", text)
        self.assertIn("# Pass 2: workers=2 time_limit=1200s submitted=2 added=1", text)
        recovered = text.split("[RECOVERED IN PASS 2]")[1].split("[FAILED]")[0]
        self.assertIn("\n1\n", recovered)
        added = text.split("[ADDED]")[1].split("[RECOVERED")[0]
        self.assertIn("\n1\n", added)
        self.assertIn("RETRYABLE\t2", text.split("[FAILED]")[1])

    def test_pass_two_keeps_phase_retry_and_reports_the_sdk_phase(self):
        # Pass 2 runs the SDK's whole pipeline again; its stages reach
        # sdk_phase while phase stays "retry".
        bars = [
            [("embedding", 3, 3, 1, 0)],
            [("embedding", 1, 1, 0, 0), ("inference", 1, 4, -1, -1)],
        ]

        def add_to_index(name, file_ids, num_workers=None, time_limit=None,
                         log_dir=None, progress_cb=None):
            n = len(self.calls)
            self.calls.append({"files": list(file_ids)})
            for bar in bars[n]:
                progress_cb(*bar)
            errs = [{"file_id": "1", "detail": self.TIMEOUT}] if n == 0 else []
            return {"added": len(file_ids) - len(errs), "updated": 0,
                    "index_count": 50, "errors": errs}

        index_registry.add_to_index = add_to_index
        seen = []
        ctx = _FakeCtx()
        ctx.on_progress = lambda **f: seen.append(dict(f))
        self._run(["0", "1", "2"], ctx=ctx, retry_timeouts=True)
        start = next(i for i, f in enumerate(seen) if f.get("pass") == 2)
        self.assertEqual(seen[start]["sdk_phase"], "")
        pass2 = seen[start + 1:]
        self.assertEqual([f["sdk_phase"] for f in pass2 if "sdk_phase" in f],
                         ["embedding", "inference"])
        self.assertFalse(any("phase" in f for f in pass2))
        self.assertEqual(ctx.phases.count("inference"), 0)

    def test_no_retryable_files_means_no_pass_two(self):
        self._fake(first={"1": "Failed to load: bad"})
        ctx = self._run(["0", "1"], retry_timeouts=True)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(ctx.summary["passes"]), 1)

    def test_cancellation_is_checked_before_pass_two(self):
        self._fake(first={"1": self.TIMEOUT})
        # One check happens before Pass 1; the second is Pass 2's.
        ctx = _FakeCtx(cancel_after=1)
        with self.assertRaises(jobstore.JobCanceled):
            self._run(["0", "1"], ctx=ctx, retry_timeouts=True)
        self.assertEqual(len(self.calls), 1)
        # Pass 1's outcome is kept even though the job ends canceled.
        self.assertEqual(ctx.summary["added"], 1)
        self.assertEqual([e["file_id"] for e in ctx.error_items], ["1"])

    def test_too_heavy_log_is_read_after_each_pass(self):
        self._fake(first={"1": self.TIMEOUT})
        self.heavy_lines = ["C:/cad/big.stp"]
        ctx = self._run(["0", "1"], retry_timeouts=True)
        self.assertEqual(self.heavy_reads, 2)
        self.assertEqual(ctx.summary["heavy_flagged"], 1)  # same file, listed once

    def test_the_retry_phase_and_pass_are_reported(self):
        self._fake(first={"1": self.TIMEOUT})
        ctx = self._run(["0", "1"], retry_timeouts=True)
        self.assertIn("retry", ctx.phases)

    def test_the_request_defaults_to_one_pass(self):
        from routers.index_jobs import IndexAddJobRequest

        req = IndexAddJobRequest(file_ids=["a"])
        self.assertEqual((req.retry_timeouts, req.retry_workers, req.retry_time_limit),
                         (False, None, None))
        self.assertEqual(IndexAddJobRequest(retry_workers=3).retry_workers, 3)

    def test_pass_two_failing_outright_keeps_pass_ones_results(self):
        self._fake(first={"1": self.TIMEOUT})

        first = index_registry.add_to_index

        def boom(*a, **k):
            if self.calls:
                raise RuntimeError("pool died")
            return first(*a, **k)

        index_registry.add_to_index = boom
        ctx = self._run(["0", "1"], retry_timeouts=True)
        self.assertEqual((ctx.summary["added"], ctx.summary["failed"]), (1, 1))
        self.assertIn("error", ctx.summary["passes"][1])


class TestMatcherPrewarm(TestRunIndexAddJob):
    """A finished job hands the assembly matcher rebuild to the background.

    The job writes the index, which invalidates the cached matcher; rebuilding
    it costs a k-means over every body vector, and on a shared server that cost
    would land on whoever searches next rather than on whoever indexed.
    """

    def test_a_successful_job_asks_for_a_rebuild(self):
        self._fake()
        core.run_index_add_job(_FakeCtx(), "idx", ["0", "1"])
        self.assertEqual(self.prewarmed, ["idx"])

    def test_it_runs_after_the_job_is_marked_done(self):
        # The rebuild must not delay the job's own completion.
        seen = []
        self._fake()
        assembly.prewarm_assembly_matcher = lambda name: seen.append(list(ctx.phases))
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0"])
        self.assertEqual(seen[0][-1], "done")

    def test_a_job_that_changed_nothing_asks_for_no_rebuild(self):
        # Every file failed, so the index is untouched and the cached matcher
        # is still valid.
        self._fake(errors_for={"0", "1"})
        core.run_index_add_job(_FakeCtx(), "idx", ["0", "1"])
        self.assertEqual(self.prewarmed, [])

    def test_empty_input_asks_for_no_rebuild(self):
        self._fake()
        core.run_index_add_job(_FakeCtx(), "idx", [])
        self.assertEqual(self.prewarmed, [])

    def test_a_prewarm_failure_does_not_fail_the_job(self):
        self._fake()
        assembly.prewarm_assembly_matcher = lambda name: (_ for _ in ()).throw(
            RuntimeError("boom")
        )
        ctx = _FakeCtx()
        core.run_index_add_job(ctx, "idx", ["0"])
        self.assertEqual(ctx.summary["added"], 1)
        self.assertEqual(ctx.phases[-1], "done")


class TestFailureClassification(unittest.TestCase):
    def test_a_timeout_is_retryable(self):
        out = core.annotate_failures(
            [{"file_id": "a", "detail": "Timeout (CUMULATIVE) after 120s"}]
        )
        self.assertTrue(out[0]["retryable"])

    def test_an_unknown_reason_is_retryable(self):
        # Safer direction: a file that may just be slow gets its second chance.
        out = core.annotate_failures(
            [{"file_id": "a", "detail": core._EMBED_ERROR_DEFAULT}]
        )
        self.assertTrue(out[0]["retryable"])

    def test_a_cad_error_is_permanent(self):
        out = core.annotate_failures(
            [{"file_id": "a", "detail": "Failed to load: unsupported entity"}]
        )
        self.assertFalse(out[0]["retryable"])

    def test_an_empty_reason_falls_back_to_the_placeholder(self):
        out = core.annotate_failures([{"file_id": "a", "detail": ""}])
        self.assertEqual(out[0]["detail"], core._EMBED_ERROR_DEFAULT)
        self.assertTrue(out[0]["retryable"])

    def test_the_input_is_not_modified(self):
        errors = [{"file_id": "a", "detail": "Timeout"}]
        core.annotate_failures(errors)
        self.assertNotIn("retryable", errors[0])


class TestArtefactReaders(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = pathlib.Path(self._tmp.name)
        # Both readers fall back to the process working directory, so run from
        # an empty one: a real error_summary.json left in the repo by a live
        # server run must not leak into these assertions.
        self._cwd = os.getcwd()
        self._cwd_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._cwd_tmp.cleanup)
        # Register the chdir-restore BEFORE changing directory: if setUp raises
        # after this point, tearDown would never run, so the cleanup must be a
        # registered callback (#61). addCleanup is LIFO, so os.chdir restores
        # the directory before _cwd_tmp is removed -- required on Windows, where
        # a directory cannot be deleted while it is the working directory.
        self.addCleanup(os.chdir, self._cwd)
        os.chdir(self._cwd_tmp.name)

    def test_a_missing_log_is_not_an_error(self):
        self.assertEqual(storage.read_too_heavy_files(self.dir), [])

    def test_too_heavy_log_skips_comments_and_blanks(self):
        (self.dir / "too_heavy_files.log").write_text(
            "# Heavy Files (1 worker)\n\nC:/cad/big.stp\n", encoding="utf-8"
        )
        self.assertEqual(storage.read_too_heavy_files(self.dir), ["C:/cad/big.stp"])

    def _write_summary(self, payload):
        (self.dir / "error_summary.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def test_error_summary_maps_each_path_to_its_reason(self):
        self._write_summary(
            [
                {"item_index": 0, "item": "C:/cad/a.stp", "error": "Timeout (CUMULATIVE)"},
                {"item_index": 1, "item": "C:/cad/b.stp", "error": "NoRootInModel"},
            ]
        )
        reasons = core.read_error_summary_reasons(self.dir, newer_than=0)
        self.assertEqual(reasons[core._norm_path_key("C:/cad/a.stp")], "Timeout (CUMULATIVE)")
        self.assertEqual(reasons[core._norm_path_key("C:/cad/b.stp")], "NoRootInModel")

    def test_error_summary_1_2_maps_every_path_of_a_pack_to_its_reason(self):
        # hoops_ai 1.2: "item" is {"cad_paths": [...]} (one failed pack).
        self._write_summary(
            [
                {
                    "item_index": 67,
                    "item": {"cad_paths": ["C:\\cad\\a.stp", "C:\\cad\\b.stp"]},
                    "error": "Timeout (CUMULATIVE): item exceeded time_limit_s=120.0s\nTraceback",
                },
                {"item_index": 68, "item": {"cad_paths": []}, "error": "empty pack"},
                {"item_index": 69, "item": {"other": "x"}, "error": "no paths"},
            ]
        )
        reasons = core.read_error_summary_reasons(self.dir, newer_than=0)
        want = "Timeout (CUMULATIVE): item exceeded time_limit_s=120.0s"
        self.assertEqual(
            reasons,
            {core._norm_path_key("C:/cad/a.stp"): want, core._norm_path_key("C:/cad/b.stp"): want},
        )

    def test_error_summary_mixes_1_1_and_1_2_items(self):
        self._write_summary(
            [
                {"item": "C:/cad/a.stp", "error": "NoRootInModel"},
                {"item": {"cad_paths": ["C:/cad/b.stp"]}, "error": "Timeout (CUMULATIVE)"},
            ]
        )
        reasons = core.read_error_summary_reasons(self.dir, newer_than=0)
        self.assertEqual(reasons[core._norm_path_key("C:/cad/a.stp")], "NoRootInModel")
        self.assertEqual(reasons[core._norm_path_key("C:/cad/b.stp")], "Timeout (CUMULATIVE)")

    def test_error_summary_matches_across_slash_direction_and_case(self):
        # The SDK writes its own spelling of the path; ours comes from pathlib.
        self._write_summary([{"item": "C:\\CAD\\A.stp", "error": "boom"}])
        reasons = core.read_error_summary_reasons(self.dir, newer_than=0)
        self.assertEqual(reasons.get(core._norm_path_key("c:/cad/a.stp")), "boom")

    def test_error_summary_keeps_only_the_first_reason_line(self):
        self._write_summary([{"item": "C:/cad/a.stp", "error": "boom\nTraceback..."}])
        reasons = core.read_error_summary_reasons(self.dir, newer_than=0)
        self.assertEqual(reasons[core._norm_path_key("C:/cad/a.stp")], "boom")

    def test_a_stale_error_summary_is_ignored(self):
        # Written before this batch started, so it describes a previous run.
        self._write_summary([{"item": "C:/cad/a.stp", "error": "boom"}])
        self.assertEqual(
            core.read_error_summary_reasons(self.dir, newer_than=time.time() + 3600), {}
        )

    def test_a_malformed_error_summary_is_not_fatal(self):
        (self.dir / "error_summary.json").write_text("{not json", encoding="utf-8")
        with self.assertLogs(index_registry.logger, level="WARNING"):
            reasons = core.read_error_summary_reasons(self.dir, newer_than=0)
        self.assertEqual(reasons, {})


class TestProgressShim(unittest.TestCase):
    """The tqdm-parsing stderr shim ported from hoops_ai_native_bridge."""

    _BAR = (
        "Computing embeddings:  70%|####| 28/40 "
        "[01:06<00:22,  1.84s/it, pool=1, errors=18, heavy=2]"
    )

    def test_a_bar_line_is_parsed_into_counters(self):
        seen = []
        with core.capture_embed_progress(lambda *a: seen.append(a)) as live:
            self.assertTrue(live)
            sys.stderr.write(self._BAR)
        self.assertEqual(seen, [("embedding", 28, 40, 18, 2)])

    def test_the_heavy_fallback_phase_is_recognised(self):
        seen = []
        with core.capture_embed_progress(lambda *a: seen.append(a)):
            sys.stderr.write("Heavy Files (1 worker): 1/3 [00:10<00:20]")
        self.assertEqual(seen[0][0], "heavy")

    def test_a_repeated_bar_is_reported_once(self):
        seen = []
        with core.capture_embed_progress(lambda *a: seen.append(a)):
            sys.stderr.write(self._BAR)
            sys.stderr.write(self._BAR)
        self.assertEqual(len(seen), 1)

    def test_unrelated_output_is_not_parsed(self):
        seen = []
        with core.capture_embed_progress(lambda *a: seen.append(a)):
            sys.stderr.write("INFO: loaded 3/4 modules\n")
        self.assertEqual(seen, [])

    def test_writes_are_mirrored_to_the_real_stderr(self):
        real, buf = sys.stderr, io.StringIO()
        sys.stderr = buf
        try:
            with core.capture_embed_progress(lambda *a: None):
                sys.stderr.write(self._BAR)
        finally:
            sys.stderr = real
        self.assertIn("28/40", buf.getvalue())

    def test_it_claims_to_be_a_tty_so_tqdm_emits_updates(self):
        with core.capture_embed_progress(lambda *a: None):
            self.assertTrue(sys.stderr.isatty())

    def test_a_failing_callback_never_breaks_the_run(self):
        def boom(*_a):
            raise RuntimeError("callback exploded")

        with core.capture_embed_progress(boom):
            sys.stderr.write(self._BAR)

    def test_stderr_is_restored_even_on_an_exception(self):
        real = sys.stderr
        with self.assertRaises(ValueError):
            with core.capture_embed_progress(lambda *a: None):
                raise ValueError("boom")
        self.assertIs(sys.stderr, real)

    def test_without_a_callback_the_bar_stays_off(self):
        real = sys.stderr
        with core.capture_embed_progress(None) as live:
            self.assertFalse(live)
            self.assertIs(sys.stderr, real)

    def test_a_second_concurrent_run_reports_nothing_rather_than_wrongly(self):
        # sys.stderr is process-global; two runs would interleave into one bar.
        with core.capture_embed_progress(lambda *a: None):
            with self.assertLogs(index_registry.logger, level="WARNING"):
                with core.capture_embed_progress(lambda *a: None) as live:
                    self.assertFalse(live)

    # hoops_ai 1.2 bars, fed straight into the shim with a fake report.
    def _feed(self, *lines):
        seen = []
        shim = core._TqdmProgressStderr(None, lambda *a: seen.append(a))
        for line in lines:
            shim.write(line)
        return seen

    def test_both_encoding_cad_labels_report_embedding(self):
        for label in ("Encoding CAD packs", "Encoding CAD data"):
            with self.subTest(label=label):
                seen = self._feed(f"{label}:  20%|##| 10/50 [00:10<00:40, pool=4, errors=1, heavy=0]")
                self.assertEqual(seen, [("embedding", 10, 50, 1, 0)])

    def test_a_second_encoding_cad_bar_after_completion_is_heavy(self):
        seen = self._feed(
            "Encoding CAD packs:  50%|#| 25/50 [pool=4, errors=0, heavy=0]",
            "Encoding CAD packs: 100%|##| 50/50 [pool=4, errors=3, heavy=0]",
            "Encoding CAD packs:   0%|| 0/3 [pool=1, errors=0, heavy=0]",
            "Encoding CAD packs:  33%|#| 1/3 [pool=1, errors=0, heavy=0]",
        )
        self.assertEqual(
            [s[:3] for s in seen],
            [("embedding", 25, 50), ("embedding", 50, 50), ("heavy", 0, 3), ("heavy", 1, 3)],
        )

    def test_retry_state_starts_fresh_for_every_run(self):
        first = self._feed(
            "Encoding CAD data: 50/50 [errors=0]", "Encoding CAD data: 0/2 [errors=0]"
        )
        self.assertEqual(first[-1][0], "heavy")
        self.assertEqual(self._feed("Encoding CAD data: 0/2 [errors=0]")[0][0], "embedding")

    def test_embedding_bodies_is_reported_as_inference(self):
        seen = self._feed(
            "Encoding CAD packs: 100%|##| 50/50 [pool=4, errors=0, heavy=0]",
            "Embedding bodies:   3%|#| 12/400 [00:30<16:10]",
        )
        self.assertEqual(seen[-1], ("inference", 12, 400, -1, -1))

    def test_inference_after_the_retry_bar_is_still_inference(self):
        seen = self._feed(
            "Encoding CAD packs: 50/50 [errors=3]",
            "Encoding CAD packs: 0/3 [errors=0]",
            "Embedding bodies: 1/2 [00:01<00:01]",
        )
        self.assertEqual([s[0] for s in seen], ["embedding", "heavy", "inference"])

    def test_computing_embeddings_and_heavy_files_unchanged(self):
        seen = self._feed(self._BAR, "Heavy Files (1 worker): 1/3 [00:10<00:20]")
        self.assertEqual(seen[0], ("embedding", 28, 40, 18, 2))
        self.assertEqual(seen[1][:3], ("heavy", 1, 3))


class TestWorkerSizing(unittest.TestCase):
    _VARS = (
        "HOOPS_AI_MAX_WORKERS",
        "HOOPS_AI_MODEL_FOOTPRINT_MB",
        "HOOPS_AI_MIN_FILES_PARALLEL",
        "HOOPS_AI_EMBED_TIME_LIMIT",
    )

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in self._VARS}
        for k in self._VARS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_small_batches_are_still_parallel(self):
        # A file-count threshold judges by count, not by work: a handful of
        # heavy assemblies is measurably faster on several workers. Only the
        # file count itself bounds the pool, so no worker sits idle.
        self.assertEqual(core.compute_auto_workers(1), 1)
        self.assertGreaterEqual(core.compute_auto_workers(6), 1)

    def test_workers_never_exceed_the_file_count(self):
        os.environ["HOOPS_AI_MAX_WORKERS"] = "16"
        self.assertLessEqual(core.compute_auto_workers(3), 3)

    def test_min_files_parallel_still_forces_sequential_when_set(self):
        os.environ["HOOPS_AI_MIN_FILES_PARALLEL"] = "32"
        self.assertEqual(core.compute_auto_workers(10), 1)

    def test_auto_workers_never_exceeds_the_cap(self):
        os.environ["HOOPS_AI_MAX_WORKERS"] = "2"
        self.assertLessEqual(core.compute_auto_workers(1000), 2)

    def test_auto_workers_is_at_least_one(self):
        try:
            import psutil  # noqa: F401
        except ImportError:
            self.skipTest("psutil unavailable: the RAM cap is not applied")
        os.environ["HOOPS_AI_MODEL_FOOTPRINT_MB"] = "1000000"
        self.assertEqual(core.compute_auto_workers(1000), 1)

    def test_auto_workers_survives_a_missing_ram_probe(self):
        # Without psutil the count falls back to the core/cap bound rather than
        # raising or returning 0.
        self.assertGreaterEqual(core.compute_auto_workers(1000), 1)

    def test_auto_workers_survives_a_missing_psutil(self):
        # psutil is optional on purpose (it is not a declared dependency), and
        # it is now asked for twice: once for the physical core count and once
        # for free RAM. Blocking the import exercises both fallbacks -- the
        # halved logical count and the "size by cores only" path -- which is
        # the configuration most deployments without psutil actually run.
        # The number itself is machine-dependent, so only the contract is
        # asserted: a usable count, no exception.
        saved = sys.modules.get("psutil", "absent")
        sys.modules["psutil"] = None  # makes `import psutil` raise ImportError
        try:
            self.assertGreaterEqual(core.compute_auto_workers(1000), 1)
            self.assertEqual(core.compute_auto_workers(1), 1)
        finally:
            if saved == "absent":
                sys.modules.pop("psutil", None)
            else:
                sys.modules["psutil"] = saved

    def test_time_limit_defaults_to_sdk_default(self):
        self.assertEqual(core.embed_time_limit(), 0)

    def test_time_limit_is_overridable(self):
        os.environ["HOOPS_AI_EMBED_TIME_LIMIT"] = "600"
        self.assertEqual(core.embed_time_limit(), 600)

    def test_specifications_always_request_images(self):
        specs = core.build_embed_specifications(pathlib.Path("imgs"))
        self.assertTrue(specs["generate_images"])
        self.assertEqual(specs["images_out_dir"], "imgs")

    def test_no_time_limit_keys_when_unset(self):
        specs = core.build_embed_specifications(pathlib.Path("imgs"))
        self.assertNotIn("time_limit_overall", specs)

    def test_all_four_time_limit_keys_are_set(self):
        # time_limit_overall governs the per-item cumulative timeout; setting
        # only the size buckets leaves heavy files killed at the 120 s default.
        specs = core.build_embed_specifications(pathlib.Path("imgs"), 900)
        for key in (
            "time_limit_overall",
            "time_limit_small",
            "time_limit_medium",
            "time_limit_large",
        ):
            self.assertEqual(specs[key], 900.0)


class TestJobSettings(unittest.TestCase):
    _VARS = (
        "HOOPS_AI_JOB_MAX_CONCURRENCY",
        "HOOPS_AI_JOB_TTL_DAYS",
        "HOOPS_AI_JOB_MAX_RECORDS",
        "HOOPS_AI_ALLOW_SERVER_PATHS",
    )

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in self._VARS}
        for k in self._VARS:
            os.environ.pop(k, None)
        self._read_env = config.read_env_file
        config.read_env_file = lambda: {}

    def tearDown(self):
        config.read_env_file = self._read_env
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_jobs_are_serialised_by_default(self):
        # Worker memory, the per-process error_summary.json, and the
        # process-wide stderr shim all break under concurrency.
        self.assertEqual(core.job_max_concurrency(), 1)

    def test_concurrency_is_overridable(self):
        os.environ["HOOPS_AI_JOB_MAX_CONCURRENCY"] = "4"
        self.assertEqual(core.job_max_concurrency(), 4)

    def test_ttl_defaults_to_seven_days(self):
        self.assertEqual(core.job_ttl_seconds(), 7 * 86400)

    def test_ttl_is_overridable(self):
        os.environ["HOOPS_AI_JOB_TTL_DAYS"] = "2"
        self.assertEqual(core.job_ttl_seconds(), 2 * 86400)

    def test_max_records_default(self):
        self.assertEqual(core.job_max_records(), 1000)

    def test_server_paths_are_disabled_by_default(self):
        self.assertFalse(core.server_paths_enabled())

    def test_server_paths_can_be_enabled(self):
        os.environ["HOOPS_AI_ALLOW_SERVER_PATHS"] = "true"
        self.assertTrue(core.server_paths_enabled())

    def test_server_paths_reject_when_disabled(self):
        with self.assertRaises(PermissionError):
            core.resolve_server_paths(["C:/whatever.stp"])


class TestJobEndpoints(unittest.TestCase):
    """End-to-end through TestClient with add_to_index faked out."""

    def setUp(self):
        import main

        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.store_dir = self.root / "cad"
        self.store_dir.mkdir()

        self._saved = {
            "add_to_index": index_registry.add_to_index,
            "job_store": jobs._index_job_store,
            "shared": storage.get_CAD_shared_dir,
            "faiss": index_registry._index_faiss_path,
            "schema": index_registry._load_index_schema,
            "read_env": config.read_env_file,
        }
        # The repository .env belongs to the developer running the suite; a test
        # must not change behaviour because a local file happens to enable a
        # feature (server_paths in particular). Importing main also copies .env
        # into os.environ, so both sources have to be neutralised.
        config.read_env_file = lambda: {}
        self._saved_env = os.environ.pop("HOOPS_AI_ALLOW_SERVER_PATHS", None)
        jobs._index_job_store = jobstore.JobStore(
            self.root / "jobs", max_workers=1, ttl_seconds=3600
        )
        storage.get_CAD_shared_dir = lambda: self.store_dir
        index_registry._index_faiss_path = lambda name: self.root / f"{name}.faiss"
        (self.root / "idx.faiss").write_bytes(b"")
        (self.root / "legacy.faiss").write_bytes(b"")
        index_registry._load_index_schema = lambda name: {
            "schema_version": 1 if name == "legacy" else 2,
        }
        index_registry.add_to_index = lambda name, file_ids, **kwargs: {
            "name": name, "added": len(file_ids), "updated": 0,
            "index_count": len(file_ids), "errors": [],
        }
        self.client = TestClient(main.app)

        self.file_id = "a" * 64
        (self.store_dir / f"{self.file_id}_part.stp").write_bytes(b"cad")

    def tearDown(self):
        jobs._index_job_store.shutdown(wait=True)
        index_registry.add_to_index = self._saved["add_to_index"]
        jobs._index_job_store = self._saved["job_store"]
        storage.get_CAD_shared_dir = self._saved["shared"]
        index_registry._index_faiss_path = self._saved["faiss"]
        index_registry._load_index_schema = self._saved["schema"]
        config.read_env_file = self._saved["read_env"]
        if self._saved_env is None:
            os.environ.pop("HOOPS_AI_ALLOW_SERVER_PATHS", None)
        else:
            os.environ["HOOPS_AI_ALLOW_SERVER_PATHS"] = self._saved_env
        self._tmp.cleanup()

    def _wait(self, name, job_id, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            body = self.client.get(f"/similarity/index/{name}/jobs/{job_id}").json()
            if body["status"] in jobstore.TERMINAL_STATUSES:
                return body
            time.sleep(0.02)
        self.fail("job did not finish")

    def test_create_returns_202_with_a_job_id(self):
        r = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        )
        self.assertEqual(r.status_code, 202)
        self.assertTrue(r.json()["job_id"])

    def test_job_runs_to_completion(self):
        job_id = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        ).json()["job_id"]
        body = self._wait("idx", job_id)
        self.assertEqual(body["status"], "done")
        self.assertEqual(body["summary"]["added"], 1)

    def test_a_finished_job_advertises_and_serves_its_report(self):
        job_id = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        ).json()["job_id"]
        body = self._wait("idx", job_id)
        self.assertEqual(
            body["report_url"], f"/similarity/index/idx/jobs/{job_id}/report"
        )
        r = self.client.get(body["report_url"])
        self.assertEqual(r.status_code, 200)
        self.assertIn("[ADDED]", r.text)

    def test_report_for_an_unknown_job_is_404(self):
        r = self.client.get("/similarity/index/idx/jobs/deadbeef/report")
        self.assertEqual(r.status_code, 404)

    def test_a_jobs_artifacts_are_removed_with_its_record(self):
        job_id = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        ).json()["job_id"]
        self._wait("idx", job_id)
        artifacts = jobs._index_job_store.artifacts_dir(job_id)
        self.assertTrue(artifacts.is_dir())
        jobs._index_job_store.collect_garbage(now=time.time() + 10 * 3600)
        self.assertFalse(artifacts.exists())

    def test_unknown_file_id_is_reported_not_silently_dropped(self):
        r = self.client.post(
            "/similarity/index/idx/jobs/add",
            json={"file_ids": [self.file_id, "b" * 64]},
        )
        body = r.json()
        self.assertEqual(body["accepted"], 1)
        self.assertEqual(len(body["errors"]), 1)

    def test_all_inputs_invalid_is_422(self):
        r = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": ["b" * 64]}
        )
        self.assertEqual(r.status_code, 422)

    def test_empty_request_is_422(self):
        r = self.client.post("/similarity/index/idx/jobs/add", json={})
        self.assertEqual(r.status_code, 422)

    def test_duplicate_ids_are_collapsed(self):
        r = self.client.post(
            "/similarity/index/idx/jobs/add",
            json={"file_ids": [self.file_id, self.file_id]},
        )
        self.assertEqual(r.json()["accepted"], 1)

    def test_unknown_index_is_404(self):
        r = self.client.post(
            "/similarity/index/missing/jobs/add", json={"file_ids": [self.file_id]}
        )
        self.assertEqual(r.status_code, 404)

    def test_legacy_schema_index_is_409(self):
        r = self.client.post(
            "/similarity/index/legacy/jobs/add", json={"file_ids": [self.file_id]}
        )
        self.assertEqual(r.status_code, 409)

    def test_server_paths_are_403_by_default(self):
        r = self.client.post(
            "/similarity/index/idx/jobs/add",
            json={"server_paths": ["C:/whatever.stp"]},
        )
        self.assertEqual(r.status_code, 403)

    def test_status_of_unknown_job_is_404(self):
        r = self.client.get("/similarity/index/idx/jobs/deadbeef")
        self.assertEqual(r.status_code, 404)

    def test_job_of_another_index_is_404(self):
        job_id = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        ).json()["job_id"]
        self._wait("idx", job_id)
        r = self.client.get(f"/similarity/index/other/jobs/{job_id}")
        self.assertEqual(r.status_code, 404)

    def test_list_returns_the_job(self):
        job_id = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        ).json()["job_id"]
        self._wait("idx", job_id)
        body = self.client.get("/similarity/index/idx/jobs").json()
        self.assertEqual(body["total"], 1)
        self.assertEqual(body["jobs"][0]["job_id"], job_id)

    def test_cancel_returns_the_record(self):
        job_id = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        ).json()["job_id"]
        r = self.client.delete(f"/similarity/index/idx/jobs/{job_id}")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["cancel_requested"] or r.json()["status"] in
                        ("canceled", "done", "running"))

    def test_cancel_of_unknown_job_is_404(self):
        r = self.client.delete("/similarity/index/idx/jobs/deadbeef")
        self.assertEqual(r.status_code, 404)

    def test_response_has_no_private_fields(self):
        job_id = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        ).json()["job_id"]
        body = self._wait("idx", job_id)
        self.assertFalse([k for k in body if k.startswith("_")])

    def test_timings_include_total_seconds(self):
        job_id = self.client.post(
            "/similarity/index/idx/jobs/add", json={"file_ids": [self.file_id]}
        ).json()["job_id"]
        body = self._wait("idx", job_id)
        self.assertIn("total_seconds", body["timings"])
        self.assertIn("embed_seconds", body["timings"])


class TestExistingEndpointsUnchanged(unittest.TestCase):
    """The synchronous /index/add contract must not move: MCPServer uses it."""

    def _paths(self):
        import main

        return set(TestClient(main.app).get("/openapi.json").json()["paths"])

    def test_sync_add_route_still_exists(self):
        self.assertIn("/similarity/index/add", self._paths())

    def test_job_routes_are_registered(self):
        paths = self._paths()
        self.assertIn("/similarity/index/{name}/jobs/add", paths)
        self.assertIn("/similarity/index/{name}/jobs/{job_id}", paths)
        self.assertIn("/similarity/index/{name}/jobs", paths)


if __name__ == "__main__":
    unittest.main()
