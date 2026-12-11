"""The resolved run options a registration job would use.

Covers GET /similarity/embedding-plan and the invariants the two passes have to
keep, plus a tripwire for the rule this whole feature exists to protect: the
sizing arithmetic lives on the server and is never copied into the client.
"""
import os
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import index_registry  # noqa: E402
from routers.index_jobs import router  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# A fixed environment, so a developer's own .env cannot decide a result.
ENV = {"HOOPS_AI_DATA_DIR": "C:\\tmp\\data", "HOOPS_LICENSE": "x"}


def _client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


class TestEmbeddingPlanEndpoint(unittest.TestCase):
    def test_plan_reports_both_passes(self):
        with patch.dict(os.environ, ENV, clear=True):
            res = _client().get("/similarity/embedding-plan", params={"file_count": 500})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["file_count"], 500)
        for key in ("first_pass", "retry_pass"):
            with self.subTest(pass_name=key):
                self.assertGreaterEqual(body[key]["workers"], 1)
                self.assertGreaterEqual(body[key]["time_limit"], 1)
                self.assertIn("cap", body[key]["basis"])
                self.assertIn("cores", body[key]["basis"])
                self.assertIn("files", body[key]["basis"])

    def test_retry_pass_trades_workers_for_time(self):
        """Fewer workers, a longer budget -- the documented second pass.

        The relation is asserted, not the numbers: both depend on the host's
        cores and free RAM. ``<=`` rather than ``<`` because the file count
        bounds both passes, so a small selection can pin them together.
        """
        with patch.dict(os.environ, ENV, clear=True):
            body = _client().get(
                "/similarity/embedding-plan", params={"file_count": 500}
            ).json()
        self.assertLessEqual(body["retry_pass"]["workers"], body["first_pass"]["workers"])
        self.assertGreater(
            body["retry_pass"]["time_limit"], body["first_pass"]["time_limit"]
        )

    def test_retry_pass_is_strictly_smaller_on_a_known_host(self):
        """With the host pinned, the heavy-file factor has to actually bite."""
        env = dict(ENV)
        env["HOOPS_AI_MAX_WORKERS"] = "12"
        saved = sys.modules.get("psutil", "absent")
        sys.modules["psutil"] = None  # makes `import psutil` raise ImportError
        try:
            with patch.dict(os.environ, env, clear=True), \
                    patch.object(
                        index_registry, "_physical_core_cap", return_value=(12, True)
                    ), \
                    patch.object(index_registry.os, "cpu_count", return_value=12):
                body = _client().get(
                    "/similarity/embedding-plan", params={"file_count": 5000}
                ).json()
        finally:
            if saved == "absent":
                sys.modules.pop("psutil", None)
            else:
                sys.modules["psutil"] = saved
        self.assertEqual(body["first_pass"]["workers"], 12)
        # With no RAM reading the factor divides the core bound instead, so a
        # 12-core host plans 12 // _HEAVY_FOOTPRINT_FACTOR = 3 heavy workers.
        self.assertEqual(body["retry_pass"]["workers"], 3)
        self.assertEqual(
            body["retry_pass"]["workers"],
            12 // index_registry._HEAVY_FOOTPRINT_FACTOR,
        )

    def test_an_unset_budget_is_reported_as_the_sdk_default(self):
        """0 means "pass nothing"; the UI must never be shown that number."""
        env = dict(ENV)
        env.pop("HOOPS_AI_EMBED_TIME_LIMIT", None)
        with patch.dict(os.environ, env, clear=True):
            body = _client().get(
                "/similarity/embedding-plan", params={"file_count": 10}
            ).json()
        self.assertEqual(body["first_pass"]["time_limit"], 120)
        self.assertNotEqual(body["retry_pass"]["time_limit"], 0)

    def test_a_configured_budget_wins(self):
        env = dict(ENV)
        env["HOOPS_AI_EMBED_TIME_LIMIT"] = "300"
        with patch.dict(os.environ, env, clear=True):
            body = _client().get(
                "/similarity/embedding-plan", params={"file_count": 10}
            ).json()
        self.assertEqual(body["first_pass"]["time_limit"], 300)

    def test_no_files_still_answers(self):
        with patch.dict(os.environ, ENV, clear=True):
            res = _client().get("/similarity/embedding-plan", params={"file_count": 0})
        self.assertEqual(res.status_code, 200)
        self.assertGreaterEqual(res.json()["first_pass"]["workers"], 1)

    def test_a_negative_file_count_is_rejected(self):
        with patch.dict(os.environ, ENV, clear=True):
            res = _client().get("/similarity/embedding-plan", params={"file_count": -1})
        self.assertEqual(res.status_code, 422)


class TestPlanningBeforeAnythingIsSelected(unittest.TestCase):
    """``file_count`` is optional, so the dialog can fill its fields on open.

    Everything except the file count is settled by the host before any file is
    chosen, and the count can only lower the answer, so omitting it yields the
    ceiling cap / cores / RAM allow. The assertions are structural: the real
    numbers depend on the machine running the tests.
    """

    def test_the_count_may_be_omitted(self):
        with patch.dict(os.environ, ENV, clear=True):
            res = _client().get("/similarity/embedding-plan")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIsNone(body["file_count"])
        for key in ("first_pass", "retry_pass"):
            with self.subTest(pass_name=key):
                self.assertGreaterEqual(body[key]["workers"], 1)
                self.assertGreaterEqual(body[key]["time_limit"], 1)

    def test_an_omitted_count_is_not_one_of_the_bounds(self):
        """``basis.files`` is null, which is how the UI knows not to show 0."""
        with patch.dict(os.environ, ENV, clear=True):
            body = _client().get("/similarity/embedding-plan").json()
        for key in ("first_pass", "retry_pass"):
            with self.subTest(pass_name=key):
                self.assertIsNone(body[key]["basis"]["files"])

    def test_the_sizing_itself_leaves_the_count_out_of_the_minimum(self):
        """A one-file count would pin the pool to 1; omitting it must not."""
        env = dict(ENV)
        env["HOOPS_AI_MAX_WORKERS"] = "12"
        with patch.dict(os.environ, env, clear=True), \
                patch.object(
                    index_registry, "_physical_core_cap", return_value=(12, True)
                ), \
                patch.object(index_registry.os, "cpu_count", return_value=12):
            unknown = index_registry._size_workers(None)
            one_file = index_registry._size_workers(1)
        self.assertEqual(one_file["workers"], 1)
        self.assertGreater(unknown["workers"], 1)
        self.assertIsNone(unknown["files"])

    def test_a_supplied_count_still_binds_the_minimum(self):
        with patch.dict(os.environ, ENV, clear=True):
            body = _client().get(
                "/similarity/embedding-plan", params={"file_count": 1}
            ).json()
        self.assertEqual(body["file_count"], 1)
        self.assertEqual(body["first_pass"]["basis"]["files"], 1)
        self.assertEqual(body["first_pass"]["workers"], 1)

    def test_the_client_asks_before_a_folder_is_picked(self):
        """Opening the dialog must resolve a plan, not wait for a selection."""
        source = (REPO_ROOT / "web" / "src" / "register.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("files.length > 0 ? files.length : null", source)
        api_source = (REPO_ROOT / "web" / "src" / "api.js").read_text(
            encoding="utf-8"
        )
        # An omitted count must travel as an absent parameter, not as 0.
        self.assertNotIn("Number(fileCount) || 0", api_source)


class TestEffectiveTimeLimit(unittest.TestCase):
    def test_zero_becomes_the_sdk_default(self):
        with patch.dict(os.environ, ENV, clear=True):
            self.assertEqual(index_registry.embed_time_limit(), 0)
            self.assertEqual(index_registry.effective_embed_time_limit(), 120)

    def test_the_report_names_the_budget_that_was_in_force(self):
        """jobs.py must not print `time_limit=0s`, which reads as "no budget"."""
        text = _report_header({"num_workers": 8, "time_limit": 0})
        self.assertNotIn("time_limit=0s", text)
        self.assertIn("120s", text)
        self.assertIn("SDK default", text)
        self.assertIn("time_limit=300s", _report_header(
            {"num_workers": 8, "time_limit": 300}
        ))


class TestASingleWorkerIgnoresTheTimeLimit(unittest.TestCase):
    """hoops_ai does not enforce a time limit when it runs one worker.

    The single-worker path is the one it uses to finish heavy parts, and it
    lets them run to completion: one file with time_limit=120 took 1,771 s at
    num_workers=1 and timed out at 120.2 s at num_workers=2. A header that
    prints the number without that caveat reads as a budget that was in force.
    """

    NOTE = "not enforced with num_workers=1"

    def test_one_worker_says_the_limit_was_not_enforced(self):
        text = _report_header({"num_workers": 1, "time_limit": 120})
        self.assertIn(self.NOTE, text)
        self.assertIn("time_limit=120s", text)

    def test_one_worker_keeps_the_sdk_default_wording_too(self):
        text = _report_header({"num_workers": 1, "time_limit": 0})
        self.assertIn("SDK default", text)
        self.assertIn("HOOPS_AI_EMBED_TIME_LIMIT unset", text)
        self.assertIn(self.NOTE, text)
        self.assertNotIn("time_limit=0s", text)

    def test_two_workers_read_exactly_as_before(self):
        self.assertEqual(
            _report_header({"num_workers": 2, "time_limit": 120}),
            "# Embedding: num_workers=2 time_limit=120s",
        )

    def test_an_unknown_worker_count_is_not_annotated(self):
        text = _report_header({"num_workers": None, "time_limit": 120})
        self.assertNotIn(self.NOTE, text)


def _report_header(timings):
    """Render a report for *timings* and return its `# Embedding:` line."""
    import tempfile

    import jobs
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "report.txt"
        jobs._write_add_job_report(path, "idx", [], [], [], timings)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# Embedding:"):
                return line
    return ""


class TestSizingRule(unittest.TestCase):
    """workers = min(logical processors, (free - 10% of total) / footprint, files)."""

    GIB = 1024 ** 3

    def _size(self, logical, free_gib, total_gib, files=1000, env=None,
              intraop=1, physical=8, factor=1):
        from types import SimpleNamespace

        mem = SimpleNamespace(available=int(free_gib * self.GIB),
                              total=int(total_gib * self.GIB))
        fake_psutil = SimpleNamespace(virtual_memory=lambda: mem)
        # intraop=None reads HOOPS_AI_INTRAOP_THREADS from *env* for real.
        intraop_patch = (
            patch.object(index_registry, "intraop_threads", return_value=intraop)
            if intraop is not None
            else patch.object(index_registry, "intraop_threads", index_registry.intraop_threads)
        )
        with patch.dict(os.environ, dict(ENV, **(env or {})), clear=True), \
                patch.dict(sys.modules, {"psutil": fake_psutil}), \
                patch.object(index_registry.os, "cpu_count", return_value=logical), \
                intraop_patch, \
                patch.object(index_registry, "_physical_core_cap",
                             return_value=(physical, True)):
            return index_registry._size_workers(files, footprint_factor=factor)

    def test_ram_bound_on_a_logical_20_host(self):
        # (16 - 3.2) / 0.75 = 17.07
        out = self._size(20, 16, 32)
        self.assertEqual(out["workers"], 17)
        self.assertEqual(out["cores_kind"], "logical")
        self.assertEqual(out["cores"], 20)
        self.assertIsNone(out["cap"])

    def test_logical_processors_bound_with_plenty_of_memory(self):
        self.assertEqual(self._size(32, 200, 256)["workers"], 32)

    def test_max_workers_is_a_cap_only_when_set(self):
        out = self._size(32, 200, 256, env={"HOOPS_AI_MAX_WORKERS": "12"})
        self.assertEqual(out["workers"], 12)
        self.assertEqual(out["cap"], 12)

    def test_intraop_off_falls_back_to_physical_cores(self):
        out = self._size(32, 200, 256, intraop=0, physical=16)
        self.assertEqual(out["workers"], 16)
        self.assertEqual(out["cores_kind"], "physical")

    def test_by_default_the_bound_is_the_physical_core_count(self):
        out = self._size(32, 200, 256, intraop=None, physical=16)
        self.assertEqual((out["workers"], out["cores_kind"]), (16, "physical"))

    def test_an_intraop_cap_from_the_environment_uses_logical_processors(self):
        out = self._size(32, 200, 256, intraop=None, physical=16,
                         env={"HOOPS_AI_INTRAOP_THREADS": "1"})
        self.assertEqual((out["workers"], out["cores_kind"]), (32, "logical"))

    def test_file_count_bounds_the_pool(self):
        self.assertEqual(self._size(32, 200, 256, files=5)["workers"], 5)

    def test_heavy_retry_uses_768_times_4(self):
        # (16 - 3.2) / 3.0 = 4.27
        out = self._size(20, 16, 32, factor=index_registry._HEAVY_FOOTPRINT_FACTOR)
        self.assertEqual(out["workers"], 4)
        self.assertEqual(out["model_mb"], 3072)


class TestTheRetryBudgetIsThreeGigabytesPerWorker(unittest.TestCase):
    """The two constants are one decision and must move together.

    ``_HEAVY_FOOTPRINT_FACTOR`` is documented as a multiple of
    ``_MODEL_FOOTPRINT_MB_DEFAULT``, so what it actually fixes is the product:
    the per-worker budget the retry pass sizes against (768 x 4 = 3 GB).
    Changing the base without the factor would quietly move it, so the product
    is asserted rather than either number.
    """

    def test_the_product_of_the_two_constants_is_3072_mb(self):
        self.assertEqual(
            index_registry._MODEL_FOOTPRINT_MB_DEFAULT
            * index_registry._HEAVY_FOOTPRINT_FACTOR,
            3072,
        )

    def test_a_heavy_worker_is_budgeted_more_than_a_light_one(self):
        self.assertGreater(index_registry._HEAVY_FOOTPRINT_FACTOR, 1)


class TestSizingIsNotDuplicatedInTheClient(unittest.TestCase):
    """The rule may exist in exactly one place.

    ``compute_auto_workers`` has been re-tuned repeatedly (the cap moved 8 -> 12,
    the core count went from ``logical // 2`` to a physical-core reading). Every
    one of those changes would have silently diverged from a second copy in the
    browser, where nothing would have failed. So: the client may read the
    server's answer, but it may not compute one.
    """

    # A min() over two or more of the quantities the server weighs is the shape
    # a re-implementation takes; the field assignments the client legitimately
    # does are not.
    SIZING_TERMS = ("cores", "cpu", "ram", "footprint", "cap", "workers")

    def test_web_src_contains_no_worker_sizing_arithmetic(self):
        offenders = []
        for path in sorted((REPO_ROOT / "web" / "src").rglob("*.js")):
            text = path.read_text(encoding="utf-8")
            for match in re.finditer(r"Math\.min\(([^;{}]*?)\)", text, re.S):
                arg = match.group(1).lower()
                if "," not in arg:
                    continue
                hits = {term for term in self.SIZING_TERMS if term in arg}
                if len(hits) >= 2:
                    line = text.count("\n", 0, match.start()) + 1
                    offenders.append(f"{path.name}:{line} {sorted(hits)}")
        self.assertEqual(offenders, [], "worker sizing must stay on the server")

    def test_the_client_asks_the_server_for_the_plan(self):
        api = (REPO_ROOT / "web" / "src" / "api.js").read_text(encoding="utf-8")
        # The call itself, not the comment above it.
        self.assertIn("request('/similarity/embedding-plan'", api)
        register = (REPO_ROOT / "web" / "src" / "register.js").read_text(encoding="utf-8")
        self.assertIn("getEmbeddingPlan", register)


class TestTypedValuesSurviveTheNextPlan(unittest.TestCase):
    """A field the user has touched belongs to the user.

    Pre-filling Workers / Time limit meant the dialog re-fetched the plan on
    every selection change and wrote both fields -- so typing a worker count
    and then picking a folder silently threw the number away.
    """

    def setUp(self):
        self.text = (REPO_ROOT / "web" / "src" / "register.js").read_text(encoding="utf-8")

    def _body(self, head, tail):
        start = self.text.index(head)
        return self.text[start:self.text.index(tail, start)]

    def test_the_plan_writes_only_fields_it_still_owns(self):
        body = self._body("function applyPlan(", "\n  }")
        self.assertIn("if (planOwns.workers) {", body)
        self.assertIn("if (planOwns.timeLimit) {", body)
        # Neither value nor the explanatory title may be written over a value
        # the user chose: a basis string describing a number that is no longer
        # in the box is worse than no tooltip.
        for assignment in (
            "el('register-workers').value",
            "el('register-workers').title",
            "el('register-timelimit').value",
            "el('register-timelimit').title",
        ):
            with self.subTest(assignment=assignment):
                self.assertIn(assignment, body)
        self.assertEqual(body.count("planOwns."), 2)

    def test_the_two_fields_are_tracked_separately(self):
        # Typing in one must not freeze the other at a stale number.
        self.assertIn(
            "const planOwns = { workers: true, timeLimit: true, "
            "retryWorkers: true, retryTimeLimit: true };",
            self.text,
        )
        self.assertIn(
            "el('register-workers').addEventListener('input', "
            "() => { planOwns.workers = false; });",
            self.text,
        )
        self.assertIn(
            "el('register-timelimit').addEventListener('input', "
            "() => { planOwns.timeLimit = false; });",
            self.text,
        )

    def test_clearing_a_field_counts_as_editing_it(self):
        # The listeners take no value into account, so an emptied field is
        # owned by the user exactly like a filled one. An empty field is the
        # documented "server, you size it" request; refilling it would remove
        # the only way to ask for that.
        for field in ("workers", "timeLimit"):
            with self.subTest(field=field):
                handler = self.text[
                    self.text.index(f"planOwns.{field} = false;") - 120:
                    self.text.index(f"planOwns.{field} = false;")
                ]
                self.assertNotIn(".value", handler)
                self.assertNotIn("if (", handler)

    def test_ownership_returns_on_open_and_when_a_job_settles(self):
        opening = self._body("function open() {", "function close() {")
        self.assertIn("releasePlanFields();", opening)
        settled = self._body("async function onJobSettled(", "async function resubmit(")
        self.assertIn("releasePlanFields();", settled)
        # And nowhere else: a third call site would be another way to lose
        # input without the user asking. The one addition is leaving retry mode
        # (a new file selection or a closed dialog), which is a fresh situation
        # that must show the first-pass defaults again.
        self.assertEqual(self.text.count("releasePlanFields();"), 3)
        self.assertIn("releasePlanFields();", self._body("function leaveRetryMode() {", "\n  }"))

    def test_the_retry_values_are_still_applied_after_a_job(self):
        settled = self._body("async function onJobSettled(", "async function resubmit(")
        self.assertIn("showRetryPassPlan(retryableIds.length, job)", settled)
        # The release has to come first, or a run configured by hand would
        # never see the retry pass's numbers.
        self.assertLess(
            settled.index("releasePlanFields();"),
            settled.index("showRetryPassPlan("),
        )

    def test_a_selection_change_does_not_release_ownership(self):
        body = self._body("function setSelection(", "\n  }")
        self.assertIn("showFirstPassPlan(", body)
        self.assertNotIn("releasePlanFields", body)


class TestOmittedOptionsStillReachTheServerSizing(unittest.TestCase):
    """An empty field must keep meaning "you decide"."""

    def test_read_options_omits_an_empty_field(self):
        text = (REPO_ROOT / "web" / "src" / "register.js").read_text(encoding="utf-8")
        start = text.index("function readOptions(")
        body = text[start:text.index("\n  }", start)]
        # Both assignments sit behind a truthiness check on the raw string, so a
        # cleared box contributes no key to the request body at all.
        self.assertIn("if (workersRaw) {", body)
        self.assertIn("if (timeRaw) {", body)
        self.assertIn("const options = {};", body)


if __name__ == "__main__":
    unittest.main()
