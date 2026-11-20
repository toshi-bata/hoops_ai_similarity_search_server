"""The resubmit dialog is a single retry, not a normal registration."""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "web" / "src" / "register.js").read_text(encoding="utf-8")
HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")


def _function_source(name: str) -> str:
    m = re.search(rf"^  (?:async )?function {name}\(.*?^  }}$", JS, re.S | re.M)
    assert m, name
    return m.group(0)


class TestRetryModeSource(unittest.TestCase):
    def test_retry_mode_sends_no_automatic_second_pass(self):
        body = _function_source("readRetryOptions")
        self.assertIn("if (retryMode) return { options: { retryTimeouts: false } };", body)
        self.assertIn("options.retryTimeouts = false;", _function_source("resubmit"))

    def test_pass_two_controls_are_hidden_in_retry_mode(self):
        for ident in ("register-retry-workers-label", "register-retry-timelimit-label", "register-retry-note"):
            self.assertIn(f'id="{ident}"', HTML)
        self.assertIn("setRetryControlsHidden(true)", _function_source("enterRetryMode"))

    def test_every_new_start_leaves_retry_mode(self):
        for name in ("onFolderChosen", "open", "close", "registerCurrentFile"):
            self.assertIn("leaveRetryMode();", _function_source(name), name)
        self.assertIn("resetRunUi();\n    leaveRetryMode();", JS)  # drop handler


@unittest.skipUnless(shutil.which("node"), "node not installed")
class TestRetryTimeLimitDefault(unittest.TestCase):
    def _default(self, plan_limit, job):
        src = _function_source("retryTimeLimitDefault")
        script = src + f"\nconsole.log(retryTimeLimitDefault({plan_limit}, {json.dumps(job)}));"
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        return int(out.stdout.strip())

    def test_first_pass_only_job(self):
        job = {"summary": {"passes": [{"pass": 1, "time_limit": 120}]}}
        self.assertEqual(self._default(1200, job), 1200)

    def test_job_that_ran_a_second_pass(self):
        job = {"summary": {"passes": [{"pass": 1, "time_limit": 120}, {"pass": 2, "time_limit": 1200}]}}
        self.assertEqual(self._default(1200, job), 3600)

    def test_old_job_without_passes_uses_its_time_limit(self):
        self.assertEqual(self._default(1200, {"summary": {"time_limit": 600}}), 1800)

    def test_missing_summary_falls_back_to_the_plan(self):
        self.assertEqual(self._default(1200, {}), 1200)


if __name__ == "__main__":
    unittest.main()
