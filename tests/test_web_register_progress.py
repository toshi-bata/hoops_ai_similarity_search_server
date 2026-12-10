"""Tests for the registration job's progress line (web/src/register-progress.js).

hoops_ai 1.2 reads every file before it runs inference, which counts batches;
the bar starts again for inference and the text says the files are read. The
real module is executed with Node and skipped when Node is absent.
"""

import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest

_MODULE = pathlib.Path(__file__).resolve().parent.parent / "web" / "src" / "register-progress.js"
_SEP = "  \u00b7  "


def _node():
    return shutil.which("node")


@unittest.skipIf(_node() is None, "Node is not installed")
class RegisterProgressTests(unittest.TestCase):
    def describe(self, *calls):
        """Run describeJobProgress over *calls* in order, threading its ctx."""
        url = _MODULE.resolve().as_uri()
        driver = (
            f"const m = await import({json.dumps(url)});\n"
            f"const calls = {json.dumps(list(calls))};\n"
            "let ctx = { embedBase: 35, embedSpan: 65, pass1Total: 0 };\n"
            "const out = [];\n"
            "for (const [progress, status] of calls) {\n"
            "  const v = m.describeJobProgress(progress, status, ctx);\n"
            "  ctx = { ...ctx, pass1Total: v.pass1Total };\n"
            "  out.push({ ...v, overall: Math.round(v.overall * 100) / 100,\n"
            "    pass1End: v.pass1End == null ? null : Math.round(v.pass1End * 100) / 100 });\n"
            "}\n"
            "process.stdout.write(JSON.stringify(out));\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "driver.mjs"
            path.write_text(driver, encoding="utf-8")
            result = subprocess.run(
                [_node(), str(path)],
                capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_encoding_is_unchanged(self):
        (v,) = self.describe([{"phase": "embedding", "total": 1000, "done": 400,
                               "phase_done": 400, "phase_total": 1000, "errors": 2}, "running"])
        self.assertEqual(v["overall"], 61.0)  # 35 + 0.4 * 65
        self.assertFalse(v["indeterminate"])
        self.assertEqual(v["text"], _SEP.join(["running", "phase: embedding", "400 / 1000", "2 error(s)"]))

    def test_heavy_is_unchanged(self):
        (v,) = self.describe([{"phase": "heavy", "total": 10250, "done": 535,
                               "phase_done": 535, "phase_total": 1464, "heavy": 3}, "running"])
        self.assertEqual(v["overall"], round(35 + (10250 - 1464 + 535) / 10250 * 65, 2))
        self.assertEqual(v["text"], _SEP.join([
            "running", "phase: heavy", "535 / 1464 (retrying files from failed packs)", "3 heavy",
        ]))

    def test_inference_restarts_the_bar_on_batches(self):
        out = self.describe(
            [{"phase": "inference", "total": 10897, "done": 10897,
              "phase_done": 0, "phase_total": 0}, "running"],
            [{"phase": "inference", "total": 10897, "done": 10897,
              "phase_done": 317, "phase_total": 1268, "errors": 5}, "running"],
        )
        # No batch total yet: the stripe sweeps, as before a job reports one.
        self.assertTrue(out[0]["indeterminate"])
        self.assertEqual(out[0]["overall"], 35.0)
        self.assertEqual(out[0]["text"], _SEP.join(["running", "all files read", "Inference\u2026"]))
        self.assertFalse(out[1]["indeterminate"])
        self.assertEqual(out[1]["overall"], 51.25)  # 35 + 317 / 1268 * 65
        self.assertIsNone(out[1]["pass1End"])
        self.assertEqual(out[1]["text"], _SEP.join([
            "running", "all files read", "Inference: 317 / 1268 batches", "5 error(s)",
        ]))

    def test_pass2_inference_adds_the_batch_count_and_keeps_the_bar(self):
        out = self.describe(
            # Pass 1, then Pass 2 reading its 31 files, then its inference.
            [{"phase": "embedding", "sdk_phase": "embedding", "total": 10250, "done": 10250,
              "phase_done": 10250, "phase_total": 10250}, "running"],
            [{"phase": "retry", "sdk_phase": "embedding", "total": 31, "done": 20,
              "phase_done": 20, "phase_total": 31}, "running"],
            [{"phase": "retry", "sdk_phase": "inference", "total": 31, "done": 31,
              "phase_done": 1, "phase_total": 4}, "running"],
        )
        reading, infer = out[1], out[2]
        self.assertEqual(reading["text"], _SEP.join(["running", "Pass 2: retrying 31 timed-out file(s)", "20 / 31"]))
        self.assertEqual(infer["text"], _SEP.join([
            "running", "Pass 2: retrying 31 timed-out file(s)", "31 / 31", "inference 1 / 4 batches",
        ]))
        # The Pass 2 stretch is drawn as before: Pass 1's share, then done/total.
        share = 10250 / (10250 + 31)
        self.assertEqual(infer["pass1End"], round(35 + share * 65, 2))
        self.assertEqual(infer["overall"], 100.0)

    def test_pass2_without_sdk_phase_shows_no_inference_count(self):
        # An older server: done and phase_done differ during Pass 2 inference,
        # but with no sdk_phase nothing is guessed from that.
        (v,) = self.describe([{"phase": "retry", "total": 31, "done": 31,
                               "phase_done": 1, "phase_total": 4}, "running"])
        self.assertEqual(v["text"], _SEP.join(["running", "Pass 2: retrying 31 timed-out file(s)", "31 / 31"]))


if __name__ == "__main__":
    unittest.main()
