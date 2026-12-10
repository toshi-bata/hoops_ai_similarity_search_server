"""Tests for the client's score profile (web/src/score-profile.js).

The client starts its similarity controls from the server's profile defaults
(/client-config -> score_profile) and falls back to legacy values when the
server is older or the answer is incomplete. The real module is executed with
Node, as in test_tag_candidates.py, and skipped when Node is absent.
"""

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import score_profile  # noqa: E402

_MODULE = pathlib.Path(__file__).resolve().parent.parent / "web" / "src" / "score-profile.js"


def _node():
    return shutil.which("node")


@unittest.skipIf(_node() is None, "Node is not installed")
class WebScoreProfileTests(unittest.TestCase):
    def run_js(self, profile):
        """Apply *profile* (unless it is ...) and return the name and defaults."""
        url = _MODULE.resolve().as_uri()
        apply = (
            "" if profile is Ellipsis
            else f"m.setScoreProfile({json.dumps(profile)});\n"
        )
        driver = (
            f"const m = await import({json.dumps(url)});\n"
            + apply
            + "process.stdout.write(JSON.stringify("
            "{name: m.scoreProfileName(), defaults: m.scoreDefaults(), "
            "legacy: m.LEGACY_SCORE_DEFAULTS}));\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "driver.mjs"
            path.write_text(driver, encoding="utf-8")
            result = subprocess.run(
                [_node(), str(path)],
                capture_output=True, text=True, timeout=60, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_before_client_config_the_legacy_values_apply(self):
        out = self.run_js(...)
        self.assertEqual(out["name"], "legacy")
        self.assertEqual(out["defaults"], out["legacy"])

    def test_client_legacy_values_match_the_server_legacy_profile(self):
        # The fallback must be what an old server would have meant.
        out = self.run_js(...)
        self.assertEqual(out["legacy"], score_profile.profile("legacy")["defaults"])

    def test_the_server_profile_is_adopted(self):
        v3 = score_profile.profile("v3")
        out = self.run_js(v3)
        self.assertEqual(out["name"], "v3")
        self.assertEqual(out["defaults"], v3["defaults"])

    def test_missing_or_invalid_fields_keep_the_legacy_value(self):
        out = self.run_js({
            "name": "v3",
            "defaults": {
                "part_search_default": 0.31,
                "part_search_min": "x",
                "catalogue_threshold": 1.5,
                "assembly_search_min": None,
            },
        })
        legacy = score_profile.profile("legacy")["defaults"]
        self.assertEqual(out["defaults"]["part_search_default"], 0.31)
        for key in ("part_search_min", "catalogue_threshold", "assembly_search_min"):
            with self.subTest(key=key):
                self.assertEqual(out["defaults"][key], legacy[key])

    def test_an_old_server_without_the_field_stays_legacy(self):
        out = self.run_js(None)
        self.assertEqual(out["name"], "legacy")
        self.assertEqual(out["defaults"], out["legacy"])


if __name__ == "__main__":
    unittest.main()
