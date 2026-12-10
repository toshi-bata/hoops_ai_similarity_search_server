"""Tests for the Suggestions tab's data side (web/src/tag-suggest-model.js).

Rows of GET /similarity/index/{name}/tag-suggestions are grouped by the tag set
they would assign, 'accept' rows start ticked and 'review' rows do not, and the
adopt body carries the tags the user saw. The real module is executed with
Node, as in test_web_score_profile.py, and skipped when Node is absent.
"""

import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest

_MODULE = pathlib.Path(__file__).resolve().parent.parent / "web" / "src" / "tag-suggest-model.js"

_ROWS = [
    {"file_id": "a", "name": "a.step", "kind": "part", "tags": ["bolt"],
     "source_file_id": "s1", "source_name": "s1.step", "similarity": 0.97, "status": "accept"},
    {"file_id": "b", "name": "b.step", "kind": "part", "tags": ["nut", "M6"],
     "source_file_id": "s2", "source_name": "s2.step", "similarity": 0.95, "status": "accept"},
    {"file_id": "c", "name": "c.step", "kind": "part", "tags": ["bolt"],
     "source_file_id": "s1", "source_name": "s1.step", "similarity": 0.93, "status": "review"},
    {"file_id": "d", "name": "d.step", "kind": "part", "tags": ["M6"],
     "source_file_id": "s3", "source_name": "s3.step", "similarity": 0.925, "status": "review"},
]


def _node():
    return shutil.which("node")


@unittest.skipIf(_node() is None, "Node is not installed")
class WebTagSuggestModelTests(unittest.TestCase):
    def run_js(self, body):
        """Run *body* with the module as ``m`` and ``rows``; return its JSON output."""
        url = _MODULE.resolve().as_uri()
        driver = (
            f"const m = await import({json.dumps(url)});\n"
            f"const rows = {json.dumps(_ROWS)};\n"
            f"const out = (() => {{ {body} }})();\n"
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

    def test_groups_by_exact_tag_set_largest_first(self):
        out = self.run_js(
            "return m.groupSuggestions(rows).map((g) => "
            "({label: g.label, ids: g.items.map((s) => s.file_id), "
            "accept: g.accept, review: g.review}));"
        )
        self.assertEqual(out, [
            {"label": "bolt", "ids": ["a", "c"], "accept": 1, "review": 1},
            {"label": "M6", "ids": ["d"], "accept": 0, "review": 1},
            {"label": "nut, M6", "ids": ["b"], "accept": 1, "review": 0},
        ])

    def test_only_accept_rows_start_ticked(self):
        out = self.run_js("return [...m.initiallyChecked(rows)].sort();")
        self.assertEqual(out, ["a", "b"])

    def test_group_check_state(self):
        out = self.run_js(
            "const g = m.groupSuggestions(rows)[0];\n"
            "return [m.groupCheckState(g, new Set()), "
            "m.groupCheckState(g, new Set(['a'])), "
            "m.groupCheckState(g, new Set(['a', 'c']))];"
        )
        self.assertEqual(out, ["none", "some", "all"])

    def test_adopt_items_carry_the_shown_tags_and_source(self):
        out = self.run_js("return m.adoptItems(rows, new Set(['b', 'd']));")
        self.assertEqual(out, [
            {"file_id": "b", "tags": ["nut", "M6"], "source_file_id": "s2", "similarity": 0.95},
            {"file_id": "d", "tags": ["M6"], "source_file_id": "s3", "similarity": 0.925},
        ])

    def test_tag_counts_match_the_server_by_tag_shape(self):
        out = self.run_js("return m.tagCounts(rows).map((r) => [r, m.tagOptionLabel(r)]);")
        # Most suggestions first, then by name; a row with two tags counts under each.
        self.assertEqual(out, [
            [{"tag": "M6", "accept": 1, "review": 1}, "M6 (1 / 1)"],
            [{"tag": "bolt", "accept": 1, "review": 1}, "bolt (1 / 1)"],
            [{"tag": "nut", "accept": 1, "review": 0}, "nut (1 / 0)"],
        ])

    def test_filter_by_tag(self):
        out = self.run_js(
            "return ['M6', 'nut', 'washer', ''].map((t) => "
            "m.filterByTag(rows, t).map((s) => s.file_id));"
        )
        self.assertEqual(out, [["b", "d"], ["b"], [], ["a", "b", "c", "d"]])

    def test_adopt_sends_only_the_ticked_rows_shown(self):
        out = self.run_js(
            "const ticked = new Set(['a', 'b', 'd']);\n"
            "return [m.visibleAdoptItems(rows, ticked, 'M6').map((i) => i.file_id), "
            "m.visibleAdoptItems(rows, ticked, 'bolt').map((i) => i.file_id), "
            "m.visibleAdoptItems(rows, ticked, '').map((i) => i.file_id)];"
        )
        # 'a' is ticked but hidden under M6, so it is not sent.
        self.assertEqual(out, [["b", "d"], ["a"], ["a", "b", "d"]])

    def test_path_label_keeps_the_file_name_and_one_parent(self):
        out = self.run_js(
            "return ['mechcad/parts/bracket/863.stp', 'C:\\\\data\\\\bracket\\\\863.stp', "
            "'bracket/863.stp', '863.stp', ''].map(m.pathLabelParts);"
        )
        self.assertEqual(out, [
            {"dir": "\u2026/bracket/", "file": "863.stp"},
            {"dir": "\u2026/bracket/", "file": "863.stp"},
            {"dir": "bracket/", "file": "863.stp"},
            {"dir": "", "file": "863.stp"},
            {"dir": "", "file": ""},
        ])

    def test_thresholds_are_shown_as_given(self):
        out = self.run_js("return [0.999, 0.85, 0.8, '0.92', null, 'x'].map(m.formatThreshold);")
        self.assertEqual(out, ["0.999", "0.85", "0.8", "0.92", "", ""])


if __name__ == "__main__":
    unittest.main()