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

    def test_tag_options_by_name(self):
        out = self.run_js(
            "return m.tagOptionsByName(["
            "{tag: 'Spur gear', accept: 72, review: 111},"
            "{tag: 'angle bracket', accept: 1, review: 1},"
            "{tag: 'Bracket', accept: 45, review: 44},"
            "{tag: 'Angle bracket', accept: 26, review: 17},"
            "null]).map((r) => r.tag);"
        )
        self.assertEqual(out, ["Angle bracket", "angle bracket", "Bracket", "Spur gear"])

    def test_rank_label_per_tag_global_and_absent(self):
        out = self.run_js(
            "return ["
            "m.rankLabel({thresholds_from: 'bracket', tag_rank: 0.2843}),"
            "m.rankLabel({thresholds_from: 'global', tag_rank: null}),"
            "m.rankLabel(rows[0]),"
            "m.rankLabel(null)];"
        )
        self.assertEqual(out, ["closer than 28% of members", "global thresholds", "", ""])

    def test_rank_title_names_the_pair(self):
        out = self.run_js(
            "return ["
            "m.rankTitle({thresholds_from: 'bracket', tag_rank: 0.5,"
            " accept_threshold: 0.7317, review_threshold: 0.5924}),"
            "m.rankTitle({thresholds_from: 'global', tag_rank: null,"
            " accept_threshold: 0.85, review_threshold: 0.8}),"
            "m.rankTitle(rows[0])];"
        )
        self.assertIn('"bracket"', out[0])
        self.assertIn("0.7317", out[0])
        self.assertIn("0.5924", out[0])
        self.assertIn("global thresholds", out[1])
        self.assertIn("0.85", out[1])
        self.assertEqual(out[2], "")

    def test_per_tag_head(self):
        out = self.run_js(
            "return ["
            "m.perTagHead({tag: 'x', accept: 1, review: 2, members: 137, median: 0.8454}),"
            "m.perTagHead({tag: 'x', accept: 1, review: 2}),"
            "m.perTagHead(null)];"
        )
        self.assertEqual(out, ["per-tag thresholds from 137 members (median 0.8454): ", "", ""])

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

    def test_accepting_one_row_updates_every_count(self):
        out = self.run_js(
            "const byTag = m.tagCounts(rows);\n"
            "const summary = {accept: 2, review: 2, returned: 4, untagged: 10, tagged: 5};\n"
            "const next = m.withoutSuggestion({suggestions: rows, byTag, summary}, 'b');\n"
            "const ticked = new Set(['a', 'b']);\n"
            "ticked.delete('b');\n"
            "return {\n"
            "  removed: next.removed.file_id,\n"
            "  groups: m.groupSuggestions(next.suggestions).map((g) => [g.label, g.items.length, g.accept, g.review]),\n"
            "  byTag: next.byTag.map(m.tagOptionLabel),\n"
            "  summary: next.summary,\n"
            "  adopt: m.visibleAdoptItems(next.suggestions, ticked, '').length,\n"
            "  adoptM6: m.visibleAdoptItems(next.suggestions, ticked, 'M6').length,\n"
            "  untouched: rows.length,\n"
            "};"
        )
        self.assertEqual(out["removed"], "b")
        # The "nut, M6" group is gone; the other groups keep their counts.
        self.assertEqual(out["groups"], [["bolt", 2, 1, 1], ["M6", 1, 0, 1]])
        # b was an accept row tagged nut and M6: nut has none left, M6 one review.
        self.assertEqual(out["byTag"], ["bolt (1 / 1)", "M6 (0 / 1)"])
        self.assertEqual(out["summary"], {"accept": 1, "review": 2, "returned": 3, "untagged": 9, "tagged": 6})
        self.assertEqual([out["adopt"], out["adoptM6"]], [1, 0])
        self.assertEqual(out["untouched"], 4)

    def test_accepting_a_review_row_and_an_unknown_row(self):
        out = self.run_js(
            "const byTag = m.tagCounts(rows);\n"
            "const one = m.withoutSuggestion({suggestions: rows, byTag, summary: {review: 2}}, 'd');\n"
            "const none = m.withoutSuggestion({suggestions: rows, byTag, summary: {review: 2}}, 'zz');\n"
            "return [one.byTag.map(m.tagOptionLabel), one.summary, none.removed, none.suggestions.length];"
        )
        self.assertEqual(out, [["bolt (1 / 1)", "M6 (1 / 0)", "nut (1 / 0)"], {"review": 1}, None, 4])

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


_COMPARE = _MODULE.parent / "compare.js"

# compare.js runs in the browser. Its three imports are swapped for stubs
# (counting api.compareFiles) and the DOM for plain objects, so startWith can
# run under Node far enough to show which score reaches the panel.
_COMPARE_DRIVER = r"""
import fs from 'node:fs';
let src = fs.readFileSync(process.argv[2], 'utf8');
const swaps = [
  ["import * as api from './api.js';", 'const api = globalThis.__api;'],
  ["import { withLoading, showError, clearError } from './ui.js';",
   'const { withLoading, showError, clearError } = globalThis.__ui;'],
  ["import { showComparison, showPart, COMPARE_LEGEND } from './viewer.js';",
   'const { showComparison, showPart, COMPARE_LEGEND } = globalThis.__viewer;'],
];
for (const [from, to] of swaps) {
  if (!src.includes(from)) throw new Error('import not found: ' + from);
  src = src.replace(from, to);
}
const calls = { compareFiles: 0 };
globalThis.__api = {
  scsUrl: (name, id) => `scs:${id}`,
  exportScs: async () => ({ scs_url: 'x' }),
  compareFiles: async () => { calls.compareFiles += 1; return { pairs: [{ score: 0.5 }] }; },
};
globalThis.__ui = { withLoading: (fn) => fn(), showError: (e) => { throw e; }, clearError: () => {} };
globalThis.__viewer = {
  showComparison: async () => ({ readProperties: () => null, setEnabled() {}, setAligned() {} }),
  showPart() {},
  COMPARE_LEGEND: { only1: [1, 0, 0], only2: [0, 0, 1], same: [9, 9, 9] },
};
const el = () => ({
  hidden: true, textContent: '', title: '', innerHTML: '', checked: false, style: {},
  classList: { toggle() {}, add() {} },
  addEventListener() {}, append() {}, appendChild() {}, setAttribute() {},
});
const byId = new Map();
globalThis.document = {
  getElementById: (id) => { if (!byId.has(id)) byId.set(id, el()); return byId.get(id); },
  querySelector: () => el(),
  createElement: () => el(),
};
const url = 'data:text/javascript;base64,' + Buffer.from(src).toString('base64');
const { initCompare } = await import(url);
const compare = initCompare({ getIndexName: () => 'idx' });
const a = { fileId: 'a', filename: 'a.stp', indexed: true };
const b = { fileId: 'b', filename: 'b.stp', indexed: true };
const out = [];
await compare.startWith(a, b, { score: 0.8123 });
out.push([calls.compareFiles, byId.get('compare-score').textContent]);
await compare.startWith(a, b);
out.push([calls.compareFiles, byId.get('compare-score').textContent]);
process.stdout.write(JSON.stringify(out));
"""


@unittest.skipIf(_node() is None, "Node is not installed")
class WebCompareKnownScoreTests(unittest.TestCase):
    def test_a_known_score_is_shown_without_compare_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "driver.mjs"
            path.write_text(_COMPARE_DRIVER, encoding="utf-8")
            result = subprocess.run(
                [_node(), str(path), str(_COMPARE)],
                capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        # With { score }: no request, the row's number. Without: one request,
        # its result -- the existing callers' path is unchanged.
        self.assertEqual(json.loads(result.stdout), [[0, "0.8123"], [1, "0.5000"]])

if __name__ == "__main__":
    unittest.main()