"""Tests for the Gallery's file-name search (web/src/gallery-filter.js).

Words are split on commas, spaces and newlines and OR-ed; a word matches a
file-name substring or a file_id prefix, and a word with '/' matches the
recorded upload paths instead. The real module is executed with Node, as in
test_web_tag_suggest.py, and skipped when Node is absent.
"""

import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest

_MODULE = pathlib.Path(__file__).resolve().parent.parent / "web" / "src" / "gallery-filter.js"

_PARTS = [
    {"id": "aa11", "filename": "1021.stp", "paths": ["tmcad/bearing/1021.stp"]},
    {"id": "bb22", "filename": "1021.stp", "paths": ["tmcad/nut/1021.stp"]},
    {"id": "cc33", "filename": "Flange_546.STEP", "paths": []},
    {"id": "dd44", "filename": "bracket.stp"},
    {"id": "ee55", "filename": "1002.stp", "aliases": ["1002.stp", "989.stp"],
     "paths": ["tmcad/bearing/989.stp"]},
]


def _node():
    return shutil.which("node")


@unittest.skipIf(_node() is None, "Node is not installed")
class WebGalleryFilterTests(unittest.TestCase):
    def run_js(self, body):
        """Run *body* (it may await) with the module as ``m`` and ``parts``; return its JSON output."""
        url = _MODULE.resolve().as_uri()
        driver = (
            f"const m = await import({json.dumps(url)});\n"
            f"const parts = {json.dumps(_PARTS)};\n"
            f"const out = await (async () => {{ {body} }})();\n"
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

    def ids(self, text):
        return self.run_js(
            f"const r = m.filterPartsByTerms(parts, m.parseSearchTerms({json.dumps(text)}));"
            "return {ids: r.items.map((p) => p.id), missing: r.missing};"
        )

    def test_terms_split_on_commas_spaces_and_newlines(self):
        out = self.run_js("return m.parseSearchTerms(' 546.stp,\\n1021.stp\\t bb ,, 546.STP ');")
        self.assertEqual(out, ["546.stp", "1021.stp", "bb"])

    def test_empty_search_keeps_every_part(self):
        self.assertEqual(
            self.ids("  \n "), {"ids": ["aa11", "bb22", "cc33", "dd44", "ee55"], "missing": []}
        )

    def test_name_substring_ignores_case_and_terms_are_or(self):
        self.assertEqual(self.ids("flange 1021"), {"ids": ["aa11", "bb22", "cc33"], "missing": []})

    def test_id_matches_by_prefix_only(self):
        self.assertEqual(self.ids("DD4"), {"ids": ["dd44"], "missing": []})
        self.assertEqual(self.ids("d44"), {"ids": [], "missing": ["d44"]})

    def test_slash_term_matches_the_upload_path(self):
        self.assertEqual(self.ids("nut/1021.stp"), {"ids": ["bb22"], "missing": []})
        self.assertEqual(self.ids("Bearing\\1021.STP"), {"ids": ["aa11"], "missing": []})
        # Without paths a slash term matches nothing, not the bare file name.
        self.assertEqual(self.ids("x/bracket.stp"), {"ids": [], "missing": ["x/bracket.stp"]})

    def test_another_upload_name_finds_the_part(self):
        self.assertEqual(self.ids("989.STP"), {"ids": ["ee55"], "missing": []})
        self.assertEqual(self.ids("bearing/989"), {"ids": ["ee55"], "missing": []})
        # A folder is known only for recorded paths, not for an alias.
        self.assertEqual(self.ids("bearing/1002.stp"), {"ids": [], "missing": ["bearing/1002.stp"]})

    def test_missing_lists_unmatched_terms_in_order(self):
        self.assertEqual(
            self.ids("1076.stp, bracket, 9999"),
            {"ids": ["dd44"], "missing": ["1076.stp", "9999"]},
        )

    def test_missing_label(self):
        out = self.run_js(
            "return [m.missingTermsLabel([]), m.missingTermsLabel(['a', 'b', 'c'], 2)];"
        )
        self.assertEqual(out, ["", "not found: a, b (+1 more)"])

    def test_other_upload_names_need_two_aliases(self):
        out = self.run_js(
            "return [m.otherUploadNames(parts[4]),"
            " m.otherUploadNames({filename: 'x.stp', aliases: ['x.stp']}),"
            " m.otherUploadNames({filename: 'x.stp'}),"
            " m.otherUploadNames({filename: 'x.stp', aliases: ['a.stp', 'b.stp', 'x.stp']})];"
        )
        self.assertEqual(out, ["989.stp", "", "", "a.stp, b.stp"])

    # -- When the search runs ------------------------------------------------

    def test_typing_does_not_search(self):
        out = self.run_js(
            "return [m.searchActionFor({type: 'input'}),"
            " m.searchActionFor({type: 'keydown', key: '9'}),"
            " m.searchActionFor({type: 'keydown', key: 'Backspace'}),"
            " m.searchActionFor({type: 'paste'}), m.searchActionFor({type: 'focus'})];"
        )
        self.assertEqual(out, [None, None, None, None, None])

    def test_enter_tab_and_leaving_the_box_search(self):
        out = self.run_js(
            "return [m.searchActionFor({type: 'keydown', key: 'Enter'}),"
            " m.searchActionFor({type: 'keydown', key: 'Tab'}),"
            " m.searchActionFor({type: 'blur'}), m.searchActionFor({type: 'change'}),"
            " m.searchActionFor({type: 'search'})];"
        )
        self.assertEqual(out, ["apply"] * 5)

    def test_escape_clears(self):
        self.assertEqual(self.run_js("return m.searchActionFor({type: 'keydown', key: 'Escape'});"), "clear")

    # -- One fetch for every search while the list loads ----------------------

    def test_two_searches_share_one_fetch(self):
        out = self.run_js(
            "const l = m.createSharedListLoader(); let calls = 0; let release;"
            "const fetcher = () => { calls++; return new Promise((r) => { release = r; }); };"
            "const a = l.load('k', fetcher); const b = l.load('k', fetcher);"
            "const before = l.peek('k'); await Promise.resolve(); await Promise.resolve();"
            "release(['p']); const [ra, rb] = await Promise.all([a, b]);"
            "const c = await l.load('k', fetcher);"
            "return {calls, same: a === b, before: before === undefined, ra, rb, c, peek: l.peek('k')};"
        )
        self.assertEqual(
            out,
            {"calls": 1, "same": True, "before": True, "ra": ["p"], "rb": ["p"], "c": ["p"], "peek": ["p"]},
        )

    def test_a_list_fetched_for_an_older_search_is_kept(self):
        # The caller that started the fetch is gone (a newer search superseded
        # it); the list still lands in the cache for whoever asks next.
        out = self.run_js(
            "const l = m.createSharedListLoader(); let calls = 0;"
            "l.load('k', () => { calls++; return Promise.resolve([1, 2]); });"
            "await new Promise((r) => setTimeout(r, 0));"
            "const again = await l.load('k', () => { calls++; return []; });"
            "return {calls, again, peek: l.peek('k')};"
        )
        self.assertEqual(out, {"calls": 1, "again": [1, 2], "peek": [1, 2]})

    def test_a_failed_fetch_is_not_kept(self):
        out = self.run_js(
            "const l = m.createSharedListLoader(); let calls = 0;"
            "const err = await l.load('k', () => { calls++; throw new Error('boom'); })"
            "  .then(() => null, (e) => e.message);"
            "const ok = await l.load('k', () => { calls++; return ['x']; });"
            "return {err, ok, calls};"
        )
        self.assertEqual(out, {"err": "boom", "ok": ["x"], "calls": 2})

    def test_invalidate_drops_the_list_and_a_fetch_in_flight(self):
        out = self.run_js(
            "const l = m.createSharedListLoader(); let release;"
            "await l.load('k', () => ['old']); l.invalidate();"
            "const gone = l.peek('k') === undefined;"
            "const p = l.load('k', () => new Promise((r) => { release = r; }));"
            "await Promise.resolve(); await Promise.resolve(); l.invalidate();"
            "release(['stale']); const caller = await p;"
            "return {gone, caller, kept: l.peek('k') === undefined ? null : l.peek('k')};"
        )
        self.assertEqual(out, {"gone": True, "caller": ["stale"], "kept": None})

    def test_only_the_last_loaded_key_is_kept(self):
        out = self.run_js(
            "const l = m.createSharedListLoader();"
            "await l.load('a', () => ['A']); await l.load('b', () => ['B']);"
            "return [l.peek('a') === undefined, l.peek('b')];"
        )
        self.assertEqual(out, [True, ["B"]])

    # -- the Shape Map's folder/file Find part -------------------------------

    def test_path_query_needs_a_slash_or_backslash(self):
        out = self.run_js(
            "return ['bearing/1021.stp', 'bearing\\\\1021.stp', '1021.stp', 'aa11', '', null]"
            ".map((t) => m.isPathQuery(t));"
        )
        self.assertEqual(out, [True, True, False, False, False, False])

    def test_path_ids_tell_parts_sharing_a_name_apart(self):
        out = self.run_js(
            "return ['bearing/1021.stp', 'NUT\\\\1021.STP', ' tmcad/ ', 'gear/1021.stp']"
            ".map((t) => [...m.partIdsMatchingPath(parts, t)]);"
        )
        self.assertEqual(out, [["aa11"], ["bb22"], ["aa11", "bb22", "ee55"], []])

    def test_path_ids_follow_the_recorded_path_not_the_listed_name(self):
        # ee55 is listed as 1002.stp but was uploaded as bearing/989.stp.
        out = self.run_js("return [...m.partIdsMatchingPath(parts, 'bearing/989.stp')];")
        self.assertEqual(out, ["ee55"])

    def test_points_with_file_ids_keep_map_order(self):
        out = self.run_js(
            "const pts = [{file_id: 'bb22'}, null, {file_id: 'x'}, {file_id: 'aa11'}];"
            "return [m.pointsWithFileIds(pts, new Set(['aa11', 'bb22'])).map((p) => p.file_id),"
            " m.pointsWithFileIds(pts, new Set(['zz'])), m.pointsWithFileIds(pts, new Set())];"
        )
        self.assertEqual(out, [["bb22", "aa11"], [], []])


if __name__ == "__main__":
    unittest.main()