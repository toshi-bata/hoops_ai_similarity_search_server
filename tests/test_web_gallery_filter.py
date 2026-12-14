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
        """Run *body* with the module as ``m`` and ``parts``; return its JSON output."""
        url = _MODULE.resolve().as_uri()
        driver = (
            f"const m = await import({json.dumps(url)});\n"
            f"const parts = {json.dumps(_PARTS)};\n"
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


if __name__ == "__main__":
    unittest.main()