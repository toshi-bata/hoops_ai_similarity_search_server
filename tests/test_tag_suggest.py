"""Tag suggestions (tag_suggest.py) and adopting them (tags.apply_suggested_tags).

No SDK: the per-file vectors are handed in by replacing
``shape_map.shape_map_file_vectors``, and tags.json lives in a temporary
index directory, as in test_index_tags.py.
"""

import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import core  # noqa: E402
import index_registry  # noqa: E402
import score_profile  # noqa: E402
import shape_map  # noqa: E402
import tag_suggest  # noqa: E402
import tags  # noqa: E402
import upload_paths  # noqa: E402

# Canonical (sorted) ids, as shape_map_file_vectors returns them.
T1 = "1" * 64   # tagged part, "bolt"
T2 = "2" * 64   # tagged part, "nut" + "M6"
TA = "3" * 64   # tagged assembly, "gearbox"
U1 = "a" * 64   # untagged part, almost T1
U2 = "b" * 64   # untagged part, near T2 (review band under legacy)
U3 = "c" * 64   # untagged part, far from both
U4 = "d" * 64   # untagged assembly: only ever matched against TA


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _vec_at(base, other, cos):
    """A unit vector at cosine *cos* from unit *base*, in the plane of *other*."""
    base = _unit(base)
    ortho = np.asarray(other, dtype=np.float32) - np.dot(other, base) * base
    ortho = _unit(ortho)
    return _unit(cos * base + np.sqrt(1 - cos * cos) * ortho)


E = np.eye(6, dtype=np.float32)
VECTORS = {
    T1: E[0],
    T2: E[1],
    TA: E[2],
    U1: _vec_at(E[0], E[3], 0.97),
    U2: _vec_at(E[1], E[4], 0.93),
    U3: _unit(E[5]),
    U4: _vec_at(E[2], E[0], 0.95),
}
KINDS = {TA: "assembly", U4: "assembly"}


class _SuggestBase(unittest.TestCase):
    NAME = "idx"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        self._orig_dir = config.INDEXES_DIR
        config.INDEXES_DIR = root / "indexes"
        (config.INDEXES_DIR / self.NAME).mkdir(parents=True)
        (config.INDEXES_DIR / self.NAME / "index.faiss").write_bytes(b"fake")

        self.vectors = dict(VECTORS)
        self.vector_key = ("fake", 1)
        self.registered = set(self.vectors)
        self._patches = [
            patch.object(index_registry, "_registered_index_ids",
                         lambda name: set(self.registered)),
            patch.object(shape_map, "shape_map_file_vectors", self._file_vectors),
            patch.object(upload_paths, "_store_path",
                         lambda: root / "upload_paths.json"),
        ]
        for p in self._patches:
            p.start()
        core._tags_cache.clear()
        core._tags_locks.clear()
        tag_suggest.clear_cache()

        self.write_tags({T1: ["bolt"], T2: ["nut", "M6"], TA: ["gearbox"]})
        upload_paths.record([(U1, "parts/u1.step"), (T1, "lib/bolt.step")])

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        config.INDEXES_DIR = self._orig_dir
        core._tags_cache.clear()
        core._tags_locks.clear()
        tag_suggest.clear_cache()
        self._tmp.cleanup()

    def _file_vectors(self, name):
        if name != self.NAME:
            raise KeyError(name)
        ids = sorted(self.vectors)
        return {
            "key": self.vector_key,
            "file_ids": ids,
            "agg": np.stack([self.vectors[i] for i in ids]),
            "filemeta": {
                i: {"filename": f"{i[:4]}.step", "kind": KINDS.get(i, "part")}
                for i in ids
            },
        }

    def write_tags(self, mapping):
        doc = {"version": 1, "parts": {k: {"tags": v} for k, v in mapping.items()}}
        core._index_tags_path(self.NAME).write_text(json.dumps(doc), encoding="utf-8")
        core._tags_cache.clear()

    def read_raw(self):
        return json.loads(core._index_tags_path(self.NAME).read_text(encoding="utf-8"))


class TestBestMatches(unittest.TestCase):
    def test_nearest_tagged_file_of_the_same_kind(self):
        ids = sorted(VECTORS)
        agg = np.stack([VECTORS[i] for i in ids])
        meta = {i: {"kind": KINDS.get(i, "part")} for i in ids}
        out = tag_suggest.best_matches(
            ids, agg, meta, {T1: ["bolt"], T2: ["nut"], TA: ["gearbox"]}
        )
        got = {m[0]: (m[1], m[2], round(m[3], 3)) for m in out["matches"]}
        self.assertEqual(got[U1], ("part", T1, 0.97))
        self.assertEqual(got[U2], ("part", T2, 0.93))
        # U4 is an assembly: it is matched to the tagged assembly, never to a part.
        self.assertEqual(got[U4], ("assembly", TA, 0.95))
        self.assertEqual(out["tagged"], {"part": 2, "assembly": 1})
        self.assertEqual(out["no_source"], [])

    def test_an_assembly_is_never_matched_to_a_part(self):
        ids = [T1, TA, U4]
        agg = np.stack([E[0], E[2], E[0]])   # U4 is identical to the part T1
        meta = {TA: {"kind": "assembly"}, U4: {"kind": "assembly"}}
        out = tag_suggest.best_matches(ids, agg, meta, {T1: ["bolt"], TA: ["gearbox"]})
        self.assertEqual([m[:3] for m in out["matches"]], [(U4, "assembly", TA)])

    def test_kind_without_tagged_files_has_no_source(self):
        ids = sorted(VECTORS)
        agg = np.stack([VECTORS[i] for i in ids])
        meta = {i: {"kind": KINDS.get(i, "part")} for i in ids}
        out = tag_suggest.best_matches(ids, agg, meta, {T1: ["bolt"]})
        self.assertIn((U4, "assembly"), out["no_source"])
        self.assertIn((TA, "assembly"), out["no_source"])


class TestThresholds(unittest.TestCase):
    def test_profile_values(self):
        legacy = score_profile.profile(score_profile.PROFILE_LEGACY)["defaults"]
        v3 = score_profile.profile(score_profile.PROFILE_V3)["defaults"]
        self.assertEqual((legacy["tag_suggest_accept"], legacy["tag_suggest_review"]), (0.94, 0.92))
        self.assertEqual((v3["tag_suggest_accept"], v3["tag_suggest_review"]), (0.85, 0.80))

    def test_omitted_review_never_exceeds_accept(self):
        self.assertEqual(tag_suggest.resolve_thresholds(0.5, None), (0.5, 0.5))
        self.assertEqual(tag_suggest.resolve_thresholds(None, None), (0.94, 0.92))

    def test_review_above_accept_is_rejected(self):
        with self.assertRaises(ValueError):
            tag_suggest.resolve_thresholds(0.8, 0.9)


class TestComputeSuggestions(_SuggestBase):
    def test_legacy_defaults_status_order_and_names(self):
        out = tag_suggest.compute_tag_suggestions(self.NAME)
        self.assertEqual((out["profile"], out["accept"], out["review"]), ("legacy", 0.94, 0.92))
        rows = [(s["file_id"], s["status"]) for s in out["suggestions"]]
        # Highest similarity first; U3 (cos 0) is below review and not listed.
        self.assertEqual(rows, [(U1, "accept"), (U4, "accept"), (U2, "review")])
        first = out["suggestions"][0]
        self.assertEqual(first["name"], "parts/u1.step")       # upload path
        self.assertEqual(first["source_name"], "lib/bolt.step")
        self.assertEqual(first["tags"], ["bolt"])
        u2 = out["suggestions"][2]
        self.assertEqual(u2["tags"], ["nut", "M6"])             # every source tag
        self.assertEqual(u2["name"], "bbbb.step")               # filename fallback
        self.assertEqual(out["summary"], {
            "untagged": 4, "tagged": 3, "accept": 2, "review": 1,
            "below_review": 1, "no_source": 0, "returned": 3, "truncated": False,
            "by_tag": [
                {"tag": "M6", "accept": 0, "review": 1},
                {"tag": "bolt", "accept": 1, "review": 0},
                {"tag": "gearbox", "accept": 1, "review": 0},
                {"tag": "nut", "accept": 0, "review": 1},
            ],
        })
        self.assertIsNone(out["tag"])

    def test_tag_filter_keeps_by_tag_for_every_tag(self):
        out = tag_suggest.compute_tag_suggestions(self.NAME, tag="M6")
        self.assertEqual(out["tag"], "M6")
        # Only U2 would get M6 (with nut); the counts follow the filter.
        self.assertEqual([s["file_id"] for s in out["suggestions"]], [U2])
        self.assertEqual(out["suggestions"][0]["tags"], ["nut", "M6"])
        summary = out["summary"]
        self.assertEqual((summary["accept"], summary["review"], summary["returned"]), (0, 1, 1))
        self.assertEqual(summary["untagged"], 4)
        # by_tag ignores the filter, so the other tags stay selectable.
        self.assertEqual([row["tag"] for row in summary["by_tag"]],
                         ["M6", "bolt", "gearbox", "nut"])
        # An exact name: a tag nobody would get lists nothing; '' means no filter.
        self.assertEqual(tag_suggest.compute_tag_suggestions(self.NAME, tag="m6")["suggestions"], [])
        self.assertEqual(len(tag_suggest.compute_tag_suggestions(self.NAME, tag="")["suggestions"]), 3)

    def test_by_tag_orders_by_count(self):
        self.write_tags({T1: ["bolt"], T2: ["bolt", "M6"], TA: ["gearbox"]})
        out = tag_suggest.compute_tag_suggestions(self.NAME)
        self.assertEqual(out["summary"]["by_tag"][0], {"tag": "bolt", "accept": 1, "review": 1})

    def test_v3_profile_defaults(self):
        with patch.object(score_profile, "_current_checkpoint_name",
                          lambda: "HOOPS_Embeddings_SIGNAL_v3.ckpt"):
            out = tag_suggest.compute_tag_suggestions(self.NAME)
        self.assertEqual((out["profile"], out["accept"], out["review"]), ("v3", 0.85, 0.80))
        self.assertTrue(all(s["status"] == "accept" for s in out["suggestions"]))

    def test_kind_and_limit(self):
        out = tag_suggest.compute_tag_suggestions(self.NAME, kind="part", limit=1)
        self.assertEqual([s["file_id"] for s in out["suggestions"]], [U1])
        self.assertEqual(out["summary"]["untagged"], 3)
        self.assertEqual(out["summary"]["tagged"], 2)
        self.assertTrue(out["summary"]["truncated"])

    def test_explicit_thresholds(self):
        out = tag_suggest.compute_tag_suggestions(self.NAME, accept=0.96, review=0.0)
        status = {s["file_id"]: s["status"] for s in out["suggestions"]}
        self.assertEqual(status, {U1: "accept", U4: "review", U2: "review", U3: "review"})

    def test_cache_follows_tags_and_index(self):
        with patch.object(tag_suggest, "best_matches",
                          wraps=tag_suggest.best_matches) as spy:
            tag_suggest.compute_tag_suggestions(self.NAME)
            tag_suggest.compute_tag_suggestions(self.NAME, kind="part")
            self.assertEqual(spy.call_count, 1)
            # A tag edit changes the ETag: recomputed, and U1 is now a source.
            core.assign_tag(self.NAME, "bolt", [U1])
            out = tag_suggest.compute_tag_suggestions(self.NAME)
            self.assertEqual(spy.call_count, 2)
            self.assertNotIn(U1, [s["file_id"] for s in out["suggestions"]])
            # A rewritten index (new mtime) is recomputed too.
            self.vector_key = ("fake", 2)
            tag_suggest.compute_tag_suggestions(self.NAME)
            self.assertEqual(spy.call_count, 3)

    def test_unknown_index_is_key_error(self):
        with self.assertRaises(KeyError):
            tag_suggest.compute_tag_suggestions("nope")


class TestApplySuggestedTags(_SuggestBase):
    def test_writes_tags_marker_and_updated_by(self):
        result, _etag = core.apply_suggested_tags(
            self.NAME,
            [{"part_id": U2, "tags": ["nut", "M6"], "source_part_id": T2, "similarity": 0.93}],
            client_id="toshi",
        )
        self.assertEqual(result, {"updated": 1, "skipped": []})
        raw = self.read_raw()
        self.assertEqual(raw["version"], 1)
        entry = raw["parts"][U2]
        self.assertEqual(entry["tags"], ["nut", "M6"])
        self.assertEqual(entry["updated_by"], "toshi")
        self.assertEqual(entry["suggested"], {"from": T2, "similarity": 0.93})
        # Read back through the normal path: the marker survives a parse.
        doc, _ = tags._read_tags_document(self.NAME)
        self.assertEqual(doc["parts"][U2]["suggested"]["from"], T2)
        self.assertIn("M6", core.get_tag_vocabulary()["tags"])

    def test_skips_already_tagged_and_unregistered(self):
        self.registered.discard(U3)
        result, _ = core.apply_suggested_tags(self.NAME, [
            {"part_id": T1, "tags": ["x"], "source_part_id": T2},
            {"part_id": U3, "tags": ["x"], "source_part_id": T2},
            {"part_id": U1, "tags": ["bolt"], "source_part_id": T1},
        ])
        self.assertEqual(result["updated"], 1)
        self.assertEqual(result["skipped"], [
            {"part_id": T1, "reason": "already_tagged"},
            {"part_id": U3, "reason": "not_registered"},
        ])
        self.assertEqual(self.read_raw()["parts"][T1]["tags"], ["bolt"])

    def test_invalid_tag_is_rejected_before_writing(self):
        with self.assertRaises(ValueError):
            core.apply_suggested_tags(
                self.NAME, [{"part_id": U1, "tags": ["a/b"], "source_part_id": T1}]
            )
        self.assertNotIn(U1, self.read_raw()["parts"])

    def test_a_later_edit_drops_the_marker(self):
        core.apply_suggested_tags(
            self.NAME, [{"part_id": U1, "tags": ["bolt"], "source_part_id": T1}]
        )
        self.assertIn("suggested", self.read_raw()["parts"][U1])
        core.assign_tag(self.NAME, "M6", [U1])
        self.assertNotIn("suggested", self.read_raw()["parts"][U1])

    def test_malformed_marker_is_dropped_not_fatal(self):
        doc = {"version": 1, "parts": {
            U1: {"tags": ["bolt"], "suggested": "yes"},
            U2: {"tags": ["nut"], "suggested": {"from": T2, "similarity": "high"}},
        }}
        parsed = core._parse_tags_document(doc, pathlib.Path("tags.json"))
        self.assertNotIn("suggested", parsed["parts"][U1])
        self.assertEqual(parsed["parts"][U2]["suggested"], {"from": T2})


class TestEndpoints(_SuggestBase):
    def setUp(self):
        super().setUp()
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers.similarity import router

        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)

    def url(self, suffix):
        return f"/similarity/index/{self.NAME}/tag-suggestions{suffix}"

    def test_get_then_adopt_then_recompute(self):
        resp = self.client.get(self.url(""))
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["suggestions"][0]["file_id"], U1)
        adopt = [
            {"file_id": s["file_id"], "tags": s["tags"],
             "source_file_id": s["source_file_id"], "similarity": s["similarity"]}
            for s in body["suggestions"] if s["status"] == "accept"
        ]
        resp = self.client.post(self.url("/adopt"), json={"items": adopt},
                                headers={"X-Client-Id": "toshi"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"updated": 2, "skipped": []})
        self.assertTrue(resp.headers["ETag"].startswith('"'))
        again = self.client.get(self.url("")).json()
        self.assertEqual([s["file_id"] for s in again["suggestions"]], [U2])

    def test_tag_query(self):
        body = self.client.get(self.url("?tag=bolt")).json()
        self.assertEqual(body["tag"], "bolt")
        self.assertEqual([s["file_id"] for s in body["suggestions"]], [U1])
        self.assertEqual(len(body["summary"]["by_tag"]), 4)
        self.assertIsNone(self.client.get(self.url("")).json()["tag"])

    def test_errors(self):
        self.assertEqual(self.client.get(
            "/similarity/index/nope/tag-suggestions").status_code, 404)
        self.assertEqual(self.client.get(
            self.url("?accept=0.8&review=0.9")).status_code, 400)
        self.assertEqual(self.client.post(
            self.url("/adopt"), json={"items": []}).status_code, 422)
        stale = self.client.post(
            self.url("/adopt"),
            json={"items": [{"file_id": U1, "tags": ["bolt"], "source_file_id": T1}]},
            headers={"If-Match": '"stale"'},
        )
        self.assertEqual(stale.status_code, 412)


# Per-tag thresholds. Six "bracket" members sit 45 degrees apart in one plane,
# so every member's nearest other member is at cos 45 deg = 0.7071: the tag's
# own accept and review are both 0.7071. "pin" has two members only, too few
# for its own thresholds, so it keeps the global (legacy 0.94 / 0.92) pair.
def _in_plane(deg):
    r = np.deg2rad(deg)
    v = np.zeros(8, dtype=np.float32)
    v[0], v[1] = np.cos(r), np.sin(r)
    return v


B = ["%02d" % i + "b" * 62 for i in range(6)]       # bracket members
P1, P2 = "e" * 64, "f" * 64                            # pin members
UA, UB, UC, UD = ("9" * 63 + c for c in "abcd")
COS45 = float(np.cos(np.deg2rad(45)))
PER_TAG_VECTORS = {
    **{b: _in_plane(45 * i) for i, b in enumerate(B)},
    P1: np.eye(8, dtype=np.float32)[4],
    P2: _vec_at(np.eye(8)[4], np.eye(8)[5], 0.99),
    UA: _in_plane(10),                                  # 0.985 to B[0]
    UB: _in_plane(22.5),                                # 0.924 to B[0]/B[1]
    UC: _vec_at(_in_plane(0), np.eye(8)[6], 0.60),      # 0.60 to B[0]
    UD: _vec_at(np.eye(8)[4], np.eye(8)[7], 0.93),      # 0.93 to P1
}


class TestTagStats(unittest.TestCase):
    def test_nearest_member_per_tag_and_kind(self):
        ids = sorted(PER_TAG_VECTORS)
        agg = np.stack([PER_TAG_VECTORS[i] for i in ids])
        tags_map = {b: ["bracket"] for b in B}
        tags_map.update({P1: ["pin"], P2: ["pin"]})
        stats = tag_suggest.tag_stats(ids, agg, {}, tags_map)
        self.assertEqual(set(stats), {("part", "bracket"), ("part", "pin")})
        self.assertEqual(len(stats[("part", "bracket")]), 6)
        for v in stats[("part", "bracket")]:
            self.assertAlmostEqual(v, COS45, places=5)
        self.assertAlmostEqual(stats[("part", "pin")][0], 0.99, places=5)

    def test_single_member_tags_have_no_stats(self):
        stats = tag_suggest.tag_stats([T1], np.stack([E[0]]), {}, {T1: ["bolt"]})
        self.assertEqual(stats, {})

    def test_thresholds_quantile_floor_and_min_members(self):
        values = sorted([0.2, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 1.0])
        table = tag_suggest.per_tag_thresholds(
            {("part", "t"): values, ("part", "few"): [0.1, 0.2]}, 0.85, 0.8
        )
        self.assertNotIn(("part", "few"), table)
        th = table[("part", "t")]
        self.assertAlmostEqual(th["accept"], 0.5, places=4)      # 10th percentile
        self.assertAlmostEqual(th["review"], 0.3, places=4)      # min 0.2 -> floor
        self.assertEqual(th["members"], 11)
        self.assertAlmostEqual(th["median"], 0.9, places=4)

    def test_review_never_exceeds_accept(self):
        table = tag_suggest.per_tag_thresholds({("part", "t"): [0.1] * 5}, 0.85, 0.8)
        th = table[("part", "t")]
        self.assertLessEqual(th["review"], th["accept"])

    def test_rank(self):
        self.assertEqual(tag_suggest._tag_rank([0.5, 0.6, 0.7, 0.8], 0.65), 0.5)
        self.assertEqual(tag_suggest._tag_rank([0.5, 0.6, 0.7, 0.8], 0.9), 1.0)
        self.assertEqual(tag_suggest._tag_rank([0.5, 0.6, 0.7, 0.8], 0.4), 0.0)


class TestPerTagSuggestions(_SuggestBase):
    def setUp(self):
        super().setUp()
        self.vectors = dict(PER_TAG_VECTORS)
        self.registered = set(self.vectors)
        mapping = {b: ["bracket"] for b in B}
        mapping.update({P1: ["pin"], P2: ["pin"]})
        self.write_tags(mapping)
        tag_suggest.clear_cache()

    def rows(self, **kw):
        out = tag_suggest.compute_tag_suggestions(self.NAME, **kw)
        return out, {s["file_id"]: s for s in out["suggestions"]}

    def test_global_mode_is_unchanged(self):
        out, rows = self.rows()
        self.assertEqual(out["thresholds"], "global")
        self.assertNotIn("per_tag", out)
        self.assertEqual(rows[UA]["status"], "accept")
        self.assertEqual(rows[UB]["status"], "review")
        self.assertEqual(rows[UD]["status"], "review")
        self.assertNotIn(UC, rows)
        self.assertNotIn("tag_rank", rows[UA])

    def test_per_tag_mode_uses_each_tags_own_thresholds(self):
        out, rows = self.rows(thresholds="per_tag")
        self.assertEqual(out["thresholds"], "per_tag")
        self.assertEqual(out["per_tag"]["min_members"], tag_suggest.PER_TAG_MIN_MEMBERS)
        # 0.924 is below the global accept but above the bracket's own 0.7071.
        self.assertEqual(rows[UB]["status"], "accept")
        self.assertEqual(rows[UB]["thresholds_from"], "bracket")
        self.assertAlmostEqual(rows[UB]["accept_threshold"], COS45, places=3)
        self.assertEqual(rows[UB]["tag_rank"], 1.0)
        # 0.60 is below the bracket's review: not listed, counted as below.
        self.assertNotIn(UC, rows)
        self.assertEqual(out["summary"]["below_review"], 1)
        # "pin" has two members: the global pair, and no rank.
        self.assertEqual(rows[UD]["status"], "review")
        self.assertEqual(rows[UD]["thresholds_from"], "global")
        self.assertIsNone(rows[UD]["tag_rank"])
        self.assertEqual(rows[UD]["accept_threshold"], out["accept"])

    def test_by_tag_carries_the_tags_thresholds(self):
        out, _rows = self.rows(thresholds="per_tag")
        by = {r["tag"]: r for r in out["summary"]["by_tag"]}
        self.assertEqual((by["bracket"]["accept"], by["bracket"]["review"]), (2, 0))
        self.assertEqual(by["bracket"]["members"], 6)
        self.assertAlmostEqual(by["bracket"]["review_threshold"], COS45, places=3)
        self.assertNotIn("members", by["pin"])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            tag_suggest.compute_tag_suggestions(self.NAME, thresholds="nope")

    def test_a_new_member_is_used_at_once(self):
        _out, rows = self.rows(thresholds="per_tag")
        self.assertAlmostEqual(rows[UB]["similarity"], 0.9239, places=3)
        # A new bracket right next to UB: the cache is rebuilt for the new
        # tags.json, UB's source and the tag's member count follow.
        new = "7" * 64
        self.vectors[new] = _in_plane(20)
        self.registered = set(self.vectors)
        self.vector_key = ("fake", 2)
        mapping = {b: ["bracket"] for b in B + [new]}
        mapping.update({P1: ["pin"], P2: ["pin"]})
        self.write_tags(mapping)
        out, rows = self.rows(thresholds="per_tag")
        self.assertEqual(rows[UB]["source_file_id"], new)
        self.assertGreater(rows[UB]["similarity"], 0.99)
        by = {r["tag"]: r for r in out["summary"]["by_tag"]}
        self.assertEqual(by["bracket"]["members"], 7)


class TestPerTagEndpoint(TestPerTagSuggestions):
    def setUp(self):
        super().setUp()
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers.similarity import router

        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)

    def test_query_parameter(self):
        url = f"/similarity/index/{self.NAME}/tag-suggestions"
        body = self.client.get(url + "?thresholds=per_tag").json()
        self.assertEqual(body["thresholds"], "per_tag")
        rows = {s["file_id"]: s for s in body["suggestions"]}
        self.assertEqual(rows[UB]["thresholds_from"], "bracket")
        self.assertEqual(self.client.get(url).json()["thresholds"], "global")
        self.assertEqual(self.client.get(url + "?thresholds=nope").status_code, 422)


if __name__ == "__main__":
    unittest.main()
