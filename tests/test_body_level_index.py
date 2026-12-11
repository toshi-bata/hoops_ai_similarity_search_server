"""SDK-free unit tests for the body-level named-index migration.

Covers the pure/testable pieces of the schema-v2 change:
  * per-file_id search dedup (keep best score, rank, truncate)
  * ``list_index_parts`` paging bounds (offset past end, limit clamp)
  * schema fallback (index.json / model.json / neither)
  * OBB serialisation guard (drop when > 512 bytes or not JSON-serialisable)
  * per-part asset resolution path-traversal protection
  * index statistics via the public FaissVectorStore API (1.2) and the 1.1 fallback

FaissVectorStore is faked; no HOOPS AI license is required.
"""

import os
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import core
import index_registry
import embeddings
import storage
import config


def _hit(id_, score):
    return SimpleNamespace(id=id_, score=score, metadata={"file_id": id_})


class TestObbSerializationGuard(unittest.TestCase):
    def test_small_value_kept(self):
        val = {"min": [0.0, 0.0, 0.0], "max": [1.0, 2.0, 3.0]}
        out = core._obb_meta_value(val)
        self.assertIsInstance(out, str)
        self.assertIn("min", out)

    def test_oversize_value_dropped(self):
        val = {"data": list(range(500))}  # serialises to well over 512 bytes
        self.assertIsNone(core._obb_meta_value(val))

    def test_non_serializable_dropped(self):
        self.assertIsNone(core._obb_meta_value({1, 2, 3}))  # set is not JSON

    def test_boundary_512(self):
        # Construct a value whose JSON is exactly <= 512 bytes and just over.
        ok = {"s": "x" * 400}
        self.assertIsNotNone(core._obb_meta_value(ok))
        too_big = {"s": "x" * 520}
        self.assertIsNone(core._obb_meta_value(too_big))


class TestSchemaFallback(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = config.INDEXES_DIR
        config.INDEXES_DIR = pathlib.Path(self._tmp.name)

    def tearDown(self):
        config.INDEXES_DIR = self._orig
        self._tmp.cleanup()

    def _mk(self, name):
        d = config.INDEXES_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def test_index_json_takes_precedence(self):
        d = self._mk("a")
        (d / "index.json").write_text('{"model": "signal", "schema_version": 2}')
        (d / "model.json").write_text('{"model": "legacy"}')
        schema = index_registry._load_index_schema("a")
        self.assertEqual(schema, {"schema_version": 2})

    def test_model_json_only_is_schema_1(self):
        d = self._mk("b")
        (d / "model.json").write_text('{"model": "signal"}')
        schema = index_registry._load_index_schema("b")
        self.assertEqual(schema, {"schema_version": 1})

    def test_neither_is_legacy_schema_1(self):
        self._mk("c")
        schema = index_registry._load_index_schema("c")
        self.assertEqual(schema, {"schema_version": 1})

    def test_legacy_model_field_is_ignored(self):
        d = self._mk("d")
        (d / "index.json").write_text('{"model": "signal", "schema_version": 2}')
        schema = index_registry._load_index_schema("d")
        self.assertEqual(schema, {"schema_version": 2})
        self.assertNotIn("model", schema)


class TestResolveIndexAssetTraversal(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = config.INDEXES_DIR
        config.INDEXES_DIR = pathlib.Path(self._tmp.name)
        # Create a valid thumbnail and a secret file outside the index dir.
        self.idx = config.INDEXES_DIR / "idx"
        (self.idx / "thumbnails").mkdir(parents=True, exist_ok=True)
        self.part_id = "a" * 64
        (self.idx / "thumbnails" / f"{self.part_id}.png").write_bytes(b"png")
        (config.INDEXES_DIR / "secret.png").write_bytes(b"secret")

    def tearDown(self):
        config.INDEXES_DIR = self._orig
        self._tmp.cleanup()

    def test_valid_part_resolves(self):
        path = index_registry._resolve_index_asset("idx", self.part_id, "thumbnail")
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())

    def test_missing_part_returns_none(self):
        self.assertIsNone(index_registry._resolve_index_asset("idx", "b" * 64, "thumbnail"))

    def test_traversal_part_id_returns_none(self):
        # Attempt to escape the index directory via a crafted part_id.
        malicious = os.path.join("..", "..", "secret")
        self.assertIsNone(index_registry._resolve_index_asset("idx", malicious, "thumbnail"))

    def test_unknown_asset_returns_none(self):
        self.assertIsNone(index_registry._resolve_index_asset("idx", self.part_id, "bogus"))


class TestListIndexPartsPaging(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = config.INDEXES_DIR
        config.INDEXES_DIR = pathlib.Path(self._tmp.name)
        (config.INDEXES_DIR / "idx").mkdir(parents=True, exist_ok=True)
        core._save_index_schema("idx", 2)

        # Fake vs: 5 files, each with a couple of body rows (metadata repeats).
        self._metas = []
        for i in range(5):
            fid = f"{i:064d}"
            kind = "assembly" if i % 2 == 0 else "part"
            bodies = 3 if kind == "assembly" else 1
            for _ in range(bodies):
                self._metas.append(
                    {
                        "file_id": fid,
                        "filename": f"file{i}.step",
                        "kind": kind,
                        "bodies": bodies,
                        "registered_at": "2026-01-01T00:00:00Z",
                    }
                )
        vs = MagicMock()
        vs.iter_metadata.side_effect = lambda: iter(self._metas)
        index_registry._named_indexes["idx"] = vs

    def tearDown(self):
        index_registry._named_indexes.pop("idx", None)
        config.INDEXES_DIR = self._orig
        self._tmp.cleanup()

    def test_total_is_distinct_files(self):
        result = core.list_index_parts("idx", offset=0, limit=100)
        self.assertEqual(result["total"], 5)
        self.assertEqual(len(result["items"]), 5)

    def test_offset_past_end_returns_empty(self):
        result = core.list_index_parts("idx", offset=99, limit=10)
        self.assertEqual(result["total"], 5)
        self.assertEqual(result["items"], [])
        self.assertEqual(result["offset"], 99)

    def test_limit_clamped_low(self):
        result = core.list_index_parts("idx", offset=0, limit=0)
        self.assertEqual(result["limit"], 1)
        self.assertEqual(len(result["items"]), 1)

    def test_limit_clamped_high(self):
        result = core.list_index_parts("idx", offset=0, limit=999999)
        self.assertEqual(result["limit"], 2000)

    def test_negative_offset_clamped(self):
        result = core.list_index_parts("idx", offset=-5, limit=10)
        self.assertEqual(result["offset"], 0)

    def test_kind_filter(self):
        parts = core.list_index_parts("idx", offset=0, limit=100, kind="part")
        self.assertTrue(all(it["kind"] == "part" for it in parts["items"]))
        self.assertEqual(parts["total"], 2)  # i=1,3 are parts

        asms = core.list_index_parts("idx", offset=0, limit=100, kind="assembly")
        self.assertEqual(asms["total"], 3)  # i=0,2,4

    def test_item_shape(self):
        result = core.list_index_parts("idx", offset=0, limit=1)
        item = result["items"][0]
        self.assertIn("has_thumbnail", item)
        self.assertIn("has_scs", item)
        self.assertFalse(item["has_thumbnail"])  # no asset files created
        self.assertFalse(item["has_scs"])


class TestEmbedBodiesMissingFiles(unittest.TestCase):
    """Files that embed_shape_batch silently skips must surface in errors."""

    def setUp(self):
        import types

        # Fake the hoops_ai.ml.embeddings symbols that _embed_bodies_for_index
        # imports, so no SDK/license is needed.
        self._saved_mods = {}
        for name in ("hoops_ai", "hoops_ai.ml", "hoops_ai.ml.embeddings"):
            self._saved_mods[name] = sys.modules.get(name)
        pkg = types.ModuleType("hoops_ai")
        ml = types.ModuleType("hoops_ai.ml")
        emb = types.ModuleType("hoops_ai.ml.embeddings")

        class _Embedding:
            def __init__(self, values, model, dim):
                self.values, self.model, self.dim = values, model, dim

        class _VectorRecord:
            def __init__(self, id, embedding, metadata):
                self.id, self.embedding, self.metadata = id, embedding, metadata

        emb.Embedding = _Embedding
        emb.VectorRecord = _VectorRecord
        pkg.ml = ml
        ml.embeddings = emb
        sys.modules["hoops_ai"] = pkg
        sys.modules["hoops_ai.ml"] = ml
        sys.modules["hoops_ai.ml.embeddings"] = emb

        self._tmp = tempfile.TemporaryDirectory()
        self._uploads = tempfile.TemporaryDirectory()
        self._orig_idx = config.INDEXES_DIR
        config.INDEXES_DIR = pathlib.Path(self._tmp.name)

        # Three real CAD files so path .resolve() round-trips inside _fid_for_row.
        self.fids = []
        self.paths = {}
        self.filenames = {}
        for i in range(3):
            fid = f"{i:064d}"
            fname = f"file{i}.step"
            p = pathlib.Path(self._uploads.name) / f"{fid}_{fname}"
            p.write_bytes(b"x")
            self.fids.append(fid)
            self.paths[fid] = p
            self.filenames[fid] = fname

        self._orig_get_embedder = embeddings.get_embedder
        self._orig_find = storage.find_persistent_CAD_file
        storage.find_persistent_CAD_file = lambda fid: self.paths[fid]

    def tearDown(self):
        embeddings.get_embedder = self._orig_get_embedder
        storage.find_persistent_CAD_file = self._orig_find
        config.INDEXES_DIR = self._orig_idx
        self._tmp.cleanup()
        self._uploads.cleanup()
        for name, mod in self._saved_mods.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod

    def _install_embedder(self, errors_meta, include_errors=True):
        """Fake embedder whose batch returns rows for the first two files only
        (file index 0 gets 2 body rows, file index 1 gets 1), skipping file 2.
        """
        import numpy as np

        def _embed_shape_batch(paths, show_progress=False, specifications=None, **kwargs):
            # paths[0] -> 2 rows, paths[1] -> 1 row; paths[2] is skipped.
            ids = [paths[0], paths[0], paths[1]]
            values = np.ones((3, 4), dtype=np.float32)
            meta = {
                "kind": ["assembly", "assembly", "part"],
                "failed_count": 1,
                "total_processed": 3,
            }
            if include_errors:
                meta["errors"] = errors_meta
            return SimpleNamespace(ids=ids, values=values, metadata=meta)

        embedder = SimpleNamespace(
            model_name="fake-model", embed_shape_batch=_embed_shape_batch
        )
        embeddings.get_embedder = lambda: embedder

    def test_missing_file_reported_with_list_errors(self):
        skipped = self.filenames[self.fids[2]]
        self._install_embedder([{"file": skipped, "error": "CAD load failed"}])
        records, errors = index_registry._embed_bodies_for_index(self.fids, "idx")

        # Two successful files became records; the skipped one is in errors.
        self.assertEqual({r.id for r in records}, {self.fids[0], self.fids[1]})
        self.assertEqual(len(records), 3)  # 2 rows + 1 row
        err_ids = {e["file_id"] for e in errors}
        self.assertIn(self.fids[2], err_ids)
        detail = next(e["detail"] for e in errors if e["file_id"] == self.fids[2])
        self.assertEqual(detail, "CAD load failed")
        self.assertTrue(detail)

    def test_detail_never_empty_or_none(self):
        self._install_embedder([{"file": self.filenames[self.fids[2]], "error": ""}])
        _records, errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        detail = next(e["detail"] for e in errors if e["file_id"] == self.fids[2])
        self.assertIsNotNone(detail)
        self.assertNotEqual(detail, "")

    def test_dict_errors_structure(self):
        skipped_fname = self.filenames[self.fids[2]]
        self._install_embedder({skipped_fname: "timeout while loading"})
        _records, errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        detail = next(e["detail"] for e in errors if e["file_id"] == self.fids[2])
        self.assertEqual(detail, "timeout while loading")

    def test_missing_errors_key_falls_back(self):
        self._install_embedder(None, include_errors=False)
        _records, errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        detail = next(e["detail"] for e in errors if e["file_id"] == self.fids[2])
        self.assertTrue(detail)
        self.assertIn("embedding produced no rows", detail)

    def test_unrelated_list_errors_falls_back(self):
        # errors present but with no entry matching the skipped file.
        self._install_embedder([{"file": "someone_else.step", "error": "boom"}])
        _records, errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        detail = next(e["detail"] for e in errors if e["file_id"] == self.fids[2])
        self.assertIn("embedding produced no rows", detail)

    def test_success_not_dragged_down_by_failure(self):
        self._install_embedder([{"file": self.filenames[self.fids[2]], "error": "x"}])
        records, errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        added_files = {r.id for r in records}
        self.assertEqual(len(added_files), 2)
        self.assertNotIn(self.fids[2], added_files)

    def test_warns_when_errors_metadata_has_unexpected_type(self):
        # A dict still works via the fallback, but must not degrade silently.
        self._install_embedder({self.filenames[self.fids[2]]: "boom"})
        with self.assertLogs(index_registry.logger, level="WARNING") as cm:
            index_registry._embed_bodies_for_index(self.fids, "idx")
        self.assertTrue(
            any("unexpected type" in m for m in cm.output),
            f"expected an unexpected-type warning, got: {cm.output}",
        )

    def test_warns_when_no_error_entry_matches_the_failed_file(self):
        # Non-empty list whose entries reference some other file, and no
        # error_summary.json to fall back on: the gap must be announced.
        self._install_embedder(["Failed to compute embedding for /other/file.step: boom"])
        with self.assertLogs(index_registry.logger, level="WARNING") as cm:
            _records, errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        self.assertTrue(
            any("reasons are unreliable" in m for m in cm.output),
            f"expected an unattributable-reason warning, got: {cm.output}",
        )
        detail = next(e["detail"] for e in errors if e["file_id"] == self.fids[2])
        self.assertEqual(detail, core._EMBED_ERROR_DEFAULT)

    def test_no_degradation_warning_on_the_expected_format(self):
        path = str(self.paths[self.fids[2]].resolve())
        self._install_embedder(
            ["Failed to compute embedding for {}: bad format".format(path)]
        )
        with self.assertLogs(index_registry.logger, level="WARNING") as cm:
            # Emit a sentinel so assertLogs never fails on "no logs at all".
            index_registry.logger.warning("sentinel")
            index_registry._embed_bodies_for_index(self.fids, "idx")
        joined = " ".join(cm.output)
        self.assertNotIn("unexpected type", joined)
        self.assertNotIn("format may have changed", joined)


    # hoops_ai 1.2's bars as one parallel run draws them on Windows: packs,
    # the one-by-one retry of the failed packs, then inference -- which the
    # SDK draws only with show_progress=True.
    _BARS_1_2 = (
        "\rEncoding CAD packs: 100%|██████████| 3/3 "
        "[00:11<00:00,  3.70s/it, pool=1, errors=1, heavy=0]",
        "\rEncoding CAD packs: 100%|██████████| 1/1 "
        "[00:02<00:00,  2.00s/it, pool=1, errors=0, heavy=0]",
        "\rEmbedding bodies:   3%|▎         | 36/1268 [00:38<15:02,  1.36it/s]",
    )

    def _install_drawing_embedder(self):
        import numpy as np

        seen_flags = []

        def _embed_shape_batch(paths, show_progress=False, specifications=None, **kwargs):
            seen_flags.append(show_progress)
            for line in self._BARS_1_2:
                if show_progress or not line.startswith("\rEmbedding bodies"):
                    sys.stderr.write(line)
            return SimpleNamespace(
                ids=list(paths), values=np.ones((len(paths), 4), dtype=np.float32),
                metadata={"kind": ["part"] * len(paths)},
            )

        embeddings.get_embedder = lambda: SimpleNamespace(
            model_name="fake-model", embed_shape_batch=_embed_shape_batch
        )
        return seen_flags

    def test_show_progress_is_on_only_while_progress_is_captured(self):
        flags = self._install_drawing_embedder()
        index_registry._embed_bodies_for_index(self.fids, "idx")
        index_registry._embed_bodies_for_index(
            self.fids, "idx", progress_cb=lambda *a: None
        )
        self.assertEqual(flags, [False, True])

    def test_inference_bar_reaches_the_progress_callback(self):
        # hoops_ai 1.2 gates "Embedding bodies" on show_progress; with it off
        # the job record never saw the inference phase.
        self._install_drawing_embedder()
        seen = []
        index_registry._embed_bodies_for_index(
            self.fids, "idx", progress_cb=lambda *a: seen.append(a)
        )
        self.assertEqual(
            [s[:3] for s in seen],
            [("embedding", 3, 3), ("heavy", 1, 1), ("inference", 36, 1268)],
        )


class TestEmbedBodiesAssetSources(unittest.TestCase):
    """Per-body png/kind/obb from hoops_ai 1.2 ``batch.bodies`` and 1.1 metadata."""

    setUp = TestEmbedBodiesMissingFiles.setUp
    tearDown = TestEmbedBodiesMissingFiles.tearDown

    def _install(self, make_batch):
        """*make_batch(paths, images_dir)* returns the fake EmbeddingBatch.

        File 0 gets two body rows, file 1 one row; each file writes
        ``<hash>_white.png`` + ``<hash>.scs`` into images_out_dir.
        """
        import numpy as np

        def _embed_shape_batch(paths, show_progress=False, specifications=None, **kwargs):
            out = pathlib.Path(specifications["images_out_dir"])
            for n in range(2):
                (out / f"h{n}_white.png").write_bytes(b"png")
                (out / f"h{n}.scs").write_bytes(b"scs")
            ids = [paths[0], paths[0], paths[1]]
            values = np.ones((3, 4), dtype=np.float32)
            return make_batch(ids, values)

        embeddings.get_embedder = lambda: SimpleNamespace(
            model_name="fake-model", embed_shape_batch=_embed_shape_batch
        )

    @staticmethod
    def _body(cad_file, body_index, png, kind, obb):
        import numpy as np

        rec = SimpleNamespace(
            cad_file=cad_file,
            body_index=body_index,
            png_path=png,
            kind=kind,
            oriented_bounding_box=np.asarray(obb, dtype=np.float32),
        )
        rec.to_metadata = lambda: dict(vars(rec))
        return rec

    def _v12_batch(self, ids, values, bodies=None):
        if bodies is None:
            bodies = [
                self._body(ids[0], 0, "h0_white.png", "assembly", [13.67, 17.74, 18.96]),
                self._body(ids[0], 1, "h0_white.png", "assembly", [1.0, 2.0, 3.0]),
                self._body(ids[2], 0, "h1_white.png", "part", [4.5, 5.5, 6.5]),
            ]
        return SimpleNamespace(
            ids=ids,
            values=values,
            bodies=bodies,
            metadata={"failed_count": 1, "total_processed": 3, "num_workers": 1, "errors": []},
        )

    def _by_fid(self, records):
        out = {}
        for r in records:
            out.setdefault(r.id, []).append(r.metadata)
        return out

    def _assert_assets(self, records, kinds, obbs):
        import json

        idx = config.INDEXES_DIR / "idx"
        by_fid = self._by_fid(records)
        for n, fid in enumerate(self.fids[:2]):
            for m in by_fid[fid]:
                self.assertEqual(m["thumbnail"], f"thumbnails/{fid}.png")
                self.assertEqual(m["scs"], f"scs/{fid}.scs")
                self.assertEqual(m["kind"], kinds[n])
                self.assertIsInstance(m["obb"], str)
                self.assertEqual(json.loads(m["obb"]), obbs[n])
            self.assertTrue((idx / "thumbnails" / f"{fid}.png").is_file())
            self.assertTrue((idx / "scs" / f"{fid}.scs").is_file())

    def test_v12_bodies_fill_thumbnail_scs_obb_kind(self):
        self._install(self._v12_batch)
        with self.assertLogs(index_registry.logger, level="INFO") as cm:
            records, _errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        self.assertEqual(len(records), 3)
        # OBB is taken from the first body row of each file, stored as the
        # same JSON-string form _obb_meta_value produced for hoops_ai 1.1.
        self._assert_assets(
            records, ["assembly", "part"], [[13.67, 17.74, 18.96], [4.5, 5.5, 6.5]]
        )
        self.assertIn(
            core._obb_meta_value([13.67, 17.74, 18.96]),
            {m["obb"] for m in self._by_fid(records)[self.fids[0]]},
        )
        self.assertTrue(
            any("[EMBED] assets: thumbnails=2/2 scs=2/2 obb=2/2" in m for m in cm.output),
            cm.output,
        )

    def test_v11_metadata_still_supported(self):
        def make(ids, values):
            return SimpleNamespace(
                ids=ids,
                values=values,
                metadata={
                    "png_paths": ["h0_white.png", "h0_white.png", "h1_white.png"],
                    "kind": ["assembly", "assembly", "part"],
                    "oriented_bounding_box": {
                        ids[0]: {"min": [0, 0, 0], "max": [1, 2, 3]},
                        ids[2]: [7.0, 8.0, 9.0],
                    },
                    "failed_count": 1,
                },
            )

        self._install(make)
        records, _errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        self._assert_assets(
            records,
            ["assembly", "part"],
            [{"min": [0, 0, 0], "max": [1, 2, 3]}, [7.0, 8.0, 9.0]],
        )

    def test_bodies_length_mismatch_warns_and_registers(self):
        def make(ids, values):
            batch = self._v12_batch(ids, values)
            batch.bodies = batch.bodies[:2]
            return batch

        self._install(make)
        with self.assertLogs(index_registry.logger, level="INFO") as cm:
            records, _errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        self.assertEqual(len(records), 3)
        warnings = [m for m in cm.output if m.startswith("WARNING") and "batch.bodies" in m]
        self.assertEqual(len(warnings), 1, cm.output)
        by_fid = self._by_fid(records)
        for m in by_fid[self.fids[0]] + by_fid[self.fids[1]]:
            self.assertNotIn("thumbnail", m)
            self.assertNotIn("scs", m)
            self.assertNotIn("obb", m)
        # kind falls back to the body count.
        self.assertEqual(by_fid[self.fids[0]][0]["kind"], "assembly")
        self.assertEqual(by_fid[self.fids[1]][0]["kind"], "part")
        self.assertTrue(
            any("[EMBED] assets: thumbnails=0/2 scs=0/2 obb=0/2" in m for m in cm.output),
            cm.output,
        )

    def test_multi_body_file_moves_assets_once(self):
        self._install(self._v12_batch)
        moves = []
        real_move = index_registry.shutil.move

        def _spy(src, dst):
            moves.append((src, dst))
            return real_move(src, dst)

        with patch.object(index_registry.shutil, "move", side_effect=_spy):
            index_registry._embed_bodies_for_index(self.fids, "idx")
        dsts = [pathlib.Path(d).name for _s, d in moves]
        self.assertEqual(dsts.count(f"{self.fids[0]}.png"), 1)
        self.assertEqual(dsts.count(f"{self.fids[0]}.scs"), 1)
        self.assertEqual(len(moves), 4)  # 2 files x (png + scs)


class TestEmbedErrorDetail(unittest.TestCase):
    """Reason extraction from batch.metadata['errors'].

    The real shape observed on hoops_ai 1.1.0 is a list of plain strings:
      "Failed to compute embedding for <abs path>: <reason>"
    """

    REAL_REASON = "Error in generating scs image for file {p}"
    REAL_MSG = "Failed to compute embedding for {p}: " + REAL_REASON

    def test_real_observed_string_format(self):
        p = os.path.join("root", "temp", "broken.stp")
        errs = [self.REAL_MSG.format(p=p)]
        out = core._embed_error_detail(errs, "a" * 64, "broken.stp", p)
        # Kept verbatim: the message is short and already names the file.
        self.assertEqual(out, self.REAL_MSG.format(p=p))

    def test_similar_filename_does_not_false_match(self):
        # Regression: substring matching made "0.stp" match "100.stp".
        other = os.path.join("root", "mix", "100.stp")
        mine = os.path.join("root", "mix", "0.stp")
        errs = [self.REAL_MSG.format(p=other)]
        out = core._embed_error_detail(errs, "b" * 64, "0.stp", mine)
        self.assertIn("embedding produced no rows", out)

    def test_correct_entry_picked_among_several(self):
        a = os.path.join("root", "mix", "1.stp")
        b = os.path.join("root", "mix", "10.stp")
        errs = [
            "Failed to compute embedding for {}: reason A".format(a),
            "Failed to compute embedding for {}: reason B".format(b),
        ]
        self.assertEqual(core._embed_error_detail(errs, "c" * 64, "10.stp", b), errs[1])
        self.assertEqual(core._embed_error_detail(errs, "d" * 64, "1.stp", a), errs[0])

    def test_unparseable_string_kept_verbatim(self):
        p = os.path.join("root", "temp", "x.stp")
        errs = ["something odd happened with " + p]
        out = core._embed_error_detail(errs, "e" * 64, "x.stp", p)
        self.assertEqual(out, "something odd happened with " + p)

    def test_dict_keyed_by_path(self):
        p = os.path.join("root", "temp", "x.stp")
        out = core._embed_error_detail({p: "timeout"}, "f" * 64, "x.stp", p)
        self.assertEqual(out, "timeout")

    def test_list_of_dicts(self):
        p = os.path.join("root", "temp", "x.stp")
        errs = [{"file": p, "detail": "load failed"}]
        out = core._embed_error_detail(errs, "0" * 64, "x.stp", p)
        self.assertEqual(out, "load failed")

    def test_empty_and_none_fall_back(self):
        p = os.path.join("root", "temp", "x.stp")
        for errs in (None, [], {}, "", 123):
            out = core._embed_error_detail(errs, "1" * 64, "x.stp", p)
            self.assertIn("embedding produced no rows", out)
            self.assertTrue(out)

    def test_matched_but_blank_reason_falls_back(self):
        p = os.path.join("root", "temp", "x.stp")
        errs = [{"file": p, "detail": "", "message": None}]
        out = core._embed_error_detail(errs, "2" * 64, "x.stp", p)
        self.assertTrue(out.strip())

    def test_matches_by_file_id(self):
        fid = "3" * 64
        errs = ["embedding failed for " + fid]
        out = core._embed_error_detail(errs, fid, "x.stp", os.path.join("root", "x.stp"))
        self.assertEqual(out, "embedding failed for " + fid)


class TestEmbedBodiesOrdering(unittest.TestCase):
    """Records must be written in the caller's file_ids order, not the order
    embed_shape_batch happens to finish its per-file workers in."""

    def setUp(self):
        import types

        self._saved_mods = {}
        for name in ("hoops_ai", "hoops_ai.ml", "hoops_ai.ml.embeddings"):
            self._saved_mods[name] = sys.modules.get(name)
        pkg = types.ModuleType("hoops_ai")
        ml = types.ModuleType("hoops_ai.ml")
        emb = types.ModuleType("hoops_ai.ml.embeddings")

        class _Embedding:
            def __init__(self, values, model, dim):
                self.values, self.model, self.dim = values, model, dim

        class _VectorRecord:
            def __init__(self, id, embedding, metadata):
                self.id, self.embedding, self.metadata = id, embedding, metadata

        emb.Embedding = _Embedding
        emb.VectorRecord = _VectorRecord
        pkg.ml = ml
        ml.embeddings = emb
        sys.modules["hoops_ai"] = pkg
        sys.modules["hoops_ai.ml"] = ml
        sys.modules["hoops_ai.ml.embeddings"] = emb

        self._tmp = tempfile.TemporaryDirectory()
        self._uploads = tempfile.TemporaryDirectory()
        self._orig_idx = config.INDEXES_DIR
        config.INDEXES_DIR = pathlib.Path(self._tmp.name)

        self.fids = []
        self.paths = {}
        for i in range(4):
            fid = f"{i:064d}"
            p = pathlib.Path(self._uploads.name) / f"{fid}_file{i}.step"
            p.write_bytes(b"x")
            self.fids.append(fid)
            self.paths[fid] = p

        self._orig_get_embedder = embeddings.get_embedder
        self._orig_find = storage.find_persistent_CAD_file
        storage.find_persistent_CAD_file = lambda fid: self.paths[fid]

    def tearDown(self):
        embeddings.get_embedder = self._orig_get_embedder
        storage.find_persistent_CAD_file = self._orig_find
        config.INDEXES_DIR = self._orig_idx
        self._tmp.cleanup()
        self._uploads.cleanup()
        for name, mod in self._saved_mods.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod

    def _install_embedder(self, completion_order_bodies):
        """completion_order_bodies: list of (fid, n_bodies) in the (scrambled)
        order the batch reports them, i.e. worker completion order."""
        import numpy as np

        by_path = {str(p): fid for fid, p in self.paths.items()}

        def _embed_shape_batch(paths, show_progress=False, specifications=None, **kwargs):
            path_by_fid = {by_path[p]: p for p in paths}
            ids = []
            for fid, n in completion_order_bodies:
                ids.extend([path_by_fid[fid]] * n)
            values = np.arange(len(ids) * 4, dtype=np.float32).reshape(len(ids), 4) + 1.0
            meta = {"kind": ["part"] * len(ids)}
            return SimpleNamespace(ids=ids, values=values, metadata=meta)

        embedder = SimpleNamespace(
            model_name="fake-model", embed_shape_batch=_embed_shape_batch
        )
        embeddings.get_embedder = lambda: embedder

    def _record_file_order(self, records):
        order = []
        for r in records:
            if not order or order[-1] != r.id:
                order.append(r.id)
        return order

    def test_records_follow_file_ids_not_completion_order(self):
        # Workers finish in a scrambled order (2, 0, 3, 1) with varying body counts.
        self._install_embedder(
            [(self.fids[2], 1), (self.fids[0], 2), (self.fids[3], 1), (self.fids[1], 3)]
        )
        records, errors = index_registry._embed_bodies_for_index(self.fids, "idx")
        self.assertEqual(errors, [])
        # File order in the records is the input order, regardless of completion.
        self.assertEqual(self._record_file_order(records), self.fids)
        # Nothing dropped: 2 + 3 + 1 + 1 = 7 body rows total.
        self.assertEqual(len(records), 7)

    def test_a_different_completion_order_yields_the_same_record_order(self):
        self._install_embedder(
            [(self.fids[1], 3), (self.fids[3], 1), (self.fids[0], 2), (self.fids[2], 1)]
        )
        records, _ = index_registry._embed_bodies_for_index(self.fids, "idx")
        self.assertEqual(self._record_file_order(records), self.fids)

    def test_per_file_body_rows_keep_ascending_source_order(self):
        # File 0 has 3 bodies whose source rows must stay in ascending order so
        # the vectors are not permuted within a file.
        import numpy as np

        self._install_embedder([(self.fids[0], 3), (self.fids[1], 1)])
        records, _ = index_registry._embed_bodies_for_index(
            [self.fids[0], self.fids[1]], "idx"
        )
        file0 = [r for r in records if r.id == self.fids[0]]
        firsts = [float(np.asarray(r.embedding.values)[0]) for r in file0]
        self.assertEqual(firsts, sorted(firsts))

    def test_records_carry_the_hoops_ai_version(self):
        self._install_embedder([(self.fids[0], 2), (self.fids[1], 1)])
        with patch.object(index_registry, "hoops_ai_sdk_version", return_value="9.9.9"):
            records, _ = index_registry._embed_bodies_for_index(
                [self.fids[0], self.fids[1]], "idx"
            )
        self.assertTrue(records)
        for r in records:
            self.assertEqual(r.metadata["_hoops_ai_version"], "9.9.9")


class _PublicStore:
    """FaissVectorStore stand-in exposing the hoops_ai 1.2 public API only."""

    def __init__(self, rows):
        self._rows = [rid for rid, _ in rows]
        self._meta = [md for _, md in rows]

    def count(self):
        return len(self._rows)

    def get_ids(self):
        return list(dict.fromkeys(self._rows))

    def get_all_metadata(self):
        return list(self._meta)


class TestComputeFaissStats(unittest.TestCase):
    def _rows(self, bodies_by_id, with_file_id=True):
        return [
            (fid, {"file_id": fid} if with_file_id else {})
            for fid, n in bodies_by_id.items()
            for _ in range(n)
        ]

    def test_public_api_counts_files_bodies_assemblies_and_singles(self):
        vs = _PublicStore(self._rows({"a": 3, "b": 1, "c": 2, "d": 1}))
        self.assertEqual(
            index_registry._compute_faiss_stats(vs),
            {"files": 4, "bodies": 7, "assemblies": 2, "single_part": 2},
        )

    def test_public_api_empty_store(self):
        self.assertEqual(
            index_registry._compute_faiss_stats(_PublicStore([])),
            {"files": 0, "bodies": 0, "assemblies": 0, "single_part": 0},
        )

    def test_rows_without_file_id_go_to_the_only_unclaimed_id(self):
        rows = self._rows({"a": 2}) + self._rows({"b": 3}, with_file_id=False)
        stats = index_registry._compute_faiss_stats(_PublicStore(rows))
        self.assertEqual(stats, {"files": 2, "bodies": 5, "assemblies": 2, "single_part": 0})

    def test_rows_without_file_id_are_singles_when_one_per_unclaimed_id(self):
        rows = self._rows({"a": 2}) + self._rows({"b": 1, "c": 1}, with_file_id=False)
        stats = index_registry._compute_faiss_stats(_PublicStore(rows))
        self.assertEqual(stats, {"files": 3, "bodies": 4, "assemblies": 1, "single_part": 2})

    def test_ambiguous_rows_without_file_id_are_left_out(self):
        rows = self._rows({"a": 1}) + self._rows({"b": 2, "c": 1}, with_file_id=False)
        stats = index_registry._compute_faiss_stats(_PublicStore(rows))
        self.assertEqual(stats, {"files": 3, "bodies": 4, "assemblies": 0, "single_part": 1})

    def test_store_without_public_api_uses_the_legacy_id_map(self):
        # hoops_ai 1.1: one shared integer per file in _index.id_map.
        idm = [7, 7, 7, 8, 9, 9]
        legacy = SimpleNamespace(
            _index=SimpleNamespace(id_map=object(), ntotal=len(idm)),
            _id_to_int={"a": 7, "b": 8, "c": 9},
        )
        fake_faiss = SimpleNamespace(
            vector_to_array=lambda _v: SimpleNamespace(tolist=lambda: list(idm))
        )
        with patch.dict(sys.modules, {"faiss": fake_faiss}):
            stats = index_registry._compute_faiss_stats(legacy)
        self.assertEqual(stats, {"files": 3, "bodies": 6, "assemblies": 2, "single_part": 1})

    def test_public_api_never_touches_private_attributes(self):
        vs = _PublicStore(self._rows({"a": 2}))
        with patch.dict(sys.modules, {"faiss": None}):
            stats = index_registry._compute_faiss_stats(vs)
        self.assertEqual(stats["assemblies"], 1)


if __name__ == "__main__":
    unittest.main()

