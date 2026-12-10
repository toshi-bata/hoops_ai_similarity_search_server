"""Tests for configuration resolution in a redistributed (no-SDK) deployment.

All tests run without a HOOPS AI license or SDK install: they exercise the pure
resolution logic that decides where settings, the data root and model
checkpoints come from.
"""

import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import core
import embeddings
import index_registry
import config


class ListIndexesWithoutSdk(unittest.TestCase):
    """list_indexes() must not raise when HOOPS_AI_TUTORIALS_DIR / FAISS vars are unset."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_idx = config.INDEXES_DIR
        config.INDEXES_DIR = pathlib.Path(self._tmp.name)

    def tearDown(self):
        config.INDEXES_DIR = self._orig_idx
        self._tmp.cleanup()

    def test_no_default_entry_and_no_error(self):
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("HOOPS_AI_TUTORIALS_DIR", "HOOPS_AI_SDK_DIR")
        }
        with patch.dict(os.environ, env, clear=True), \
                patch.object(config, "read_env_file", return_value={}):
            result = index_registry.list_indexes()
        names = [entry["name"] for entry in result]
        self.assertNotIn("default", names)

    def test_sdk_dir_configured_false_when_unset(self):
        env = {k: v for k, v in os.environ.items() if k not in ("HOOPS_AI_TUTORIALS_DIR", "HOOPS_AI_SDK_DIR")}
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(core.sdk_dir_configured())


class DataRootResolution(unittest.TestCase):
    """_resolve_data_root() must honour the documented precedence order."""

    def _env_without_data_dir(self):
        return {k: v for k, v in os.environ.items() if k != "HOOPS_AI_DATA_DIR"}

    def test_os_environ_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"HOOPS_AI_DATA_DIR": tmp}, clear=False):
                root, source = config._resolve_data_root()
            self.assertEqual(root, pathlib.Path(tmp))
            self.assertIn("os.environ", source)

    def test_dotenv_used_when_env_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp) / "chosen"
            env_file = pathlib.Path(tmp) / ".env"
            env_file.write_text(f"HOOPS_AI_DATA_DIR={data_dir}\n", encoding="utf-8")
            with patch.dict(os.environ, self._env_without_data_dir(), clear=True), \
                    patch.object(config, "ENV_FILE_PATH", env_file):
                root, source = config._resolve_data_root()
            self.assertEqual(root, data_dir)
            self.assertIn(".env", source)

    def test_default_is_app_root_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = pathlib.Path(tmp)
            # Even when APP_ROOT already holds an indexes/ directory, the default
            # is APP_ROOT/data -- there is no auto-detection that reuses it.
            (app / "indexes").mkdir()
            missing_env = app / ".env"
            with patch.dict(os.environ, self._env_without_data_dir(), clear=True), \
                    patch.object(config, "APP_ROOT", app), \
                    patch.object(config, "ENV_FILE_PATH", missing_env):
                root, source = config._resolve_data_root()
            self.assertEqual(root, app / "data")
            self.assertEqual(source, "APP_ROOT/data (default)")

    def test_default_is_app_root_data_without_existing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = pathlib.Path(tmp)
            missing_env = app / ".env"
            with patch.dict(os.environ, self._env_without_data_dir(), clear=True), \
                    patch.object(config, "APP_ROOT", app), \
                    patch.object(config, "ENV_FILE_PATH", missing_env):
                root, source = config._resolve_data_root()
            self.assertEqual(root, app / "data")
            self.assertEqual(source, "APP_ROOT/data (default)")

    def test_ensure_writable_passes_for_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "DATA_ROOT", pathlib.Path(tmp)):
                config.ensure_data_root_writable()  # must not raise

    def test_ensure_writable_raises_when_not_writable(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = pathlib.Path(tmp) / "afile"
            blocker.write_bytes(b"")
            # A path whose parent is a regular file can never be created.
            bad = blocker / "sub"
            with patch.object(config, "DATA_ROOT", bad):
                with self.assertRaises(core.EnvConfigError):
                    config.ensure_data_root_writable()


class BundledCheckpointResolution(unittest.TestCase):
    """resolve_bundled_checkpoint() counts *.ckpt per directory, data root first."""

    def _dirs(self, tmp):
        data_models = pathlib.Path(tmp) / "data" / "models"
        app_root = pathlib.Path(tmp) / "app"
        app_models = app_root / "models"
        data_models.mkdir(parents=True)
        app_models.mkdir(parents=True)
        return data_models, app_root, app_models

    def _patch(self, data_models, app_root):
        return patch.multiple(config, MODELS_DIR=data_models, APP_ROOT=app_root)

    def test_app_default_used_when_data_root_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, app_models = self._dirs(tmp)
            (app_models / "best.ckpt").write_bytes(b"x")
            with self._patch(data_models, app_root):
                resolved = core.resolve_bundled_checkpoint()
            self.assertEqual(resolved, app_models / "best.ckpt")

    def test_data_root_shadows_app_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, app_models = self._dirs(tmp)
            (data_models / "best.ckpt").write_bytes(b"x")
            (app_models / "best.ckpt").write_bytes(b"y")
            with self._patch(data_models, app_root):
                resolved = core.resolve_bundled_checkpoint()
            self.assertEqual(resolved, data_models / "best.ckpt")

    def test_two_ckpts_in_one_dir_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, _ = self._dirs(tmp)
            (data_models / "a.ckpt").write_bytes(b"x")
            (data_models / "b.ckpt").write_bytes(b"y")
            with self._patch(data_models, app_root):
                with self.assertRaises(core.ModelResolutionError):
                    core.resolve_bundled_checkpoint()

    def test_one_in_each_dir_is_not_an_error(self):
        # A fine-tuned model in the data root plus the bundled default in the app
        # is the normal state, not an ambiguity: per-directory counting picks the
        # data-root model.
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, app_models = self._dirs(tmp)
            (data_models / "mine.ckpt").write_bytes(b"x")
            (app_models / "best.ckpt").write_bytes(b"y")
            with self._patch(data_models, app_root):
                resolved = core.resolve_bundled_checkpoint()
            self.assertEqual(resolved, data_models / "mine.ckpt")

    def test_no_ckpt_anywhere_is_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, _ = self._dirs(tmp)
            with self._patch(data_models, app_root):
                with self.assertRaises(core.ModelResolutionError):
                    core.resolve_bundled_checkpoint()


class NamedCheckpointResolution(unittest.TestCase):
    """resolve_checkpoint_path() honours HOOPS_AI_EMBEDDINGS_MODEL_NAME."""

    def setUp(self):
        # Never read the on-disk .env: the checkpoint name is set per test.
        self._patch_env = patch.object(config, "load_env_file", lambda *a, **k: None)
        self._patch_env.start()

    def tearDown(self):
        self._patch_env.stop()

    def _dirs(self, tmp):
        data_models = pathlib.Path(tmp) / "data" / "models"
        app_root = pathlib.Path(tmp) / "app"
        app_models = app_root / "models"
        sdk = pathlib.Path(tmp) / "sdk"
        sdk_models = sdk / "packages" / "trained_ml_models"
        for d in (data_models, app_models, sdk_models):
            d.mkdir(parents=True)
        return data_models, app_root, app_models, sdk, sdk_models

    def test_named_file_resolves_from_data_root_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, app_models, _sdk, _ = self._dirs(tmp)
            (data_models / "m.ckpt").write_bytes(b"x")
            (app_models / "m.ckpt").write_bytes(b"y")
            with patch.multiple(config, MODELS_DIR=data_models, APP_ROOT=app_root), \
                 patch.dict(os.environ, {"HOOPS_AI_EMBEDDINGS_MODEL_NAME": "m.ckpt"}, clear=False):
                os.environ.pop("HOOPS_AI_TUTORIALS_DIR", None)
                os.environ.pop("HOOPS_AI_SDK_DIR", None)
                resolved = core.resolve_checkpoint_path()
            self.assertEqual(resolved, data_models / "m.ckpt")

    def test_named_file_falls_through_to_app_then_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            _data, app_root, _app_models, sdk, sdk_models = self._dirs(tmp)
            (sdk_models / "m.ckpt").write_bytes(b"z")
            with patch.multiple(config, MODELS_DIR=pathlib.Path(tmp) / "data" / "models",
                                APP_ROOT=app_root), \
                 patch.dict(os.environ, {
                     "HOOPS_AI_EMBEDDINGS_MODEL_NAME": "m.ckpt",
                     "HOOPS_AI_TUTORIALS_DIR": str(sdk),
                 }, clear=False):
                resolved = core.resolve_checkpoint_path()
            self.assertEqual(resolved, sdk_models / "m.ckpt")

    def test_named_file_ignores_other_ckpts_in_the_same_dir(self):
        # A tutorial folder holding several checkpoints must not be an error when
        # the file is named explicitly.
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, _app_models, _sdk, _ = self._dirs(tmp)
            (data_models / "wanted.ckpt").write_bytes(b"x")
            (data_models / "other1.ckpt").write_bytes(b"y")
            (data_models / "other2.ckpt").write_bytes(b"z")
            with patch.multiple(config, MODELS_DIR=data_models, APP_ROOT=app_root), \
                 patch.dict(os.environ, {"HOOPS_AI_EMBEDDINGS_MODEL_NAME": "wanted.ckpt"}, clear=False):
                os.environ.pop("HOOPS_AI_TUTORIALS_DIR", None)
                os.environ.pop("HOOPS_AI_SDK_DIR", None)
                resolved = core.resolve_checkpoint_path()
            self.assertEqual(resolved, data_models / "wanted.ckpt")

    def test_named_file_missing_lists_all_locations(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, _app_models, sdk, _ = self._dirs(tmp)
            with patch.multiple(config, MODELS_DIR=data_models, APP_ROOT=app_root), \
                 patch.dict(os.environ, {
                     "HOOPS_AI_EMBEDDINGS_MODEL_NAME": "nope.ckpt",
                     "HOOPS_AI_TUTORIALS_DIR": str(sdk),
                 }, clear=False):
                with self.assertRaises(core.ModelResolutionError) as ctx:
                    core.resolve_checkpoint_path()
            msg = str(ctx.exception)
            self.assertIn(str(data_models / "nope.ckpt"), msg)
            self.assertIn("trained_ml_models", msg)

    def test_unset_name_delegates_to_bundled_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_models, app_root, app_models, _sdk, _ = self._dirs(tmp)
            (app_models / "best.ckpt").write_bytes(b"x")
            with patch.multiple(config, MODELS_DIR=data_models, APP_ROOT=app_root), \
                 patch.dict(os.environ, {}, clear=False):
                os.environ.pop("HOOPS_AI_EMBEDDINGS_MODEL_NAME", None)
                resolved = core.resolve_checkpoint_path()
            self.assertEqual(resolved, app_models / "best.ckpt")


class HalfConfiguredSdkDirectory(unittest.TestCase):
    """HOOPS_AI_TUTORIALS_DIR set, but no packages/ underneath.

    The third checkpoint location used to be appended by calling
    get_packages_dir(), which raises when packages/ is absent. Because that
    happened while the candidate list was being built, the lookup died before
    trying either of the first two locations, and a checkpoint sitting in
    <APP_ROOT>/models was never found -- index creation answered 503.
    """

    def setUp(self):
        self._patch_env = patch.object(config, "load_env_file", lambda *a, **k: None)
        self._patch_env.start()
        self.addCleanup(self._patch_env.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = pathlib.Path(self._tmp.name)
        self.data_models = self.tmp / "data" / "models"
        self.app_root = self.tmp / "app"
        self.app_models = self.app_root / "models"
        # An SDK root that exists but holds nothing: exactly the deployment
        # that failed.
        self.sdk = self.tmp / "sdk"
        for d in (self.data_models, self.app_models, self.sdk):
            d.mkdir(parents=True)

    def _env(self, **extra):
        env = {"HOOPS_AI_TUTORIALS_DIR": str(self.sdk)}
        env.update(extra)
        return env

    def test_checkpoint_in_app_models_is_still_found(self):
        (self.app_models / "m.ckpt").write_bytes(b"x")
        with patch.multiple(config, MODELS_DIR=self.data_models, APP_ROOT=self.app_root), \
             patch.dict(os.environ, self._env(HOOPS_AI_EMBEDDINGS_MODEL_NAME="m.ckpt"),
                        clear=False):
            resolved = core.resolve_checkpoint_path()
        self.assertEqual(resolved, self.app_models / "m.ckpt")

    def test_checkpoint_in_the_data_root_is_still_found(self):
        (self.data_models / "m.ckpt").write_bytes(b"x")
        with patch.multiple(config, MODELS_DIR=self.data_models, APP_ROOT=self.app_root), \
             patch.dict(os.environ, self._env(HOOPS_AI_EMBEDDINGS_MODEL_NAME="m.ckpt"),
                        clear=False):
            resolved = core.resolve_checkpoint_path()
        self.assertEqual(resolved, self.data_models / "m.ckpt")

    def test_building_the_candidate_list_never_raises(self):
        # A PathConfigError here is the bug: a missing optional location is not
        # a configuration error.
        with patch.multiple(config, MODELS_DIR=self.data_models, APP_ROOT=self.app_root), \
             patch.dict(os.environ, self._env(HOOPS_AI_EMBEDDINGS_MODEL_NAME="nope.ckpt"),
                        clear=False):
            with self.assertRaises(core.ModelResolutionError):
                core.resolve_checkpoint_path()

    def test_the_error_lists_the_places_that_were_searched(self):
        with patch.multiple(config, MODELS_DIR=self.data_models, APP_ROOT=self.app_root), \
             patch.dict(os.environ, self._env(HOOPS_AI_EMBEDDINGS_MODEL_NAME="nope.ckpt"),
                        clear=False):
            with self.assertRaises(core.ModelResolutionError) as ctx:
                core.resolve_checkpoint_path()
        msg = str(ctx.exception)
        self.assertIn(str(self.data_models / "nope.ckpt"), msg)
        self.assertIn(str(self.app_models / "nope.ckpt"), msg)
        # And it says why the third one is absent from that list.
        self.assertIn("HOOPS_AI_TUTORIALS_DIR", msg)
        self.assertIn("not searched", msg)

    def test_a_root_without_packages_is_not_configured(self):
        with patch.dict(os.environ, self._env(), clear=False):
            self.assertFalse(core.sdk_dir_configured())
            self.assertIsNone(embeddings.sdk_trained_models_dir())

    def test_a_root_with_packages_is_configured(self):
        (self.sdk / "packages" / "trained_ml_models").mkdir(parents=True)
        with patch.dict(os.environ, self._env(), clear=False):
            self.assertTrue(core.sdk_dir_configured())
            self.assertEqual(
                embeddings.sdk_trained_models_dir(),
                self.sdk / "packages" / "trained_ml_models",
            )

    def test_an_unset_variable_behaves_as_before(self):
        (self.app_models / "m.ckpt").write_bytes(b"x")
        env = {k: v for k, v in os.environ.items() if k not in ("HOOPS_AI_TUTORIALS_DIR", "HOOPS_AI_SDK_DIR")}
        env["HOOPS_AI_EMBEDDINGS_MODEL_NAME"] = "m.ckpt"
        with patch.multiple(config, MODELS_DIR=self.data_models, APP_ROOT=self.app_root), \
             patch.dict(os.environ, env, clear=True):
            self.assertFalse(core.sdk_dir_configured())
            self.assertIsNone(embeddings.sdk_trained_models_dir())
            self.assertEqual(core.resolve_checkpoint_path(), self.app_models / "m.ckpt")


class TutorialsDirRename(unittest.TestCase):
    """HOOPS_AI_TUTORIALS_DIR replaces HOOPS_AI_SDK_DIR; the old name still works."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.new = pathlib.Path(self._tmp.name) / "new"
        self.old = pathlib.Path(self._tmp.name) / "old"
        for d in (self.new, self.old):
            (d / "packages" / "trained_ml_models").mkdir(parents=True)
        self.env = {
            k: v for k, v in os.environ.items()
            if k not in ("HOOPS_AI_TUTORIALS_DIR", "HOOPS_AI_SDK_DIR")
        }
        flag = patch.object(embeddings, "_legacy_tutorials_dir_warned", False)
        flag.start()
        self.addCleanup(flag.stop)

    def _models(self, **env):
        with patch.dict(os.environ, {**self.env, **env}, clear=True):
            return embeddings.sdk_trained_models_dir()

    def test_new_name_is_used(self):
        self.assertEqual(
            self._models(HOOPS_AI_TUTORIALS_DIR=str(self.new)),
            self.new / "packages" / "trained_ml_models",
        )

    def test_old_name_is_used_when_new_is_unset_and_warns_once(self):
        with self.assertLogs(embeddings.logger, level="WARNING") as logs:
            first = self._models(HOOPS_AI_SDK_DIR=str(self.old))
            second = self._models(HOOPS_AI_SDK_DIR=str(self.old))
        self.assertEqual(first, self.old / "packages" / "trained_ml_models")
        self.assertEqual(second, first)
        deprecations = [
            r for r in logs.output
            if "HOOPS_AI_SDK_DIR is deprecated; use HOOPS_AI_TUTORIALS_DIR" in r
        ]
        self.assertEqual(len(deprecations), 1)

    def test_new_name_wins_over_old_without_warning(self):
        with patch.object(embeddings.logger, "warning") as warn:
            models = self._models(
                HOOPS_AI_TUTORIALS_DIR=str(self.new), HOOPS_AI_SDK_DIR=str(self.old),
            )
        self.assertEqual(models, self.new / "packages" / "trained_ml_models")
        warn.assert_not_called()

    def test_neither_set_is_not_configured(self):
        self.assertIsNone(self._models())

    def test_get_sdk_dir_reports_the_new_name_when_unset(self):
        with patch.dict(os.environ, self.env, clear=True):
            with self.assertRaises(embeddings.EnvConfigError) as ctx:
                embeddings.get_sdk_dir()
        self.assertIn("HOOPS_AI_TUTORIALS_DIR", str(ctx.exception))


class IndexModelConsistency(unittest.TestCase):
    """check_index_model_consistency() classifies match / partial / mismatch."""

    def _run(self, stamped_digests, current="CURRENT"):
        from types import SimpleNamespace

        metas = []
        for i, dg in enumerate(stamped_digests):
            m = {"file_id": f"{i:064d}", "kind": "part"}
            if dg is not None:
                m["_ckpt_sha256"] = dg
            metas.append(m)
        vs = SimpleNamespace(iter_metadata=lambda: iter(metas))
        with patch.object(index_registry, "resolve_checkpoint_path",
                          return_value=pathlib.Path("x.ckpt")), \
             patch.object(index_registry, "ckpt_sha256", return_value=current), \
             patch.object(index_registry, "_load_named_index", return_value=vs):
            return core.check_index_model_consistency("demo")

    def test_all_match(self):
        out = self._run(["CURRENT", "CURRENT"])
        self.assertEqual(out["status"], "match")
        self.assertEqual(out["matching_files"], 2)
        self.assertEqual(out["mismatching_files"], 0)
        self.assertEqual(out["current_ckpt_sha256"], "CURRENT")

    def test_partial_mismatch(self):
        out = self._run(["CURRENT", "OLD"])
        self.assertEqual(out["status"], "partial_mismatch")
        self.assertEqual(out["matching_files"], 1)
        self.assertEqual(out["mismatching_files"], 1)

    def test_full_mismatch(self):
        out = self._run(["OLD", "OLD"])
        self.assertEqual(out["status"], "mismatch")
        self.assertEqual(out["matching_files"], 0)
        self.assertEqual(out["mismatching_files"], 2)

    def test_unknown_digests_are_a_mismatch(self):
        out = self._run([None, None])
        self.assertEqual(out["status"], "mismatch")
        self.assertEqual(out["unknown_files"], 2)
        self.assertEqual(out["matching_files"], 0)


class IndexSdkVersionConsistency(unittest.TestCase):
    """HOOPS AI version stamping, the sdk_* keys and the add-time warning."""

    def _vs(self, versions, ckpt="CURRENT"):
        from types import SimpleNamespace

        metas = []
        for i, v in enumerate(versions):
            m = {"file_id": f"{i:064d}", "kind": "part", "_ckpt_sha256": ckpt}
            if v is not None:
                m["_hoops_ai_version"] = v
            metas.append(m)
        return SimpleNamespace(iter_metadata=lambda: iter(metas))

    def _consistency(self, versions, current="1.2.0"):
        with patch.object(index_registry, "resolve_checkpoint_path",
                          return_value=pathlib.Path("x.ckpt")), \
             patch.object(index_registry, "ckpt_sha256", return_value="CURRENT"), \
             patch.object(index_registry, "hoops_ai_sdk_version", return_value=current), \
             patch.object(index_registry, "_load_named_index",
                          return_value=self._vs(versions)):
            return core.check_index_model_consistency("demo")

    def test_sdk_status_four_ways(self):
        out = self._consistency(["1.2.0", "1.2.0"])
        self.assertEqual(out["sdk_status"], "match")
        self.assertEqual(out["current_hoops_ai_version"], "1.2.0")
        self.assertEqual(out["sdk_matching_files"], 2)
        out = self._consistency(["1.2.0", "1.1.1", None])
        self.assertEqual(out["sdk_status"], "partial_mismatch")
        self.assertEqual(
            (out["sdk_matching_files"], out["sdk_mismatching_files"],
             out["sdk_unknown_files"]), (1, 1, 1))
        out = self._consistency(["1.1.1", None])
        self.assertEqual(out["sdk_status"], "mismatch")
        out = self._consistency([None, None])
        self.assertEqual(out["sdk_status"], "unknown")
        self.assertEqual(out["sdk_unknown_files"], 2)
        # status stays a checkpoint-only verdict
        self.assertEqual(out["status"], "match")

    def _warnings(self, versions, current="1.2.0"):
        with patch.object(index_registry, "resolve_checkpoint_path",
                          return_value=pathlib.Path("x.ckpt")), \
             patch.object(index_registry, "ckpt_sha256", return_value="CURRENT"), \
             patch.object(index_registry, "hoops_ai_sdk_version", return_value=current), \
             self.assertLogs(index_registry.logger, level="WARNING") as cm:
            index_registry.logger.warning("sentinel")
            index_registry._warn_on_model_mix("demo", self._vs(versions))
        return [r for r in cm.output if "sentinel" not in r]

    def test_version_only_difference_warns(self):
        out = self._warnings(["1.1.1"])
        self.assertEqual(len(out), 1)
        self.assertIn("1.1.1", out[0])
        self.assertIn("1.2.0", out[0])

    def test_unknown_version_records_alone_do_not_warn(self):
        self.assertEqual(self._warnings([None, None]), [])
        self.assertEqual(self._warnings(["1.2.0", None]), [])

    def test_version_helper_caches_and_never_raises(self):
        import sys
        from types import SimpleNamespace

        with patch.object(embeddings, "_hoops_ai_version_cache", None), \
             patch.dict(sys.modules, {"hoops_ai": SimpleNamespace(__version__="9.9")}):
            self.assertEqual(core.hoops_ai_sdk_version(), "9.9")
        with patch.object(embeddings, "_hoops_ai_version_cache", None), \
             patch.dict(sys.modules, {"hoops_ai": None}):
            self.assertEqual(core.hoops_ai_sdk_version(), "unknown")


class CheckpointIdentityRecording(unittest.TestCase):
    """Model identity is recorded (record-only) without changing responses."""

    def test_ckpt_sha256_is_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "best.ckpt"
            ckpt.write_bytes(b"hello world")
            core._ckpt_sha256_cache.pop(str(ckpt), None)
            first = core.ckpt_sha256(ckpt)
            self.assertIn(str(ckpt), core._ckpt_sha256_cache)
            # Mutate the file: the cached digest must be returned unchanged.
            ckpt.write_bytes(b"different bytes")
            self.assertEqual(core.ckpt_sha256(ckpt), first)
            core._ckpt_sha256_cache.pop(str(ckpt), None)

    def test_save_index_schema_records_only_version(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "INDEXES_DIR", pathlib.Path(tmp)):
                core._save_index_schema("idx", 2)
                data = json.loads(
                    (pathlib.Path(tmp) / "idx" / "index.json").read_text(encoding="utf-8")
                )
        self.assertEqual(data["schema_version"], 2)
        self.assertEqual(set(data.keys()), {"schema_version"})

    def test_ckpt_sha_key_is_excluded_from_public_metadata(self):
        public = core._public_metadata(
            {"file_id": "x", "kind": "part", "_ckpt_sha256": "deadbeef"}
        )
        self.assertNotIn("_ckpt_sha256", public)
        self.assertIn("file_id", public)


class RedistEnvTemplate(unittest.TestCase):
    """The redistributable .env template must never carry a license key."""

    def test_no_license_line(self):
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        template = repo_root / "tools" / "redist.env.example"
        self.assertTrue(template.exists())
        import re

        for line in template.read_text(encoding="utf-8").splitlines():
            self.assertIsNone(
                re.match(r"\s*HOOPS_AI_LICENSE\s*=", line),
                f"license key must not appear in {template.name}: {line!r}",
            )


class LicenseShimVersionParsing(unittest.TestCase):
    """Parsing helpers used to tell a version mismatch from a dev checkout."""

    def test_expected_python_parsed_from_abi_tag(self):
        p = pathlib.Path("hoops_license_shim.cp312-win_amd64.pyd")
        self.assertEqual(core._shim_expected_python(p), "3.12")

    def test_expected_python_none_for_pure_python(self):
        p = pathlib.Path("hoops_license_shim.py")
        self.assertIsNone(core._shim_expected_python(p))


if __name__ == "__main__":
    unittest.main()