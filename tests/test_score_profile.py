"""Tests for score_profile: which defaults follow which checkpoint.

No SDK is touched: the checkpoint lookup in embeddings is patched in every case
(conftest leaves this module's lookup un-stubbed so it can be tested here).
"""

import os
import pathlib
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import embeddings
import score_profile


class ProfileNameTests(unittest.TestCase):
    def test_signal_v3_in_the_name_selects_v3_in_any_case(self):
        for name in (
            "HOOPS_Embeddings_SIGNAL_v3.ckpt",
            "hoops_embeddings_signal_v3.ckpt",
            "my_SIGNAL_V3_finetuned.ckpt",
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    score_profile.profile_name_for_checkpoint(name), "v3"
                )

    def test_anything_else_is_legacy(self):
        for name in (
            None,
            "",
            "HOOPS_Embeddings_SIGNAL-preview.ckpt",
            "SIGNAL-v3.ckpt",  # the marker is SIGNAL_v3 with an underscore
            "custom.ckpt",
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    score_profile.profile_name_for_checkpoint(name), "legacy"
                )


class ConversionTests(unittest.TestCase):
    def test_table_rows_map_exactly(self):
        for v2, v3 in score_profile.V2_TO_V3_PAIR_COSINE:
            self.assertAlmostEqual(score_profile.v2_to_v3_pair_cosine(v2), v3)

    def test_values_between_rows_interpolate_linearly(self):
        # Halfway between 0.80 -> 0.42 and 0.85 -> 0.59.
        self.assertAlmostEqual(score_profile.v2_to_v3_pair_cosine(0.825), 0.505)

    def test_unmeasured_values_are_refused(self):
        for value in (0.59, 1.01):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    score_profile.v2_to_v3_pair_cosine(value)

    def test_v3_defaults_are_the_conversions_of_the_legacy_ones(self):
        legacy = score_profile.profile("legacy")["defaults"]
        v3 = score_profile.profile("v3")["defaults"]
        for key in ("part_search_min", "part_search_default", "assembly_sim_thresh"):
            with self.subTest(key=key):
                self.assertAlmostEqual(
                    v3[key], score_profile.v2_to_v3_pair_cosine(legacy[key])
                )
        self.assertAlmostEqual(
            v3["catalogue_threshold"],
            round(score_profile.v2_to_v3_cohesion(legacy["catalogue_threshold"]), 2),
        )

    def test_unmeasured_v3_values_are_marked_provisional(self):
        self.assertEqual(score_profile.profile("legacy")["provisional"], [])
        self.assertEqual(
            set(score_profile.profile("v3")["provisional"]),
            {"assembly_search_min", "assembly_search_default", "catalogue_threshold"},
        )

    def test_profiles_share_one_key_set(self):
        self.assertEqual(
            set(score_profile.profile("legacy")["defaults"]),
            set(score_profile.profile("v3")["defaults"]),
        )


class CurrentProfileTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(score_profile, "_resolved", None)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(embeddings, "_embedder_ckpt_path", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_resolved_checkpoint_selects_the_profile(self):
        with patch.object(
            embeddings, "resolve_checkpoint_path",
            return_value=pathlib.Path("x") / "HOOPS_Embeddings_SIGNAL_v3.ckpt",
        ):
            self.assertEqual(score_profile.current_profile()["name"], "v3")
            self.assertAlmostEqual(score_profile.default("catalogue_threshold"), 0.90)

    def test_loaded_encoder_checkpoint_wins_over_resolution(self):
        with patch.object(
            embeddings, "_embedder_ckpt_path",
            pathlib.Path("x") / "HOOPS_Embeddings_SIGNAL-preview.ckpt",
        ), patch.object(
            embeddings, "resolve_checkpoint_path",
            side_effect=AssertionError("resolution not needed"),
        ):
            self.assertEqual(score_profile.current_profile()["name"], "legacy")

    def test_unresolvable_checkpoint_falls_back_to_legacy_once(self):
        with patch.object(
            embeddings, "resolve_checkpoint_path",
            side_effect=RuntimeError("no checkpoint"),
        ) as resolve, self.assertLogs(score_profile.logger, "WARNING"):
            self.assertEqual(score_profile.current_profile()["name"], "legacy")
            self.assertEqual(score_profile.default("assembly_sim_thresh"), 0.80)
        self.assertEqual(resolve.call_count, 1)

    def test_profile_returns_a_copy(self):
        prof = score_profile.profile("v3")
        prof["defaults"]["part_search_default"] = 0.99
        self.assertEqual(
            score_profile.profile("v3")["defaults"]["part_search_default"], 0.31
        )


if __name__ == "__main__":
    unittest.main()
