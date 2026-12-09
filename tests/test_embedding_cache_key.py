"""SDK-free tests for the embedding cache key.

The key must change with the checkpoint digest or the HOOPS AI version, so a
vector computed by one model is never served for another.
"""

import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import embeddings

FID = "f" * 64
SHA_A = "a" * 64
SHA_B = "a" * 16 + "b" * 48  # same first 16 digits as SHA_A
SHA_C = "c" * 64


class EmbeddingCacheKeyTests(unittest.TestCase):
    def test_same_checkpoint_and_version_give_the_same_key(self):
        self.assertEqual(
            embeddings.embedding_cache_key(FID, SHA_A, "1.2.0"),
            embeddings.embedding_cache_key(FID, SHA_A, "1.2.0"),
        )
        # Only the first 16 hex digits of the digest are used.
        self.assertEqual(
            embeddings.embedding_cache_key(FID, SHA_A, "1.2.0"),
            embeddings.embedding_cache_key(FID, SHA_B, "1.2.0"),
        )

    def test_different_checkpoint_or_version_changes_the_key(self):
        base = embeddings.embedding_cache_key(FID, SHA_A, "1.2.0")
        self.assertNotEqual(base, embeddings.embedding_cache_key(FID, SHA_C, "1.2.0"))
        self.assertNotEqual(base, embeddings.embedding_cache_key(FID, SHA_A, "1.1.1"))

    def test_checkpoint_is_hashed_once_per_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "m.ckpt"
            ckpt.write_bytes(b"weights")
            calls = []
            real = embeddings._hash_file_sha256

            def _counting(path):
                calls.append(path)
                return real(path)

            with patch.object(embeddings, "_embedder_ckpt_path", ckpt), \
                    patch.object(embeddings, "_hash_file_sha256", _counting), \
                    patch.object(embeddings, "hoops_ai_sdk_version", return_value="1.2.0"), \
                    patch.dict(embeddings._ckpt_sha256_cache, clear=True):
                k1 = embeddings._current_embedding_cache_key(FID)
                k2 = embeddings._current_embedding_cache_key(FID)
            self.assertEqual(k1, k2)
            self.assertEqual(len(calls), 1)
            self.assertTrue(k1.endswith(f"__hoopsai1.2.0__{FID}"))


if __name__ == "__main__":
    unittest.main()
