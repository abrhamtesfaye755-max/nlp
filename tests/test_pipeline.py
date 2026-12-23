"""Sample test harness; run with: python -m unittest discover -s tests"""

import unittest

from amharic_wordgen.linguistics import CharNgramModel, Verifier
from amharic_wordgen.normalization import Normalizer
from amharic_wordgen.pipeline import VerificationPipeline
from amharic_wordgen.storage import CandidateStore


class NormalizationTests(unittest.TestCase):
    def test_punctuation_and_wordspace_are_boundaries(self) -> None:
        normalizer = Normalizer()
        self.assertEqual(normalizer.tokenize("አማርኛ፣ ቋንቋ።"), ["አማርኛ", "ቋንቋ"])
        self.assertEqual(normalizer.tokenize("አማርኛ፡ቋንቋ"), ["አማርኛ", "ቋንቋ"])

    def test_orthographic_mapping_is_opt_in(self) -> None:
        self.assertNotEqual(Normalizer().canonicalize_token("ሀ"), Normalizer().canonicalize_token("ኀ"))
        mapped = Normalizer(orthographic_map={"ኀ": "ሀ"})
        self.assertEqual(mapped.canonicalize_token("ኀ"), "ሀ")

    def test_non_ethiopic_noise_removal_is_configurable(self) -> None:
        strict = Normalizer(keep_non_ethiopic_text=False)
        self.assertEqual(strict.clean_text("latin አማርኛ"), "አማርኛ")


class StorageTests(unittest.TestCase):
    def test_store_rejects_mixed_normalization_profiles(self) -> None:
        with CandidateStore(":memory:") as store:
            store.bind_normalization_profile(Normalizer().profile_id)
            with self.assertRaises(ValueError):
                store.bind_normalization_profile(
                    Normalizer(orthographic_map={"ኀ": "ሀ"}).profile_id
                )

class FilteringTests(unittest.TestCase):
    def test_exact_hit_accepts_and_oov_is_not_autoaccepted(self) -> None:
        normalizer = Normalizer()
        model = CharNgramModel(n=2).fit(["አማርኛ", "ቋንቋ", "አማርኛ"])
        verifier = Verifier(normalizer, {"አማርኛ"}, accept_exact=True, char_lm=model)
        self.assertEqual(verifier.verify("አማርኛ").outcome, "accept")
        self.assertIn(verifier.verify("ቋንቋ").outcome, {"review", "reject"})

    def test_pipeline_persists_decision_and_verified_word(self) -> None:
        with CandidateStore(":memory:") as store:
            verifier = Verifier(Normalizer(), {"አማርኛ"}, accept_exact=True)
            pipeline = VerificationPipeline(store, verifier)
            decision = pipeline.verify_one("አማርኛ", source_uri="test:lexicon")
            self.assertEqual(decision.outcome, "accept")
            self.assertEqual(store.decision_count(), 1)
            self.assertEqual(store.verified_count(), 1)


if __name__ == "__main__":
    unittest.main()
