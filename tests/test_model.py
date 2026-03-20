"""Tests for the HSClassifier model."""

import os
import tempfile

import numpy as np
import pytest

from classifier.features import FeatureExtractor
from classifier.hierarchy import HSHierarchy
from classifier.model import HSClassifier
from classifier.preprocessor import TextPreprocessor


@pytest.fixture
def sample_data():
    """Create sample training data."""
    descriptions = [
        "fresh atlantic salmon fillets frozen",
        "frozen shrimp peeled deveined",
        "live lobster from atlantic ocean",
        "dried cod fish salted",
        "cotton t-shirts men short sleeve",
        "women silk blouse embroidered",
        "polyester jacket waterproof",
        "wool sweater knitted handmade",
        "steel bolts hexagonal M10",
        "iron nails galvanized 50mm",
        "copper wire insulated 2.5mm",
        "aluminum sheets 1mm thickness",
        "wooden dining table oak",
        "plywood sheets birch 18mm",
        "bamboo cutting board kitchen",
        "cork flooring tiles natural",
        "plastic bags polyethylene",
        "rubber gloves industrial",
        "pvc pipes 50mm diameter",
        "silicone sealant transparent",
    ]
    chapters = [
        "03", "03", "03", "03",
        "61", "61", "61", "61",
        "73", "73", "74", "76",
        "94", "44", "44", "45",
        "39", "40", "39", "39",
    ]
    headings = [
        "0304", "0306", "0306", "0305",
        "6109", "6106", "6101", "6110",
        "7318", "7317", "7413", "7606",
        "9403", "4412", "4419", "4502",
        "3923", "4015", "3917", "3910",
    ]
    subheadings = [
        "030414", "030617", "030631", "030551",
        "610910", "610610", "610110", "611010",
        "731815", "731700", "741300", "760612",
        "940360", "441231", "441900", "450200",
        "392321", "401511", "391723", "391000",
    ]
    return descriptions, chapters, headings, subheadings


@pytest.fixture
def trained_classifier(sample_data):
    """Create and train a classifier with sample data."""
    descriptions, chapters, headings, subheadings = sample_data
    classifier = HSClassifier(use_lightgbm=False)
    classifier.train(descriptions, chapters, headings, subheadings)
    return classifier


class TestHSClassifierInit:
    """Tests for HSClassifier initialization."""

    def test_default_init(self):
        """Test default initialization."""
        clf = HSClassifier()
        assert clf.hierarchy is not None
        assert clf.preprocessor is not None
        assert clf.feature_extractor is not None
        assert clf.is_trained is False

    def test_custom_params(self):
        """Test initialization with custom parameters."""
        hierarchy = HSHierarchy()
        preprocessor = TextPreprocessor(language="ru")
        clf = HSClassifier(
            hierarchy=hierarchy,
            preprocessor=preprocessor,
            use_lightgbm=False,
        )
        assert clf.preprocessor.language == "ru"
        assert clf.use_lightgbm is False


class TestHSClassifierTraining:
    """Tests for HSClassifier training."""

    def test_train_returns_metrics(self, sample_data):
        """Test that training returns metric dictionary."""
        descriptions, chapters, headings, subheadings = sample_data
        clf = HSClassifier(use_lightgbm=False)
        metrics = clf.train(descriptions, chapters, headings, subheadings)

        assert "chapter_accuracy" in metrics
        assert "heading_accuracy" in metrics
        assert "subheading_accuracy" in metrics
        assert "num_samples" in metrics
        assert metrics["num_samples"] == len(descriptions)

    def test_is_trained_after_training(self, trained_classifier):
        """Test that is_trained flag is set after training."""
        assert trained_classifier.is_trained is True

    def test_train_accuracy_above_zero(self, sample_data):
        """Test that training accuracy is above zero."""
        descriptions, chapters, headings, subheadings = sample_data
        clf = HSClassifier(use_lightgbm=False)
        metrics = clf.train(descriptions, chapters, headings, subheadings)
        assert metrics["chapter_accuracy"] > 0.0


class TestHSClassifierPrediction:
    """Tests for HSClassifier prediction."""

    def test_predict_returns_three_levels(self, trained_classifier):
        """Test that prediction returns all three levels."""
        result = trained_classifier.predict("frozen salmon fillets")
        assert "chapter" in result
        assert "heading" in result
        assert "subheading" in result

    def test_predict_has_confidence(self, trained_classifier):
        """Test that predictions include confidence scores."""
        result = trained_classifier.predict("cotton shirts")
        assert 0.0 <= result["chapter"]["confidence"] <= 1.0
        assert 0.0 <= result["heading"]["confidence"] <= 1.0
        assert 0.0 <= result["subheading"]["confidence"] <= 1.0

    def test_predict_has_code(self, trained_classifier):
        """Test that predictions include codes."""
        result = trained_classifier.predict("steel bolts")
        assert "code" in result["chapter"]
        assert "code" in result["heading"]
        assert "code" in result["subheading"]

    def test_predict_raises_if_not_trained(self):
        """Test that predict raises error if not trained."""
        clf = HSClassifier(use_lightgbm=False)
        with pytest.raises(RuntimeError, match="trained"):
            clf.predict("some description")

    def test_predict_batch(self, trained_classifier):
        """Test batch prediction."""
        descriptions = ["frozen fish", "cotton t-shirts", "steel nails"]
        results = trained_classifier.predict_batch(descriptions)
        assert len(results) == 3
        for result in results:
            assert "chapter" in result


class TestHSClassifierSuggest:
    """Tests for HSClassifier suggest method."""

    def test_suggest_returns_candidates(self, trained_classifier):
        """Test that suggest returns candidate list."""
        candidates = trained_classifier.suggest("plastic bags", top_k=3)
        assert len(candidates) <= 3
        assert len(candidates) > 0

    def test_suggest_sorted_by_confidence(self, trained_classifier):
        """Test that candidates are sorted by confidence descending."""
        candidates = trained_classifier.suggest("wooden table", top_k=5)
        confidences = [c["confidence"] for c in candidates]
        assert confidences == sorted(confidences, reverse=True)


class TestHSClassifierPersistence:
    """Tests for model save/load."""

    def test_save_and_load(self, trained_classifier):
        """Test that model can be saved and loaded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pkl")
            trained_classifier.save(path)
            assert os.path.exists(path)

            loaded = HSClassifier.load(path)
            assert loaded.is_trained is True

    def test_loaded_model_predicts(self, trained_classifier):
        """Test that loaded model produces predictions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pkl")
            trained_classifier.save(path)
            loaded = HSClassifier.load(path)

            result = loaded.predict("rubber gloves")
            assert "chapter" in result
            assert "heading" in result
            assert "subheading" in result
