"""Tests for the FeatureExtractor."""

import numpy as np
import pytest

from classifier.features import FeatureExtractor, TRADE_KEYWORDS, UNIT_PATTERNS


@pytest.fixture
def extractor():
    """Create a fitted feature extractor."""
    texts = [
        "frozen salmon fillets 10 kg",
        "cotton t-shirts men",
        "steel bolts hexagonal M10",
        "plastic bags polyethylene 500 pcs",
        "wooden table oak furniture",
    ]
    ext = FeatureExtractor(
        max_tfidf_features=100,
        max_char_features=50,
    )
    ext.fit(texts)
    return ext


class TestFeatureExtractor:
    """Tests for FeatureExtractor."""

    def test_fit_sets_fitted_flag(self, extractor):
        """Test that fitting sets the is_fitted property."""
        assert extractor.is_fitted is True

    def test_unfitted_transform_raises(self):
        """Test that transforming before fitting raises error."""
        ext = FeatureExtractor()
        with pytest.raises(RuntimeError, match="fitted"):
            ext.transform(["some text"])

    def test_transform_returns_matrix(self, extractor):
        """Test that transform returns a feature matrix."""
        result = extractor.transform(["frozen fish"])
        assert result.shape[0] == 1
        assert result.shape[1] > 0

    def test_fit_transform(self):
        """Test fit_transform combines fit and transform."""
        ext = FeatureExtractor(max_tfidf_features=50, max_char_features=20)
        texts = ["frozen fish", "cotton shirt", "steel bolt"]
        result = ext.fit_transform(texts)
        assert result.shape[0] == 3
        assert ext.is_fitted is True

    def test_extract_units_kg(self):
        """Test unit extraction for kilograms."""
        units = FeatureExtractor.extract_units("salmon 10 kg net weight")
        assert "kg" in units
        assert units["kg"] == 10.0

    def test_extract_units_pcs(self):
        """Test unit extraction for pieces."""
        units = FeatureExtractor.extract_units("bolts 500 pcs")
        assert "pcs" in units
        assert units["pcs"] == 500.0

    def test_extract_units_liters(self):
        """Test unit extraction for liters."""
        units = FeatureExtractor.extract_units("olive oil 5 liters")
        assert "liters" in units
        assert units["liters"] == 5.0

    def test_extract_keywords(self):
        """Test keyword extraction."""
        keywords = FeatureExtractor.extract_keywords("fresh organic cotton fabric")
        assert "fresh" in keywords
        assert "organic" in keywords
        assert "cotton" in keywords

    def test_extract_keywords_empty(self):
        """Test keyword extraction with no matches."""
        keywords = FeatureExtractor.extract_keywords("xyz abc 123")
        assert len(keywords) == 0

    def test_multiple_texts_shape(self, extractor):
        """Test that multiple texts produce correct number of rows."""
        texts = ["fish", "cotton", "steel"]
        result = extractor.transform(texts)
        assert result.shape[0] == 3
