"""Tests for the TextPreprocessor."""

import pytest

from classifier.preprocessor import TextPreprocessor


@pytest.fixture
def preprocessor():
    """Create a default preprocessor."""
    return TextPreprocessor(language="en")


class TestTextPreprocessor:
    """Tests for TextPreprocessor."""

    def test_lowercase(self, preprocessor):
        """Test that text is lowercased."""
        result = preprocessor.preprocess("FROZEN SALMON Fillets")
        assert result == result.lower()

    def test_remove_special_characters(self, preprocessor):
        """Test removal of special characters."""
        result = preprocessor.preprocess("steel bolts (M10) #50")
        assert "(" not in result
        assert ")" not in result
        assert "#" not in result

    def test_stopword_removal(self, preprocessor):
        """Test that English stopwords are removed."""
        result = preprocessor.preprocess("the fish is in the box")
        assert "the" not in result.split()
        assert "is" not in result.split()
        assert "in" not in result.split()

    def test_abbreviation_expansion(self, preprocessor):
        """Test abbreviation expansion."""
        result = preprocessor.preprocess("50 pcs of cotton qty 100 pkg")
        assert "pieces" in result
        assert "quantity" in result
        assert "package" in result

    def test_empty_string(self, preprocessor):
        """Test handling of empty string."""
        assert preprocessor.preprocess("") == ""
        assert preprocessor.preprocess("   ") == ""

    def test_whitespace_normalization(self, preprocessor):
        """Test that multiple spaces are collapsed."""
        result = preprocessor.preprocess("cotton    shirts   blue")
        assert "  " not in result

    def test_russian_stopwords(self):
        """Test Russian stopword removal."""
        proc = TextPreprocessor(language="ru")
        result = proc.preprocess("рыба и мясо в коробке")
        assert "и" not in result.split()
        assert "в" not in result.split()

    def test_language_detection_english(self, preprocessor):
        """Test language detection for English."""
        lang = preprocessor.detect_language("frozen fish fillets from Norway")
        assert lang == "en"

    def test_language_detection_russian(self, preprocessor):
        """Test language detection for Russian."""
        lang = preprocessor.detect_language("замороженное филе лосося")
        assert lang == "ru"

    def test_set_language(self, preprocessor):
        """Test language switching."""
        preprocessor.set_language("ru")
        assert preprocessor.language == "ru"

    def test_min_token_length(self):
        """Test filtering of short tokens."""
        proc = TextPreprocessor(
            language="en",
            remove_stopwords=False,
            min_token_length=3,
        )
        result = proc.preprocess("a box of red t shirts")
        tokens = result.split()
        for token in tokens:
            assert len(token) >= 3
