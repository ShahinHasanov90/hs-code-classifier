"""
Feature extraction for HS code classification.

Extracts TF-IDF features, character n-grams, keywords, and unit information
from preprocessed goods descriptions.
"""

import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import hstack, issparse
from sklearn.feature_extraction.text import TfidfVectorizer


# Standard trade units and their normalized forms
UNIT_PATTERNS = {
    "kg": r"\b(\d+[\.,]?\d*)\s*(kg|kgs|kilogram|kilograms|кг|килограмм)\b",
    "g": r"\b(\d+[\.,]?\d*)\s*(g|grams|gram|гр|грамм)\b",
    "t": r"\b(\d+[\.,]?\d*)\s*(t|ton|tons|tonne|tonnes|тонн|тонна)\b",
    "pcs": r"\b(\d+[\.,]?\d*)\s*(pcs|pieces|piece|pc|шт|штук|штука)\b",
    "liters": r"\b(\d+[\.,]?\d*)\s*(l|lt|ltr|liters|litres|liter|litre|литр|литров)\b",
    "m": r"\b(\d+[\.,]?\d*)\s*(m|meters|metres|meter|metre|метр|метров)\b",
    "m2": r"\b(\d+[\.,]?\d*)\s*(m2|sq\.?\s*m|square\s*meters?|кв\.?\s*м)\b",
    "m3": r"\b(\d+[\.,]?\d*)\s*(m3|cu\.?\s*m|cubic\s*meters?|куб\.?\s*м)\b",
    "pairs": r"\b(\d+[\.,]?\d*)\s*(pairs?|пар|пара)\b",
    "rolls": r"\b(\d+[\.,]?\d*)\s*(rolls?|рулон|рулонов)\b",
    "boxes": r"\b(\d+[\.,]?\d*)\s*(box|boxes|коробк[аи]|ящик|ящиков)\b",
    "sets": r"\b(\d+[\.,]?\d*)\s*(sets?|комплект|комплектов|набор|наборов)\b",
}

# Keywords associated with trade characteristics
TRADE_KEYWORDS = [
    "fresh", "frozen", "dried", "raw", "processed", "refined", "crude",
    "organic", "synthetic", "artificial", "natural", "pure", "mixed",
    "solid", "liquid", "powder", "granular", "flake",
    "new", "used", "secondhand", "reconditioned",
    "bulk", "packaged", "bottled", "canned", "boxed",
    "industrial", "agricultural", "pharmaceutical", "cosmetic",
    "electric", "electronic", "mechanical", "hydraulic", "pneumatic",
    "steel", "iron", "aluminum", "copper", "plastic", "rubber",
    "cotton", "wool", "silk", "polyester", "nylon", "leather",
    "wood", "paper", "glass", "ceramic", "stone", "concrete",
]


class FeatureExtractor:
    """Extracts features from preprocessed goods descriptions."""

    def __init__(
        self,
        max_tfidf_features: int = 10000,
        ngram_range: Tuple[int, int] = (1, 2),
        char_ngram_range: Tuple[int, int] = (2, 4),
        max_char_features: int = 5000,
        use_char_ngrams: bool = True,
        use_unit_features: bool = True,
        use_keyword_features: bool = True,
    ):
        """
        Initialize the feature extractor.

        Args:
            max_tfidf_features: Maximum number of word-level TF-IDF features.
            ngram_range: Word n-gram range for TF-IDF.
            char_ngram_range: Character n-gram range.
            max_char_features: Maximum number of character n-gram features.
            use_char_ngrams: Whether to use character n-gram features.
            use_unit_features: Whether to extract unit features.
            use_keyword_features: Whether to extract keyword features.
        """
        self.max_tfidf_features = max_tfidf_features
        self.ngram_range = ngram_range
        self.char_ngram_range = char_ngram_range
        self.max_char_features = max_char_features
        self.use_char_ngrams = use_char_ngrams
        self.use_unit_features = use_unit_features
        self.use_keyword_features = use_keyword_features

        self.word_tfidf = TfidfVectorizer(
            max_features=max_tfidf_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            dtype=np.float32,
        )

        self.char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            max_features=max_char_features,
            ngram_range=char_ngram_range,
            sublinear_tf=True,
            dtype=np.float32,
        ) if use_char_ngrams else None

        self._is_fitted = False

    def fit(self, texts: List[str]) -> "FeatureExtractor":
        """
        Fit the feature extractor on training texts.

        Args:
            texts: List of preprocessed text descriptions.

        Returns:
            Self for method chaining.
        """
        self.word_tfidf.fit(texts)
        if self.char_tfidf is not None:
            self.char_tfidf.fit(texts)
        self._is_fitted = True
        return self

    def transform(self, texts: List[str]) -> Any:
        """
        Transform texts into feature vectors.

        Args:
            texts: List of preprocessed text descriptions.

        Returns:
            Feature matrix (sparse or dense depending on components used).
        """
        if not self._is_fitted:
            raise RuntimeError("FeatureExtractor must be fitted before transform.")

        features = [self.word_tfidf.transform(texts)]

        if self.char_tfidf is not None:
            features.append(self.char_tfidf.transform(texts))

        if self.use_unit_features:
            unit_feats = self._extract_unit_features(texts)
            features.append(unit_feats)

        if self.use_keyword_features:
            keyword_feats = self._extract_keyword_features(texts)
            features.append(keyword_feats)

        return hstack(features)

    def fit_transform(self, texts: List[str]) -> Any:
        """Fit and transform in one step."""
        self.fit(texts)
        return self.transform(texts)

    def _extract_unit_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract unit-based features from descriptions.

        Returns a matrix with columns for each unit type indicating
        presence (1) or absence (0).
        """
        unit_names = sorted(UNIT_PATTERNS.keys())
        features = np.zeros((len(texts), len(unit_names)), dtype=np.float32)

        for i, text in enumerate(texts):
            for j, unit_name in enumerate(unit_names):
                pattern = UNIT_PATTERNS[unit_name]
                if re.search(pattern, text, re.IGNORECASE):
                    features[i, j] = 1.0

        return features

    def _extract_keyword_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract trade keyword features.

        Returns a matrix with columns for each keyword indicating
        presence (1) or absence (0).
        """
        features = np.zeros((len(texts), len(TRADE_KEYWORDS)), dtype=np.float32)

        for i, text in enumerate(texts):
            text_lower = text.lower()
            tokens = set(text_lower.split())
            for j, keyword in enumerate(TRADE_KEYWORDS):
                if keyword in tokens:
                    features[i, j] = 1.0

        return features

    @staticmethod
    def extract_units(text: str) -> Dict[str, Optional[float]]:
        """
        Extract units and quantities from a text description.

        Args:
            text: Input text.

        Returns:
            Dictionary mapping unit names to detected quantities (or None if
            the unit is present without a parseable quantity).
        """
        detected = {}
        for unit_name, pattern in UNIT_PATTERNS.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    value = float(match.group(1).replace(",", "."))
                    detected[unit_name] = value
                except (ValueError, IndexError):
                    detected[unit_name] = None
        return detected

    @staticmethod
    def extract_keywords(text: str) -> List[str]:
        """
        Extract recognized trade keywords from a text description.

        Args:
            text: Input text.

        Returns:
            List of matched keywords.
        """
        text_lower = text.lower()
        tokens = set(text_lower.split())
        return [kw for kw in TRADE_KEYWORDS if kw in tokens]

    @property
    def is_fitted(self) -> bool:
        """Whether the feature extractor has been fitted."""
        return self._is_fitted
