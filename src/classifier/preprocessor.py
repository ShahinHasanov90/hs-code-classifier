"""
Text preprocessing for goods descriptions.

Handles lowercasing, stopword removal, abbreviation expansion,
and multi-language normalization (EN/RU/AZ).
"""

import re
import unicodedata
from typing import Optional


# Common trade abbreviations and their expansions
ABBREVIATIONS = {
    "qty": "quantity",
    "pcs": "pieces",
    "pkg": "package",
    "ctn": "carton",
    "cntrs": "containers",
    "approx": "approximately",
    "min": "minimum",
    "max": "maximum",
    "diam": "diameter",
    "vol": "volume",
    "wt": "weight",
    "temp": "temperature",
    "mfg": "manufacturing",
    "mfr": "manufacturer",
    "govt": "government",
    "intl": "international",
    "dept": "department",
    "assmt": "assortment",
    "misc": "miscellaneous",
    "incl": "including",
    "excl": "excluding",
    "approx": "approximately",
    "w/": "with",
    "w/o": "without",
    "ss": "stainless steel",
    "al": "aluminum",
    "hdpe": "high density polyethylene",
    "ldpe": "low density polyethylene",
    "pp": "polypropylene",
    "pvc": "polyvinyl chloride",
    "uv": "ultraviolet",
    "led": "light emitting diode",
    "ac": "alternating current",
    "dc": "direct current",
}

# Stopwords for supported languages
STOPWORDS = {
    "en": {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "of", "in", "to", "for",
        "with", "on", "at", "from", "by", "as", "into", "through", "during",
        "before", "after", "above", "below", "between", "and", "but", "or",
        "nor", "not", "no", "so", "if", "then", "than", "too", "very",
        "just", "about", "also", "that", "this", "these", "those", "it",
        "its", "they", "them", "their", "we", "our", "you", "your", "he",
        "she", "him", "her", "his",
    },
    "ru": {
        "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как",
        "а", "то", "все", "она", "так", "его", "но", "да", "ты", "к", "у",
        "же", "вы", "за", "бы", "по", "только", "ее", "мне", "было", "вот",
        "от", "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда",
        "даже", "ну", "вдруг", "ли", "если", "уже", "или", "ни", "быть",
        "был", "него", "до", "вас", "нибудь", "опять", "уж", "вам", "ведь",
        "там", "потом", "себя", "ничего", "ей", "может", "они", "тут",
        "где", "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем",
        "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
        "себе", "под",
    },
    "az": {
        "və", "bir", "bu", "da", "də", "ki", "ilə", "o", "olan", "olur",
        "olar", "onun", "üçün", "daha", "çox", "az", "belə", "nə", "hər",
        "öz", "biz", "siz", "onlar", "mən", "sən", "lakin", "amma",
        "ancaq", "yalnız", "artıq", "həm", "ya", "isə", "idi", "imiş",
        "olub", "var", "yox", "heç", "bütün", "digər", "başqa",
    },
}


class TextPreprocessor:
    """Preprocesses goods descriptions for HS code classification."""

    def __init__(
        self,
        language: str = "en",
        remove_stopwords: bool = True,
        expand_abbreviations: bool = True,
        min_token_length: int = 2,
    ):
        """
        Initialize the text preprocessor.

        Args:
            language: Language code ('en', 'ru', 'az'). Defaults to 'en'.
            remove_stopwords: Whether to remove stopwords. Defaults to True.
            expand_abbreviations: Whether to expand abbreviations. Defaults to True.
            min_token_length: Minimum token length to keep. Defaults to 2.
        """
        self.language = language.lower()
        self.remove_stopwords = remove_stopwords
        self.expand_abbreviations = expand_abbreviations
        self.min_token_length = min_token_length

        self._stopwords = STOPWORDS.get(self.language, STOPWORDS["en"])

    def preprocess(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to a text description.

        Args:
            text: Raw goods description.

        Returns:
            Preprocessed text.
        """
        if not text or not text.strip():
            return ""

        text = self.normalize_unicode(text)
        text = self.lowercase(text)
        text = self.remove_special_characters(text)
        text = self.normalize_whitespace(text)

        if self.expand_abbreviations:
            text = self.expand_abbrevs(text)

        if self.remove_stopwords:
            text = self.remove_stops(text)

        text = self.filter_short_tokens(text)
        return text.strip()

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Normalize Unicode characters to NFC form."""
        return unicodedata.normalize("NFC", text)

    @staticmethod
    def lowercase(text: str) -> str:
        """Convert text to lowercase."""
        return text.lower()

    @staticmethod
    def remove_special_characters(text: str) -> str:
        """Remove special characters, keeping letters, digits, and spaces."""
        text = re.sub(r"[^\w\s]", " ", text)
        return text

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Collapse multiple whitespace characters into a single space."""
        return re.sub(r"\s+", " ", text).strip()

    def expand_abbrevs(self, text: str) -> str:
        """Expand known trade abbreviations."""
        tokens = text.split()
        expanded = []
        for token in tokens:
            lower_token = token.lower()
            if lower_token in ABBREVIATIONS:
                expanded.append(ABBREVIATIONS[lower_token])
            else:
                expanded.append(token)
        return " ".join(expanded)

    def remove_stops(self, text: str) -> str:
        """Remove stopwords for the configured language."""
        tokens = text.split()
        filtered = [t for t in tokens if t.lower() not in self._stopwords]
        return " ".join(filtered)

    def filter_short_tokens(self, text: str) -> str:
        """Remove tokens shorter than min_token_length."""
        tokens = text.split()
        filtered = [t for t in tokens if len(t) >= self.min_token_length]
        return " ".join(filtered)

    def detect_language(self, text: str) -> str:
        """
        Simple heuristic language detection based on character ranges.

        Args:
            text: Input text.

        Returns:
            Detected language code: 'en', 'ru', or 'az'.
        """
        cyrillic_count = len(re.findall(r"[\u0400-\u04FF]", text))
        latin_count = len(re.findall(r"[a-zA-Z]", text))
        az_specific = len(re.findall(r"[əöüçşğıİ]", text))

        total = cyrillic_count + latin_count
        if total == 0:
            return "en"

        if cyrillic_count > latin_count:
            return "ru"
        elif az_specific > 0 and az_specific / max(latin_count, 1) > 0.05:
            return "az"
        else:
            return "en"

    def set_language(self, language: str) -> None:
        """Update the preprocessor language and reload stopwords."""
        self.language = language.lower()
        self._stopwords = STOPWORDS.get(self.language, STOPWORDS["en"])
