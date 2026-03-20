"""
HS Code Classifier - ML-powered Harmonized System code classification.

Hierarchical multi-level classifier predicting chapter (2-digit),
heading (4-digit), and subheading (6-digit) codes from goods descriptions.
"""

__version__ = "1.0.0"
__author__ = "Shahin Hasanov"

from classifier.model import HSClassifier
from classifier.preprocessor import TextPreprocessor
from classifier.features import FeatureExtractor
from classifier.hierarchy import HSHierarchy

__all__ = [
    "HSClassifier",
    "TextPreprocessor",
    "FeatureExtractor",
    "HSHierarchy",
]
