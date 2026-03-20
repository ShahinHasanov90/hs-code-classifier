"""
Hierarchical HS Code Classifier.

Multi-level classification model that predicts HS codes at three levels:
  - Chapter (2-digit)
  - Heading (4-digit)
  - Subheading (6-digit)

Uses a TF-IDF + LightGBM pipeline with hierarchical cascade, where each
level's prediction feeds into the next level as an additional feature.
"""

import os
import pickle
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import hstack, issparse

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder

from classifier.features import FeatureExtractor
from classifier.hierarchy import HSHierarchy
from classifier.preprocessor import TextPreprocessor


class HSClassifier:
    """
    Hierarchical HS code classifier.

    Predicts chapter (2-digit), heading (4-digit), and subheading (6-digit)
    codes using a cascade of classifiers, where each level receives the
    predicted code from the previous level as an additional feature.
    """

    def __init__(
        self,
        hierarchy: Optional[HSHierarchy] = None,
        preprocessor: Optional[TextPreprocessor] = None,
        feature_extractor: Optional[FeatureExtractor] = None,
        use_lightgbm: bool = True,
        lgbm_params: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the classifier.

        Args:
            hierarchy: HS hierarchy manager. If None, an empty one is created.
            preprocessor: Text preprocessor. If None, default is used.
            feature_extractor: Feature extractor. If None, default is used.
            use_lightgbm: Whether to use LightGBM (falls back to sklearn GBM).
            lgbm_params: LightGBM parameters override.
        """
        self.hierarchy = hierarchy or HSHierarchy()
        self.preprocessor = preprocessor or TextPreprocessor()
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.use_lightgbm = use_lightgbm and HAS_LIGHTGBM

        default_lgbm_params = {
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        if lgbm_params:
            default_lgbm_params.update(lgbm_params)
        self.lgbm_params = default_lgbm_params

        # Level-specific classifiers and label encoders
        self._chapter_model = None
        self._heading_model = None
        self._subheading_model = None

        self._chapter_encoder = LabelEncoder()
        self._heading_encoder = LabelEncoder()
        self._subheading_encoder = LabelEncoder()

        self._is_trained = False

    def _create_model(self) -> Any:
        """Create a gradient boosting model (LightGBM or sklearn fallback)."""
        if self.use_lightgbm:
            return lgb.LGBMClassifier(**self.lgbm_params)
        else:
            return GradientBoostingClassifier(
                n_estimators=self.lgbm_params.get("n_estimators", 200),
                max_depth=self.lgbm_params.get("max_depth", 6),
                learning_rate=self.lgbm_params.get("learning_rate", 0.05),
                random_state=self.lgbm_params.get("random_state", 42),
            )

    def train(
        self,
        descriptions: List[str],
        chapters: List[str],
        headings: List[str],
        subheadings: List[str],
    ) -> Dict[str, Any]:
        """
        Train the hierarchical classifier.

        Args:
            descriptions: Raw goods descriptions.
            chapters: Ground truth chapter codes (2-digit).
            headings: Ground truth heading codes (4-digit).
            subheadings: Ground truth subheading codes (6-digit).

        Returns:
            Training metrics for each level.
        """
        # Preprocess descriptions
        processed = [self.preprocessor.preprocess(d) for d in descriptions]

        # Extract features
        X = self.feature_extractor.fit_transform(processed)

        # Encode labels
        y_chapter = self._chapter_encoder.fit_transform(chapters)
        y_heading = self._heading_encoder.fit_transform(headings)
        y_subheading = self._subheading_encoder.fit_transform(subheadings)

        # Train chapter classifier
        self._chapter_model = self._create_model()
        self._chapter_model.fit(X, y_chapter)
        chapter_acc = np.mean(self._chapter_model.predict(X) == y_chapter)

        # Train heading classifier with chapter prediction as feature
        chapter_pred = self._chapter_model.predict(X).reshape(-1, 1)
        X_heading = hstack([X, chapter_pred]) if issparse(X) else np.hstack([X, chapter_pred])
        self._heading_model = self._create_model()
        self._heading_model.fit(X_heading, y_heading)
        heading_acc = np.mean(self._heading_model.predict(X_heading) == y_heading)

        # Train subheading classifier with heading prediction as feature
        heading_pred = self._heading_model.predict(X_heading).reshape(-1, 1)
        X_subheading = hstack([X_heading, heading_pred]) if issparse(X_heading) else np.hstack([X_heading, heading_pred])
        self._subheading_model = self._create_model()
        self._subheading_model.fit(X_subheading, y_subheading)
        subheading_acc = np.mean(self._subheading_model.predict(X_subheading) == y_subheading)

        self._is_trained = True

        return {
            "chapter_accuracy": float(chapter_acc),
            "heading_accuracy": float(heading_acc),
            "subheading_accuracy": float(subheading_acc),
            "num_samples": len(descriptions),
            "num_chapters": len(self._chapter_encoder.classes_),
            "num_headings": len(self._heading_encoder.classes_),
            "num_subheadings": len(self._subheading_encoder.classes_),
        }

    def predict(self, description: str, language: Optional[str] = None) -> Dict[str, Any]:
        """
        Predict HS codes for a single goods description.

        Args:
            description: Raw goods description.
            language: Optional language code for preprocessing.

        Returns:
            Dictionary with chapter, heading, and subheading predictions,
            each containing code, description, and confidence.
        """
        if not self._is_trained:
            raise RuntimeError("Classifier must be trained before prediction.")

        if language:
            self.preprocessor.set_language(language)

        processed = self.preprocessor.preprocess(description)
        X = self.feature_extractor.transform([processed])

        # Chapter prediction
        chapter_proba = self._chapter_model.predict_proba(X)[0]
        chapter_idx = np.argmax(chapter_proba)
        chapter_code = self._chapter_encoder.inverse_transform([chapter_idx])[0]
        chapter_conf = float(chapter_proba[chapter_idx])

        # Heading prediction (conditioned on chapter)
        chapter_feat = np.array([[chapter_idx]])
        X_heading = hstack([X, chapter_feat]) if issparse(X) else np.hstack([X, chapter_feat])
        heading_proba = self._heading_model.predict_proba(X_heading)[0]
        heading_idx = np.argmax(heading_proba)
        heading_code = self._heading_encoder.inverse_transform([heading_idx])[0]
        heading_conf = float(heading_proba[heading_idx])

        # Subheading prediction (conditioned on heading)
        heading_feat = np.array([[heading_idx]])
        X_subheading = hstack([X_heading, heading_feat]) if issparse(X_heading) else np.hstack([X_heading, heading_feat])
        subheading_proba = self._subheading_model.predict_proba(X_subheading)[0]
        subheading_idx = np.argmax(subheading_proba)
        subheading_code = self._subheading_encoder.inverse_transform([subheading_idx])[0]
        subheading_conf = float(subheading_proba[subheading_idx])

        return {
            "chapter": {
                "code": str(chapter_code),
                "description": self.hierarchy.get_chapter(chapter_code),
                "confidence": chapter_conf,
            },
            "heading": {
                "code": str(heading_code),
                "description": self.hierarchy.get_heading(heading_code),
                "confidence": heading_conf,
            },
            "subheading": {
                "code": str(subheading_code),
                "description": self.hierarchy.get_subheading(subheading_code),
                "confidence": subheading_conf,
            },
        }

    def predict_batch(
        self, descriptions: List[str], language: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Predict HS codes for multiple descriptions.

        Args:
            descriptions: List of raw goods descriptions.
            language: Optional language code for preprocessing.

        Returns:
            List of prediction dictionaries.
        """
        return [self.predict(d, language) for d in descriptions]

    def suggest(
        self,
        description: str,
        top_k: int = 5,
        language: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get top-K candidate subheading codes with confidence scores.

        Args:
            description: Raw goods description.
            top_k: Number of candidates to return.
            language: Optional language code.

        Returns:
            List of candidate dictionaries sorted by confidence.
        """
        if not self._is_trained:
            raise RuntimeError("Classifier must be trained before prediction.")

        if language:
            self.preprocessor.set_language(language)

        processed = self.preprocessor.preprocess(description)
        X = self.feature_extractor.transform([processed])

        # Get chapter prediction
        chapter_proba = self._chapter_model.predict_proba(X)[0]
        chapter_idx = np.argmax(chapter_proba)

        # Get heading prediction
        chapter_feat = np.array([[chapter_idx]])
        X_heading = hstack([X, chapter_feat]) if issparse(X) else np.hstack([X, chapter_feat])
        heading_proba = self._heading_model.predict_proba(X_heading)[0]
        heading_idx = np.argmax(heading_proba)

        # Get top-K subheading predictions
        heading_feat = np.array([[heading_idx]])
        X_subheading = hstack([X_heading, heading_feat]) if issparse(X_heading) else np.hstack([X_heading, heading_feat])
        subheading_proba = self._subheading_model.predict_proba(X_subheading)[0]

        top_indices = np.argsort(subheading_proba)[::-1][:top_k]
        candidates = []
        for idx in top_indices:
            code = self._subheading_encoder.inverse_transform([idx])[0]
            candidates.append({
                "code": str(code),
                "description": self.hierarchy.get_subheading(code),
                "confidence": float(subheading_proba[idx]),
            })

        return candidates

    def save(self, path: str) -> None:
        """
        Save the trained model to disk.

        Args:
            path: File path for the model pickle.
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        state = {
            "chapter_model": self._chapter_model,
            "heading_model": self._heading_model,
            "subheading_model": self._subheading_model,
            "chapter_encoder": self._chapter_encoder,
            "heading_encoder": self._heading_encoder,
            "subheading_encoder": self._subheading_encoder,
            "feature_extractor": self.feature_extractor,
            "preprocessor": self.preprocessor,
            "hierarchy": self.hierarchy,
            "lgbm_params": self.lgbm_params,
            "use_lightgbm": self.use_lightgbm,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str) -> "HSClassifier":
        """
        Load a trained model from disk.

        Args:
            path: File path to the model pickle.

        Returns:
            A trained HSClassifier instance.
        """
        with open(path, "rb") as f:
            state = pickle.load(f)

        instance = cls(
            hierarchy=state["hierarchy"],
            preprocessor=state["preprocessor"],
            feature_extractor=state["feature_extractor"],
            use_lightgbm=state.get("use_lightgbm", True),
            lgbm_params=state.get("lgbm_params"),
        )
        instance._chapter_model = state["chapter_model"]
        instance._heading_model = state["heading_model"]
        instance._subheading_model = state["subheading_model"]
        instance._chapter_encoder = state["chapter_encoder"]
        instance._heading_encoder = state["heading_encoder"]
        instance._subheading_encoder = state["subheading_encoder"]
        instance._is_trained = True

        return instance

    @property
    def is_trained(self) -> bool:
        """Whether the classifier has been trained."""
        return self._is_trained
