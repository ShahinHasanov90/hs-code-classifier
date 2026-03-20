"""
Training pipeline for the HS code classifier.

Handles data loading, stratified splits, hyperparameter tuning,
and model persistence.
"""

import argparse
import csv
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split

from classifier.features import FeatureExtractor
from classifier.hierarchy import HSHierarchy
from classifier.model import HSClassifier
from classifier.preprocessor import TextPreprocessor

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load model configuration from a YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_training_data(
    data_path: str,
    description_col: str = "description",
    chapter_col: str = "chapter",
    heading_col: str = "heading",
    subheading_col: str = "subheading",
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Load training data from a CSV file.

    Args:
        data_path: Path to the CSV file.
        description_col: Column name for goods descriptions.
        chapter_col: Column name for chapter codes.
        heading_col: Column name for heading codes.
        subheading_col: Column name for subheading codes.

    Returns:
        Tuple of (descriptions, chapters, headings, subheadings).
    """
    descriptions = []
    chapters = []
    headings = []
    subheadings = []

    with open(data_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            descriptions.append(row[description_col])
            chapters.append(str(row[chapter_col]).zfill(2))
            headings.append(str(row[heading_col]).zfill(4))
            subheadings.append(str(row[subheading_col]).zfill(6))

    return descriptions, chapters, headings, subheadings


def stratified_split(
    descriptions: List[str],
    chapters: List[str],
    headings: List[str],
    subheadings: List[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple:
    """
    Split data into train/test sets with stratification on chapters.

    Returns:
        Tuple of (train_descriptions, test_descriptions,
                  train_chapters, test_chapters,
                  train_headings, test_headings,
                  train_subheadings, test_subheadings).
    """
    indices = np.arange(len(descriptions))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=chapters,
        random_state=random_state,
    )

    def split_by_idx(data, train_i, test_i):
        return [data[i] for i in train_i], [data[i] for i in test_i]

    train_desc, test_desc = split_by_idx(descriptions, train_idx, test_idx)
    train_ch, test_ch = split_by_idx(chapters, train_idx, test_idx)
    train_hd, test_hd = split_by_idx(headings, train_idx, test_idx)
    train_sh, test_sh = split_by_idx(subheadings, train_idx, test_idx)

    return train_desc, test_desc, train_ch, test_ch, train_hd, test_hd, train_sh, test_sh


def evaluate_model(
    classifier: HSClassifier,
    descriptions: List[str],
    chapters: List[str],
    headings: List[str],
    subheadings: List[str],
) -> Dict[str, float]:
    """
    Evaluate classifier on a test set.

    Returns:
        Dictionary with accuracy metrics for each level.
    """
    correct_chapter = 0
    correct_heading = 0
    correct_subheading = 0
    total = len(descriptions)

    for desc, true_ch, true_hd, true_sh in zip(descriptions, chapters, headings, subheadings):
        result = classifier.predict(desc)
        if result["chapter"]["code"] == true_ch:
            correct_chapter += 1
        if result["heading"]["code"] == true_hd:
            correct_heading += 1
        if result["subheading"]["code"] == true_sh:
            correct_subheading += 1

    return {
        "chapter_accuracy": correct_chapter / total if total > 0 else 0.0,
        "heading_accuracy": correct_heading / total if total > 0 else 0.0,
        "subheading_accuracy": correct_subheading / total if total > 0 else 0.0,
        "total_samples": total,
    }


def cross_validate(
    descriptions: List[str],
    chapters: List[str],
    headings: List[str],
    subheadings: List[str],
    config: Dict[str, Any],
    n_folds: int = 5,
) -> Dict[str, List[float]]:
    """
    Perform stratified k-fold cross-validation.

    Returns:
        Dictionary mapping metric names to lists of per-fold scores.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    results = {"chapter_accuracy": [], "heading_accuracy": [], "subheading_accuracy": []}

    descriptions_arr = np.array(descriptions)
    chapters_arr = np.array(chapters)
    headings_arr = np.array(headings)
    subheadings_arr = np.array(subheadings)

    for fold, (train_idx, val_idx) in enumerate(skf.split(descriptions_arr, chapters_arr)):
        logger.info(f"Training fold {fold + 1}/{n_folds}")

        classifier = _build_classifier(config)
        train_metrics = classifier.train(
            descriptions_arr[train_idx].tolist(),
            chapters_arr[train_idx].tolist(),
            headings_arr[train_idx].tolist(),
            subheadings_arr[train_idx].tolist(),
        )

        val_metrics = evaluate_model(
            classifier,
            descriptions_arr[val_idx].tolist(),
            chapters_arr[val_idx].tolist(),
            headings_arr[val_idx].tolist(),
            subheadings_arr[val_idx].tolist(),
        )

        for key in results:
            results[key].append(val_metrics[key])

    return results


def _build_classifier(config: Dict[str, Any]) -> HSClassifier:
    """Build an HSClassifier from configuration."""
    preprocessor_cfg = config.get("preprocessor", {})
    features_cfg = config.get("features", {})
    model_cfg = config.get("model", {})

    preprocessor = TextPreprocessor(
        language=preprocessor_cfg.get("language", "en"),
        remove_stopwords=preprocessor_cfg.get("remove_stopwords", True),
        expand_abbreviations=preprocessor_cfg.get("expand_abbreviations", True),
        min_token_length=preprocessor_cfg.get("min_token_length", 2),
    )

    feature_extractor = FeatureExtractor(
        max_tfidf_features=features_cfg.get("max_tfidf_features", 10000),
        ngram_range=tuple(features_cfg.get("ngram_range", [1, 2])),
        char_ngram_range=tuple(features_cfg.get("char_ngram_range", [2, 4])),
        max_char_features=features_cfg.get("max_char_features", 5000),
        use_char_ngrams=features_cfg.get("use_char_ngrams", True),
        use_unit_features=features_cfg.get("use_unit_features", True),
        use_keyword_features=features_cfg.get("use_keyword_features", True),
    )

    hierarchy = HSHierarchy()
    chapters_path = config.get("data", {}).get("chapters_path")
    if chapters_path and os.path.exists(chapters_path):
        hierarchy.load_chapters(chapters_path)

    classifier = HSClassifier(
        hierarchy=hierarchy,
        preprocessor=preprocessor,
        feature_extractor=feature_extractor,
        use_lightgbm=model_cfg.get("use_lightgbm", True),
        lgbm_params=model_cfg.get("lgbm_params"),
    )

    return classifier


def train_pipeline(config_path: str, data_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Run the full training pipeline.

    Args:
        config_path: Path to the YAML configuration file.
        data_path: Path to the training CSV file. Overrides config value if given.

    Returns:
        Dictionary with training and evaluation metrics.
    """
    config = load_config(config_path)

    if data_path is None:
        data_path = config.get("data", {}).get("training_data_path", "data/training_data.csv")

    logger.info(f"Loading training data from {data_path}")
    descriptions, chapters, headings, subheadings = load_training_data(
        data_path,
        description_col=config.get("data", {}).get("description_col", "description"),
        chapter_col=config.get("data", {}).get("chapter_col", "chapter"),
        heading_col=config.get("data", {}).get("heading_col", "heading"),
        subheading_col=config.get("data", {}).get("subheading_col", "subheading"),
    )
    logger.info(f"Loaded {len(descriptions)} samples")

    # Split data
    test_size = config.get("training", {}).get("test_size", 0.2)
    (
        train_desc, test_desc,
        train_ch, test_ch,
        train_hd, test_hd,
        train_sh, test_sh,
    ) = stratified_split(
        descriptions, chapters, headings, subheadings,
        test_size=test_size,
    )

    # Build and train
    classifier = _build_classifier(config)
    logger.info("Training classifier...")
    start_time = time.time()
    train_metrics = classifier.train(train_desc, train_ch, train_hd, train_sh)
    train_time = time.time() - start_time
    logger.info(f"Training completed in {train_time:.1f}s")

    # Evaluate
    logger.info("Evaluating on test set...")
    test_metrics = evaluate_model(classifier, test_desc, test_ch, test_hd, test_sh)
    logger.info(f"Test metrics: {test_metrics}")

    # Save model
    model_path = config.get("model", {}).get("save_path", "models/hs_classifier.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    classifier.save(model_path)
    logger.info(f"Model saved to {model_path}")

    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "training_time_seconds": train_time,
        "model_path": model_path,
    }


def main():
    """Command-line entry point for training."""
    parser = argparse.ArgumentParser(description="Train HS Code Classifier")
    parser.add_argument(
        "--config",
        type=str,
        default="config/model_config.yaml",
        help="Path to model configuration YAML file",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to training data CSV file (overrides config)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    results = train_pipeline(args.config, args.data)

    print("\n=== Training Results ===")
    print(f"Train Chapter Accuracy:     {results['train_metrics']['chapter_accuracy']:.4f}")
    print(f"Train Heading Accuracy:     {results['train_metrics']['heading_accuracy']:.4f}")
    print(f"Train Subheading Accuracy:  {results['train_metrics']['subheading_accuracy']:.4f}")
    print(f"\nTest Chapter Accuracy:      {results['test_metrics']['chapter_accuracy']:.4f}")
    print(f"Test Heading Accuracy:      {results['test_metrics']['heading_accuracy']:.4f}")
    print(f"Test Subheading Accuracy:   {results['test_metrics']['subheading_accuracy']:.4f}")
    print(f"\nTraining Time: {results['training_time_seconds']:.1f}s")
    print(f"Model saved to: {results['model_path']}")


if __name__ == "__main__":
    main()
