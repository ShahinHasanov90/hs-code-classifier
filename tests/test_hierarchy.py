"""Tests for the HSHierarchy."""

import json
import os
import tempfile

import pytest

from classifier.hierarchy import HSHierarchy


@pytest.fixture
def hierarchy():
    """Create a hierarchy with sample data."""
    h = HSHierarchy()
    h.add_chapter("01", "Live animals")
    h.add_chapter("03", "Fish and crustaceans")
    h.add_chapter("61", "Articles of apparel, knitted")

    h.add_heading("0101", "Live horses, asses, mules")
    h.add_heading("0301", "Live fish")
    h.add_heading("0304", "Fish fillets and other fish meat")
    h.add_heading("6109", "T-shirts, singlets and other vests, knitted")

    h.add_subheading("010121", "Pure-bred breeding horses")
    h.add_subheading("030414", "Frozen fillets of salmon")
    h.add_subheading("610910", "T-shirts of cotton, knitted")
    return h


class TestHSHierarchy:
    """Tests for HSHierarchy."""

    def test_add_and_get_chapter(self, hierarchy):
        """Test adding and retrieving chapters."""
        assert hierarchy.get_chapter("01") == "Live animals"
        assert hierarchy.get_chapter("03") == "Fish and crustaceans"

    def test_get_nonexistent_chapter(self, hierarchy):
        """Test that nonexistent chapter returns None."""
        assert hierarchy.get_chapter("99") is None

    def test_add_and_get_heading(self, hierarchy):
        """Test adding and retrieving headings."""
        assert hierarchy.get_heading("0304") == "Fish fillets and other fish meat"

    def test_add_and_get_subheading(self, hierarchy):
        """Test adding and retrieving subheadings."""
        assert hierarchy.get_subheading("030414") == "Frozen fillets of salmon"

    def test_parent_chapter(self, hierarchy):
        """Test getting parent chapter from heading."""
        assert hierarchy.get_parent_chapter("0304") == "03"
        assert hierarchy.get_parent_chapter("6109") == "61"

    def test_parent_heading(self, hierarchy):
        """Test getting parent heading from subheading."""
        assert hierarchy.get_parent_heading("030414") == "0304"

    def test_headings_for_chapter(self, hierarchy):
        """Test retrieving headings under a chapter."""
        headings = hierarchy.get_headings_for_chapter("03")
        assert "0301" in headings
        assert "0304" in headings

    def test_subheadings_for_heading(self, hierarchy):
        """Test retrieving subheadings under a heading."""
        subs = hierarchy.get_subheadings_for_heading("0304")
        assert "030414" in subs

    def test_is_valid_chapter(self, hierarchy):
        """Test chapter validity check."""
        assert hierarchy.is_valid_chapter("01") is True
        assert hierarchy.is_valid_chapter("99") is False

    def test_is_valid_heading(self, hierarchy):
        """Test heading validity check."""
        assert hierarchy.is_valid_heading("0304") is True
        assert hierarchy.is_valid_heading("9999") is False

    def test_is_valid_subheading(self, hierarchy):
        """Test subheading validity check."""
        assert hierarchy.is_valid_subheading("030414") is True
        assert hierarchy.is_valid_subheading("999999") is False

    def test_is_consistent(self, hierarchy):
        """Test hierarchy consistency check."""
        assert hierarchy.is_consistent("03", "0304", "030414") is True
        assert hierarchy.is_consistent("01", "0304", "030414") is False
        assert hierarchy.is_consistent("03", "0304", "610910") is False

    def test_get_full_path(self, hierarchy):
        """Test getting full hierarchy path."""
        path = hierarchy.get_full_path("030414")
        assert len(path) == 3
        assert path[0][0] == "03"
        assert path[1][0] == "0304"
        assert path[2][0] == "030414"

    def test_load_chapters_from_json(self):
        """Test loading chapters from a JSON file."""
        chapters_data = [
            {"code": "01", "description": "Live animals"},
            {"code": "02", "description": "Meat and edible meat offal"},
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(chapters_data, f)
            f.flush()
            temp_path = f.name

        try:
            h = HSHierarchy(chapters_path=temp_path)
            assert h.get_chapter("01") == "Live animals"
            assert h.get_chapter("02") == "Meat and edible meat offal"
            assert h.num_chapters == 2
        finally:
            os.unlink(temp_path)

    def test_search_chapters(self, hierarchy):
        """Test searching chapters by description."""
        results = hierarchy.search_chapters("fish")
        assert any(code == "03" for code, _ in results)

    def test_num_properties(self, hierarchy):
        """Test count properties."""
        assert hierarchy.num_chapters == 3
        assert hierarchy.num_headings == 4
        assert hierarchy.num_subheadings == 3
