"""
HS code hierarchy management.

Manages the chapter -> heading -> subheading tree structure,
valid code lookups, and parent-child relationships.
"""

import json
import os
from typing import Any, Dict, List, Optional, Set, Tuple


class HSHierarchy:
    """
    Manages the Harmonized System code hierarchy.

    The HS system follows a tree structure:
      - Chapter (2-digit): e.g., '01'
      - Heading (4-digit): e.g., '0101'
      - Subheading (6-digit): e.g., '010121'

    A heading always belongs to a chapter, and a subheading always
    belongs to a heading.
    """

    def __init__(self, chapters_path: Optional[str] = None):
        """
        Initialize the HS hierarchy.

        Args:
            chapters_path: Path to the HS chapters JSON file. If None,
                uses the default data/hs_chapters.json.
        """
        self._chapters: Dict[str, str] = {}
        self._headings: Dict[str, str] = {}
        self._subheadings: Dict[str, str] = {}

        # Parent-child mappings
        self._chapter_headings: Dict[str, List[str]] = {}
        self._heading_subheadings: Dict[str, List[str]] = {}

        if chapters_path:
            self.load_chapters(chapters_path)

    def load_chapters(self, path: str) -> None:
        """Load chapter codes and descriptions from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._chapters = {}
        if isinstance(data, list):
            for entry in data:
                code = str(entry["code"]).zfill(2)
                self._chapters[code] = entry["description"]
        elif isinstance(data, dict):
            for code, desc in data.items():
                self._chapters[str(code).zfill(2)] = desc

    def add_chapter(self, code: str, description: str) -> None:
        """Add or update a chapter (2-digit code)."""
        code = str(code).zfill(2)
        self._chapters[code] = description
        if code not in self._chapter_headings:
            self._chapter_headings[code] = []

    def add_heading(self, code: str, description: str) -> None:
        """Add or update a heading (4-digit code)."""
        code = str(code).zfill(4)
        chapter = code[:2]
        self._headings[code] = description
        if chapter not in self._chapter_headings:
            self._chapter_headings[chapter] = []
        if code not in self._chapter_headings[chapter]:
            self._chapter_headings[chapter].append(code)
        if code not in self._heading_subheadings:
            self._heading_subheadings[code] = []

    def add_subheading(self, code: str, description: str) -> None:
        """Add or update a subheading (6-digit code)."""
        code = str(code).zfill(6)
        heading = code[:4]
        self._subheadings[code] = description
        if heading not in self._heading_subheadings:
            self._heading_subheadings[heading] = []
        if code not in self._heading_subheadings[heading]:
            self._heading_subheadings[heading].append(code)

    def get_chapter(self, code: str) -> Optional[str]:
        """Get chapter description by 2-digit code."""
        return self._chapters.get(str(code).zfill(2))

    def get_heading(self, code: str) -> Optional[str]:
        """Get heading description by 4-digit code."""
        return self._headings.get(str(code).zfill(4))

    def get_subheading(self, code: str) -> Optional[str]:
        """Get subheading description by 6-digit code."""
        return self._subheadings.get(str(code).zfill(6))

    def get_parent_chapter(self, code: str) -> Optional[str]:
        """
        Get the parent chapter for a heading or subheading code.

        Args:
            code: A 4-digit heading or 6-digit subheading code.

        Returns:
            The 2-digit chapter code, or None if invalid.
        """
        code = str(code).strip()
        if len(code) >= 4:
            chapter = code[:2]
            if chapter in self._chapters:
                return chapter
        return None

    def get_parent_heading(self, code: str) -> Optional[str]:
        """
        Get the parent heading for a subheading code.

        Args:
            code: A 6-digit subheading code.

        Returns:
            The 4-digit heading code, or None if invalid.
        """
        code = str(code).strip()
        if len(code) >= 6:
            heading = code[:4]
            if heading in self._headings:
                return heading
        return None

    def get_headings_for_chapter(self, chapter_code: str) -> List[str]:
        """Get all heading codes under a chapter."""
        chapter_code = str(chapter_code).zfill(2)
        return list(self._chapter_headings.get(chapter_code, []))

    def get_subheadings_for_heading(self, heading_code: str) -> List[str]:
        """Get all subheading codes under a heading."""
        heading_code = str(heading_code).zfill(4)
        return list(self._heading_subheadings.get(heading_code, []))

    def is_valid_chapter(self, code: str) -> bool:
        """Check if a 2-digit code is a valid chapter."""
        return str(code).zfill(2) in self._chapters

    def is_valid_heading(self, code: str) -> bool:
        """Check if a 4-digit code is a valid heading."""
        return str(code).zfill(4) in self._headings

    def is_valid_subheading(self, code: str) -> bool:
        """Check if a 6-digit code is a valid subheading."""
        return str(code).zfill(6) in self._subheadings

    def is_valid_code(self, code: str) -> bool:
        """Check if a code is valid at any level."""
        code = str(code).strip()
        if len(code) == 2:
            return self.is_valid_chapter(code)
        elif len(code) == 4:
            return self.is_valid_heading(code)
        elif len(code) == 6:
            return self.is_valid_subheading(code)
        return False

    def is_consistent(self, chapter: str, heading: str, subheading: str) -> bool:
        """
        Check if a chapter-heading-subheading combination is consistent.

        A consistent combination means the heading belongs to the chapter,
        and the subheading belongs to the heading.
        """
        chapter = str(chapter).zfill(2)
        heading = str(heading).zfill(4)
        subheading = str(subheading).zfill(6)

        return heading[:2] == chapter and subheading[:4] == heading

    def get_all_chapters(self) -> Dict[str, str]:
        """Get all chapter codes and descriptions."""
        return dict(self._chapters)

    def get_all_headings(self) -> Dict[str, str]:
        """Get all heading codes and descriptions."""
        return dict(self._headings)

    def get_all_subheadings(self) -> Dict[str, str]:
        """Get all subheading codes and descriptions."""
        return dict(self._subheadings)

    @property
    def num_chapters(self) -> int:
        """Number of loaded chapters."""
        return len(self._chapters)

    @property
    def num_headings(self) -> int:
        """Number of loaded headings."""
        return len(self._headings)

    @property
    def num_subheadings(self) -> int:
        """Number of loaded subheadings."""
        return len(self._subheadings)

    def get_full_path(self, code: str) -> List[Tuple[str, Optional[str]]]:
        """
        Get the full hierarchy path for a code.

        Args:
            code: An HS code at any level.

        Returns:
            List of (code, description) tuples from chapter down to the
            provided code level.
        """
        code = str(code).strip()
        path = []

        if len(code) >= 2:
            chapter = code[:2]
            path.append((chapter, self._chapters.get(chapter)))

        if len(code) >= 4:
            heading = code[:4]
            path.append((heading, self._headings.get(heading)))

        if len(code) >= 6:
            subheading = code[:6]
            path.append((subheading, self._subheadings.get(subheading)))

        return path

    def search_chapters(self, query: str) -> List[Tuple[str, str]]:
        """
        Search chapters by description keyword.

        Args:
            query: Search term.

        Returns:
            List of (code, description) tuples matching the query.
        """
        query_lower = query.lower()
        return [
            (code, desc)
            for code, desc in sorted(self._chapters.items())
            if query_lower in desc.lower()
        ]
