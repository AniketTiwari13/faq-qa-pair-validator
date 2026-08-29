"""Text cleaning utilities for FAQ Question and Answer strings."""

import html
import re
import unicodedata
from typing import Optional


class TextCleaner:
    """Provides modular, robust text cleaning pipelines for FAQ data."""

    # Regex patterns compiled for performance
    HTML_PATTERN = re.compile(r"<[^>]+>")
    URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
    WHITESPACE_PATTERN = re.compile(r"\s+")
    NON_PRINTABLE_PATTERN = re.compile(r"[\x00-\x1f\x7f-\x9f]")

    def __init__(
        self,
        remove_html: bool = True,
        remove_urls: bool = False,
        normalize_whitespace: bool = True,
        strip_accents: bool = True,
    ):
        self.remove_html = remove_html
        self.remove_urls = remove_urls
        self.normalize_whitespace = normalize_whitespace
        self.strip_accents = strip_accents

    def clean(self, text: Optional[str]) -> str:
        """Executes full cleaning pipeline on input text.

        Args:
            text: Raw input string.

        Returns:
            Cleaned, normalized string.
        """
        if not text:
            return ""

        # Unescape HTML entities (e.g. &amp; -> &, &quot; -> ")
        cleaned = html.unescape(text)

        # Remove HTML tags if present
        if self.remove_html:
            cleaned = self.HTML_PATTERN.sub(" ", cleaned)

        # Remove URLs if configured
        if self.remove_urls:
            cleaned = self.URL_PATTERN.sub(" ", cleaned)

        # Remove non-printable control characters
        cleaned = self.NON_PRINTABLE_PATTERN.sub(" ", cleaned)

        # Strip accents / normalize unicode (NFD decomposition -> NFC)
        if self.strip_accents:
            cleaned = "".join(
                c for c in unicodedata.normalize("NFD", cleaned)
                if unicodedata.category(c) != "Mn"
            )

        # Collapse repeated spaces/tabs/newlines into a single space
        if self.normalize_whitespace:
            cleaned = self.WHITESPACE_PATTERN.sub(" ", cleaned).strip()

        return cleaned
