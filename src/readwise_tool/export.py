"""Markdown export functionality for Readwise highlights."""

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .db import Database
from .models import Book, Highlight

DEFAULT_BOOK_TEMPLATE = """# {{ book.title }}

{% if book.author %}**Author:** {{ book.author }}
{% endif %}{% if book.category %}**Category:** {{ book.category }}
{% endif %}{% if book.source %}**Source:** {{ book.source }}
{% endif %}{% if book.source_url %}**URL:** {{ book.source_url }}
{% endif %}
---

{% for highlight in highlights %}
## Highlight #{{ loop.index }}

> {{ highlight.text | replace('\\n', '\\n> ') }}

{% if highlight.note %}**Note:** {{ highlight.note }}

{% endif %}{% if highlight.tags %}**Tags:** {% for tag in highlight.tags %}#{{ tag.name }} {% endfor %}

{% endif %}<small>{% if highlight.location %}Location: {{ highlight.location }} | {% endif %}{% if highlight.highlighted_at %}Highlighted: {{ highlight.highlighted_at.strftime('%Y-%m-%d') }}{% endif %}</small>

---

{% endfor %}
"""

DEFAULT_CATEGORY_INDEX_TEMPLATE = """# {{ category | title }}

{% for book in books %}
- [{{ book.title }}]({{ book.filename }}){% if book.author %} by {{ book.author }}{% endif %} ({{ book.num_highlights }} highlights)
{% endfor %}
"""


def sanitize_filename(name: str) -> str:
    """Convert a string to a safe filename."""
    # Replace problematic characters
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    # Replace multiple spaces/underscores with single underscore
    name = re.sub(r"[\s_]+", "_", name)
    # Remove leading/trailing underscores and spaces
    name = name.strip("_ ")
    # Truncate to reasonable length
    if len(name) > 100:
        name = name[:100]
    return name or "untitled"


def export_to_markdown(
    db: Database,
    output_dir: str | Path,
    by_category: bool = False,
    since: datetime | None = None,
    template_path: str | None = None,
) -> dict[str, Any]:
    """
    Export highlights to markdown files.

    Args:
        db: Database instance
        output_dir: Directory to write markdown files
        by_category: If True, organize files by category folders
        since: Only export highlights since this date
        template_path: Path to custom Jinja2 template file

    Returns:
        Dict with export statistics
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Set up Jinja2 environment
    if template_path:
        template_dir = Path(template_path).parent
        template_name = Path(template_path).name
        env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=select_autoescape(["html", "xml"]),
        )
        template = env.get_template(template_name)
    else:
        env = Environment(autoescape=False)
        template = env.from_string(DEFAULT_BOOK_TEMPLATE)

    books = db.get_books()
    stats = {
        "books_exported": 0,
        "highlights_exported": 0,
        "files_created": [],
    }

    # Track books by category for index generation
    books_by_category: dict[str, list[dict]] = {}

    for book in books:
        highlights = db.get_highlights_for_book(book.id)

        # Filter by date if specified
        if since:
            highlights = [
                h for h in highlights if h.highlighted_at and h.highlighted_at >= since
            ]

        if not highlights:
            continue

        # Determine output path
        filename = f"{sanitize_filename(book.title)}.md"

        if by_category:
            category = book.category or "uncategorized"
            category_dir = output_path / sanitize_filename(category)
            category_dir.mkdir(exist_ok=True)
            file_path = category_dir / filename

            # Track for category index
            if category not in books_by_category:
                books_by_category[category] = []
            books_by_category[category].append(
                {
                    "title": book.title,
                    "author": book.author,
                    "filename": filename,
                    "num_highlights": len(highlights),
                }
            )
        else:
            file_path = output_path / filename

        # Render template
        content = template.render(book=book, highlights=highlights)

        # Write file
        file_path.write_text(content, encoding="utf-8")

        stats["books_exported"] += 1
        stats["highlights_exported"] += len(highlights)
        stats["files_created"].append(str(file_path))

    # Generate category index files if organizing by category
    if by_category:
        index_template = env.from_string(DEFAULT_CATEGORY_INDEX_TEMPLATE)
        for category, category_books in books_by_category.items():
            category_dir = output_path / sanitize_filename(category)
            index_path = category_dir / "_index.md"

            content = index_template.render(category=category, books=category_books)
            index_path.write_text(content, encoding="utf-8")
            stats["files_created"].append(str(index_path))

    return stats


def export_single_highlight(highlight: Highlight, book: Book | None = None) -> str:
    """Export a single highlight to markdown format."""
    lines = []

    if book:
        lines.append(f"# {book.title}")
        if book.author:
            lines.append(f"**Author:** {book.author}")
        lines.append("")

    lines.append(f"> {highlight.text}")
    lines.append("")

    if highlight.note:
        lines.append(f"**Note:** {highlight.note}")
        lines.append("")

    if highlight.tags:
        tag_str = " ".join(f"#{tag.name}" for tag in highlight.tags)
        lines.append(f"**Tags:** {tag_str}")
        lines.append("")

    metadata = []
    if highlight.location:
        metadata.append(f"Location: {highlight.location}")
    if highlight.highlighted_at:
        metadata.append(f"Highlighted: {highlight.highlighted_at.strftime('%Y-%m-%d')}")
    if metadata:
        lines.append(f"<small>{' | '.join(metadata)}</small>")

    return "\n".join(lines)
