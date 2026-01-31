"""Readwise API client wrapper."""

from typing import Any, Iterator

import httpx

from .models import Book, ExportPage, Highlight, Tag


class ReadwiseAPIError(Exception):
    """Raised when the Readwise API returns an error."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class ReadwiseClient:
    """Client for interacting with the Readwise API."""

    BASE_URL = "https://readwise.io/api/v2"

    def __init__(self, token: str):
        self.token = token
        self.client = httpx.Client(
            headers={"Authorization": f"Token {token}"},
            timeout=30.0,
        )

    def close(self) -> None:
        """Close the HTTP client."""
        self.client.close()

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Make an API request."""
        url = f"{self.BASE_URL}{path}"
        response = self.client.request(method, url, params=params, json=json)

        if response.status_code == 401:
            raise ReadwiseAPIError("Invalid API token", 401)
        if response.status_code == 429:
            raise ReadwiseAPIError("Rate limited. Please wait and try again.", 429)
        if response.status_code >= 400:
            raise ReadwiseAPIError(
                f"API error: {response.text}", response.status_code
            )

        if response.status_code == 204:
            return {}
        return response.json()

    def check_auth(self) -> dict[str, Any]:
        """Verify the API token is valid. Returns empty dict on success (204)."""
        url = f"{self.BASE_URL}/auth/"
        response = self.client.get(url)
        if response.status_code == 204:
            return {}  # Success - token is valid
        if response.status_code == 401:
            raise ReadwiseAPIError("Invalid API token", 401)
        if response.status_code >= 400:
            raise ReadwiseAPIError(f"API error: {response.text}", response.status_code)
        return response.json() if response.content else {}

    def export_highlights(
        self,
        updated_after: str | None = None,
        page_cursor: str | int | None = None,
    ) -> Iterator[ExportPage]:
        """Paginated export of highlights with cursor support.

        Args:
            updated_after: ISO8601 timestamp to filter highlights updated after
            page_cursor: Cursor for pagination resumption

        Yields:
            ExportPage objects containing books and their highlights
        """
        params: dict[str, str] = {}
        if updated_after:
            params["updatedAfter"] = updated_after
        if page_cursor:
            params["pageCursor"] = page_cursor

        while True:
            resp = self._request("GET", "/export/", params=params)

            # Parse response into ExportPage
            results = []
            for book_data in resp.get("results", []):
                highlights = []
                for h in book_data.get("highlights", []):
                    tags = [Tag(name=t["name"]) for t in h.get("tags", [])]
                    highlights.append(
                        Highlight(
                            id=h["id"],
                            text=h.get("text", ""),
                            note=h.get("note"),
                            location=h.get("location"),
                            location_type=h.get("location_type"),
                            color=h.get("color"),
                            highlighted_at=h.get("highlighted_at"),
                            url=h.get("url"),
                            updated=h.get("updated"),
                            tags=tags,
                        )
                    )

                results.append(
                    Book(
                        id=book_data.get("user_book_id") or book_data.get("id"),
                        title=book_data.get("title", "Unknown"),
                        author=book_data.get("author"),
                        category=book_data.get("category"),
                        source=book_data.get("source"),
                        source_url=book_data.get("source_url"),
                        cover_image_url=book_data.get("cover_image_url"),
                        num_highlights=book_data.get("num_highlights") or len(highlights),
                        last_highlight_at=book_data.get("last_highlight_at"),
                        updated=book_data.get("updated"),
                        highlights=highlights,
                    )
                )

            page = ExportPage(
                count=resp.get("count", 0),
                nextPageCursor=resp.get("nextPageCursor"),
                results=results,
            )
            yield page

            if page.next_page_cursor is None:
                break
            params = {"pageCursor": page.next_page_cursor}

    def get_highlight(self, highlight_id: int) -> Highlight:
        """Get a single highlight by ID."""
        resp = self._request("GET", f"/highlights/{highlight_id}/")
        tags = [Tag(name=t["name"]) for t in resp.get("tags", [])]
        return Highlight(
            id=resp["id"],
            text=resp.get("text", ""),
            note=resp.get("note"),
            location=resp.get("location"),
            location_type=resp.get("location_type"),
            color=resp.get("color"),
            highlighted_at=resp.get("highlighted_at"),
            url=resp.get("url"),
            updated=resp.get("updated"),
            tags=tags,
            book_id=resp.get("book_id"),
        )

    def update_highlight(
        self, highlight_id: int, updates: dict[str, Any]
    ) -> Highlight:
        """Update a highlight on Readwise.

        Args:
            highlight_id: The highlight ID to update
            updates: Dict of fields to update (text, note, etc.)

        Returns:
            Updated Highlight object
        """
        resp = self._request("PATCH", f"/highlights/{highlight_id}/", json=updates)
        tags = [Tag(name=t["name"]) for t in resp.get("tags", [])]
        return Highlight(
            id=resp["id"],
            text=resp.get("text", ""),
            note=resp.get("note"),
            location=resp.get("location"),
            location_type=resp.get("location_type"),
            color=resp.get("color"),
            highlighted_at=resp.get("highlighted_at"),
            url=resp.get("url"),
            updated=resp.get("updated"),
            tags=tags,
            book_id=resp.get("book_id"),
        )

    def create_highlights(self, highlights: list[dict[str, Any]]) -> list[dict]:
        """Create new highlights on Readwise.

        Args:
            highlights: List of highlight data dicts with required fields:
                - text: The highlight text
                - title: Book/article title
                Optional:
                - author, source_url, source_type, category, note, location, etc.

        Returns:
            List of created highlight responses
        """
        resp = self._request("POST", "/highlights/", json={"highlights": highlights})
        return resp if isinstance(resp, list) else resp.get("results", [resp])

    def delete_highlight(self, highlight_id: int) -> None:
        """Delete a highlight from Readwise."""
        self._request("DELETE", f"/highlights/{highlight_id}/")

    def get_books(
        self,
        category: str | None = None,
        source: str | None = None,
        page_size: int = 100,
    ) -> Iterator[list[Book]]:
        """Get books/sources with pagination.

        Args:
            category: Filter by category (books, articles, tweets, podcasts)
            source: Filter by source (kindle, instapaper, etc.)
            page_size: Number of results per page

        Yields:
            Lists of Book objects
        """
        params: dict[str, Any] = {"page_size": page_size}
        if category:
            params["category"] = category
        if source:
            params["source"] = source

        page = 1
        while True:
            params["page"] = page
            resp = self._request("GET", "/books/", params=params)

            books = []
            for book_data in resp.get("results", []):
                books.append(
                    Book(
                        id=book_data["id"],
                        title=book_data.get("title", "Unknown"),
                        author=book_data.get("author"),
                        category=book_data.get("category"),
                        source=book_data.get("source"),
                        source_url=book_data.get("source_url"),
                        cover_image_url=book_data.get("cover_image_url"),
                        num_highlights=book_data.get("num_highlights"),
                        last_highlight_at=book_data.get("last_highlight_at"),
                        updated=book_data.get("updated"),
                    )
                )

            if books:
                yield books

            if resp.get("next") is None:
                break
            page += 1
