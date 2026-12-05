#!/usr/bin/env python3
"""crawl: fetch a few pages with Crawlee and save each as a markdown file.

Installed into the chat-jobs-research E2B template as the `crawl` command.

    crawl <url> [<url> ...] [--out DIR] [--max-pages N] [--follow] [--browser]

Each page is saved as <DIR>/<NN>-<slug>.md holding its title, URL and readable
text. One line is printed per page: file, HTTP status, characters, title. A
page that fails is listed with its error. The exit code is non-zero only if
every page failed. The crawl respects robots.txt and never visits more than 20
pages. Crawlee keeps its queue in memory, so nothing is left in the working
folder, and its logs are silenced so the output fits in a model's context.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
from datetime import timedelta
from pathlib import Path

from browse import readable  # browse.py sits next to this file in the template

HARD_MAX_PAGES = 20


def slug(text: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", text.lower()))[:50].strip("-") or "page"


async def crawl(urls: list[str], out: Path, max_pages: int, follow: bool, browser: bool) -> tuple[list[str], int]:
    """Run the crawl; return the index lines and how many pages were saved."""
    from crawlee.storage_clients import MemoryStorageClient

    options = dict(
        storage_client=MemoryStorageClient(),  # no ./storage folder
        max_requests_per_crawl=max_pages,
        respect_robots_txt_file=True,
        configure_logging=False,
        max_request_retries=1,
        request_handler_timeout=timedelta(seconds=30),
    )
    if browser:
        from crawlee.crawlers import PlaywrightCrawler

        crawler = PlaywrightCrawler(headless=True, browser_launch_options={"args": ["--disable-dev-shm-usage"]}, **options)
    else:
        from crawlee.crawlers import BeautifulSoupCrawler

        crawler = BeautifulSoupCrawler(**options)

    saved: list[str] = []
    failed: list[str] = []

    @crawler.router.default_handler
    async def handle(context) -> None:
        # Crawlee's own cap can overshoot by the requests already in flight; this one cannot.
        if len(saved) >= max_pages:
            return
        if browser:
            html, status = await context.page.content(), context.response.status
        else:
            html, status = str(context.soup), context.http_response.status_code
        title, text = readable(html)
        url = context.request.loaded_url or context.request.url
        path = out / f"{len(saved) + 1:02d}-{slug(title or url)}.md"
        path.write_text(f"# {title or url}\n\nURL: {url}\n\n{text}\n")
        saved.append(f"{path}  {status}  {len(text)} chars  {title}")
        if follow:
            await context.enqueue_links(strategy="same-hostname")

    @crawler.failed_request_handler
    async def on_failed(context, error: Exception) -> None:
        first = (str(error).strip().splitlines() or [""])[0][:200]
        failed.append(f"-  failed  {context.request.url}  {type(error).__name__}: {first}")

    @crawler.on_skipped_request
    async def on_skipped(url: str, reason: str) -> None:
        failed.append(f"-  skipped  {url}  disallowed by {reason}")

    await crawler.run(urls)
    return saved + failed, len(saved)


def main() -> int:
    parser = argparse.ArgumentParser(prog="crawl", description="Fetch pages with Crawlee and save each as markdown.")
    parser.add_argument("urls", nargs="+", metavar="url")
    parser.add_argument("--out", default="pages", metavar="DIR", help="folder for the .md files (default ./pages)")
    parser.add_argument("--max-pages", type=int, default=5, metavar="N", help=f"stop after N pages (default 5, at most {HARD_MAX_PAGES})")
    parser.add_argument("--follow", action="store_true", help="also visit links on the same site as each page")
    parser.add_argument("--browser", action="store_true", help="render pages in headless Chromium (for JavaScript)")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)  # Crawlee logs progress and statistics; keep the output to the index
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    max_pages = max(1, min(args.max_pages, HARD_MAX_PAGES))
    try:
        lines, saved = asyncio.run(crawl(args.urls, out, max_pages, args.follow, args.browser))
    except Exception as e:  # one line on stderr, never a traceback
        print(f"crawl: {type(e).__name__}: {(str(e).strip().splitlines() or [''])[0]}", file=sys.stderr)
        return 1
    print("\n".join(lines) if lines else "crawl: no pages fetched")
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
