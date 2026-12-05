#!/usr/bin/env python3
"""browse: load one page in headless Chromium and print its readable text.

Installed into the chat-jobs-research E2B template as the `browse` command.
JavaScript runs and redirects resolve, so it reads pages that `curl` cannot.

    browse <url> [--out FILE] [--max-chars N]

Prints `title: ...`, `url: ...` (the final URL after redirects), then the text
as markdown, cut to --max-chars. With --out the text goes to FILE and only the
title, the URL and the character count are printed. `readable()` is shared
with `crawl`.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys

GIVE_UP_S = 45
JUNK_TAGS = ["script", "style", "noscript", "svg", "nav", "footer", "form", "iframe"]


def readable(html: str) -> tuple[str, str]:
    """Return (title, text as markdown) for a page, without scripts, menus or images."""
    import html2text
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(JUNK_TAGS):
        tag.decompose()
    converter = html2text.HTML2Text()
    converter.body_width = 0  # no hard wrapping
    converter.ignore_images = True
    converter.ignore_links = True  # links cost characters the model rarely needs
    # A news page's story is usually in <article> or <main>; the rest is menus and links.
    main = soup.find("article") or soup.find("main") or soup.body or soup
    text = converter.handle(str(main))
    return title, re.sub(r"\n{3,}", "\n\n", text).strip()


def load(url: str) -> tuple[str, str, str]:
    """Return (title, final url, text) for one page loaded in headless Chromium."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        # --disable-dev-shm-usage: the sandbox's /dev/shm is small and Chromium crashes without it.
        browser = p.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
        try:
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            try:  # let scripts add their content; a page that never goes quiet is still read
                page.wait_for_load_state("networkidle", timeout=8_000)
            except PlaywrightTimeout:
                pass
            title, text = readable(page.content())
            return title or page.title(), page.url, text
        finally:
            browser.close()


def give_up(signum, frame):
    # Exit at once: unwinding through Playwright's event loop can hang on a stuck page.
    print(f"browse: TimeoutError: gave up after {GIVE_UP_S} seconds", file=sys.stderr, flush=True)
    os._exit(1)


def main() -> int:
    parser = argparse.ArgumentParser(prog="browse", description="Load one page in headless Chromium and print its text.")
    parser.add_argument("url")
    parser.add_argument("--out", metavar="FILE", help="write the text to FILE instead of printing it")
    parser.add_argument("--max-chars", type=int, default=6000, metavar="N", help="cut the text to N characters (default 6000)")
    args = parser.parse_args()

    signal.signal(signal.SIGALRM, give_up)
    signal.alarm(GIVE_UP_S)
    try:
        title, final_url, text = load(args.url)
        signal.alarm(0)
        text = text[: args.max_chars]
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w") as f:
                f.write(text + "\n")
    except Exception as e:  # one line on stderr, never a traceback
        first = (str(e).strip().splitlines() or [""])[0]
        print(f"browse: {type(e).__name__}: {first}", file=sys.stderr)
        return 1

    print(f"title: {title}")
    print(f"url: {final_url}")
    if args.out:
        print(f"chars: {len(text)} (written to {args.out})")
    else:
        print()
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
