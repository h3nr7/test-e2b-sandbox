"""The E2B template research sandboxes start from: Crawlee, headless Chromium, `browse` and `crawl`.

Built once into the user's E2B account with the template builder in the e2b
SDK, so a job does not spend a minute installing tools.

    uv run sandbox_template.py           # build (or rebuild) the template
    uv run sandbox_template.py --check   # start a sandbox from it and test the tools
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from e2b import CommandExitException, Sandbox, Template

from agent import load_settings

TEMPLATE_NAME = os.environ.get("E2B_TEMPLATE", "chat-jobs-research")
CPU_COUNT = 2
MEMORY_MB = 2048  # Chromium needs more than the default sandbox's memory
CRAWLEE_VERSION = "1.11.5"
TOOLS_DIR = "/opt/chat-jobs-tools"  # browse.py and crawl.py; /usr/local/bin links to them
HERE = Path(__file__).resolve().parent


def template():
    return (
        Template(file_context_path=HERE)
        .from_base_image()
        .pip_install([f"crawlee[beautifulsoup,playwright]=={CRAWLEE_VERSION}", "lxml", "html2text", "feedparser"])
        # System libraries need root; the browser itself goes into the default
        # user's ~/.cache/ms-playwright, which is where Playwright looks at run time.
        .run_cmd("playwright install-deps chromium", user="root")
        .run_cmd("playwright install chromium", user="user")
        .copy(["sandbox_tools/browse.py", "sandbox_tools/crawl.py"], f"{TOOLS_DIR}/", mode=0o755)
        # Symlinks keep the scripts side by side, so crawl.py can import from browse.py.
        .run_cmd(
            [f"ln -sf {TOOLS_DIR}/browse.py /usr/local/bin/browse", f"ln -sf {TOOLS_DIR}/crawl.py /usr/local/bin/crawl"],
            user="root",
        )
    )


def show_log(entry) -> None:
    if entry.level != "debug" and "■" not in entry.message:  # skip download progress bars
        print(f"[build] {entry.message}", flush=True)


def build() -> str:
    """Build or rebuild the template (unchanged layers come from E2B's cache); return its name."""
    settings = load_settings()
    info = Template.build(
        template(),
        TEMPLATE_NAME,
        cpu_count=CPU_COUNT,
        memory_mb=MEMORY_MB,
        on_build_logs=show_log,
        api_key=settings.e2b_api_key,
    )
    print(f"[build] template {info.name} (id {info.template_id})")
    return info.name


# Each check: a label, a command, and text its output must contain.
CHECKS = [
    ("python packages", 'python3 -c "import crawlee, playwright, bs4, lxml, html2text, feedparser" && echo ok', "ok"),
    ("browse", "browse https://example.com", "title: Example Domain"),
    ("crawl", "crawl https://example.com --out /tmp/check-pages && cat /tmp/check-pages/*.md", "URL: https://example.com"),
]


def check() -> bool:
    """Start a sandbox from the template, run the checks, kill it. True if all pass."""
    settings = load_settings()
    started = time.monotonic()
    sandbox = Sandbox.create(template=TEMPLATE_NAME, timeout=300, api_key=settings.e2b_api_key)
    print(f"[check] sandbox {sandbox.sandbox_id} created in {time.monotonic() - started:.1f}s")
    passed = True
    try:
        for label, command, expected in CHECKS:
            try:
                result = sandbox.commands.run(command, timeout=90)
                code, output = result.exit_code, result.stdout + result.stderr
            except CommandExitException as e:
                code, output = e.exit_code, (e.stdout or "") + (e.stderr or "")
            ok = code == 0 and expected in output
            passed &= ok
            print(f"[check] {label}: {'pass' if ok else 'FAIL'} (exit {code})")
            if not ok:
                print(output[-2000:])
    finally:
        sandbox.kill()
        print(f"[check] sandbox {sandbox.sandbox_id} killed")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Build or check the {TEMPLATE_NAME} E2B template")
    parser.add_argument("--check", action="store_true", help="start a sandbox from the template and test the tools")
    args = parser.parse_args()
    if args.check:
        return 0 if check() else 1
    print(build())
    return 0


if __name__ == "__main__":
    sys.exit(main())
