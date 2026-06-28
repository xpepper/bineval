"""Helpers for treating a SKILL.md as a generation prompt for self-improvement (§3.4).

A SKILL.md is YAML frontmatter (name, description, ...) followed by a markdown body of
instructions. We optimize only the *body* and preserve the frontmatter verbatim, since the
frontmatter `description` drives skill triggering and is out of scope for output improvement.
"""

from __future__ import annotations

import re

_FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\n", re.DOTALL)


def parse_skill_md(text: str) -> tuple[str, str]:
    """Split a SKILL.md into (frontmatter_block, body).

    ``frontmatter_block`` includes the surrounding ``---`` lines and is returned verbatim
    (empty string if there is no frontmatter). ``body`` is the remaining instructions.
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return "", text.lstrip("\n")
    frontmatter = match.group(0).rstrip("\n")
    body = text[match.end():].lstrip("\n")
    return frontmatter, body


def assemble_skill_md(frontmatter_block: str, body: str) -> str:
    """Reassemble a SKILL.md, frontmatter verbatim, then a blank line, then the body."""
    body = body.strip() + "\n"
    if not frontmatter_block:
        return body
    return frontmatter_block.rstrip("\n") + "\n\n" + body


def skill_metadata(frontmatter_block: str) -> dict[str, str]:
    """Extract simple top-level ``key: value`` pairs (e.g. name, description) from frontmatter."""
    meta: dict[str, str] = {}
    for line in frontmatter_block.splitlines():
        m = re.match(r"^([A-Za-z0-9_-]+):\s*(.+?)\s*$", line)
        if m:
            meta[m.group(1)] = m.group(2)
    return meta
