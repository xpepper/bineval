from bineval.skills import assemble_skill_md, parse_skill_md, skill_metadata

SKILL = """---
name: my-skill
description: Does a thing well.
---

# My Skill

Do the thing. Always cite sources.
"""


def test_parse_splits_frontmatter_and_body():
    fm, body = parse_skill_md(SKILL)
    assert fm.startswith("---") and fm.endswith("---")
    assert "name: my-skill" in fm
    assert body.startswith("# My Skill")
    assert "cite sources" in body


def test_parse_no_frontmatter():
    fm, body = parse_skill_md("# Just a body\nDo stuff.")
    assert fm == ""
    assert body.startswith("# Just a body")


def test_assemble_preserves_frontmatter_verbatim_before_body():
    fm, _ = parse_skill_md(SKILL)
    out = assemble_skill_md(fm, "# My Skill\n\nDo the thing better.")
    assert "name: my-skill" in out
    assert "Do the thing better." in out
    assert out.index("name: my-skill") < out.index("Do the thing better.")


def test_assemble_without_frontmatter():
    out = assemble_skill_md("", "Just instructions.")
    assert out.strip() == "Just instructions."


def test_skill_metadata_extracts_fields():
    fm, _ = parse_skill_md(SKILL)
    meta = skill_metadata(fm)
    assert meta["name"] == "my-skill"
    assert meta["description"] == "Does a thing well."
