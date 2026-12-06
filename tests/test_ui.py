"""Tests for the page's helpers: list levels, tables, citation buttons, notes and examples."""

import re

from sfcode.ui import app
from sfcode.ui.app import (
    answer_markdown,
    list_levels,
    notes_html,
    shown_presets,
    text_html,
)


def test_text_html_nests_sub_items_and_draws_tables():
    text = "Do this:\n1. First\n2. Second\na. Part a\nb. Part b\nItem | Cost\nRamp | $500"
    html = text_html(text)
    # (indent in em, marker) of each list item
    assert re.findall(r'margin-left: ([\d.]+)em"><span class="m">([^<]+)<', html) == [
        ("0.0", "1."),
        ("0.0", "2."),
        ("1.8", "a."),
        ("1.8", "b."),
    ]
    assert "<td>Ramp</td><td>$500</td>" in html


def test_list_that_starts_mid_way_goes_outside():
    # c. and d. belong to an item in the previous chunk; 2. continues the outer list
    assert list_levels(["c.", "d.", "2.", "a.", "(i)"]) == [1, 1, 0, 1, 2]


def test_answer_markdown_links_citations_and_escapes_html():
    reply = {"answer": "Yes [1]. <b>No</b> [3].", "sources": [{}]}
    markdown = answer_markdown(reply, "m1")
    assert '<button class="cite" popovertarget="m1-1">❶</button>' in markdown
    assert "[3]" in markdown  # no source 3, so it stays plain text
    assert "&lt;b&gt;No&lt;/b&gt;" in markdown


def test_notes_start_with_buttons_for_their_sources():
    reply = {"notes": ["[1], [3]: Advisory text. It is not binding."]}
    assert notes_html(reply, "m1") == (
        '<div class="notes"><div><button class="cite" popovertarget="m1-1">❶</button>'
        '<button class="cite" popovertarget="m1-3">❸</button> Advisory text. It is not binding.'
        "</div></div>"
    )
    assert notes_html({}, "m1") == ""  # no notes, nothing under the answer


def test_other_questions_go_through_every_example_and_wrap_round(monkeypatch):
    # monkeypatch.setattr: replace a module value for this test only
    monkeypatch.setattr(app, "PER_BATCH", 4)
    monkeypatch.setattr(app, "PRESETS", [f"q{i}" for i in range(9)])
    batches = [shown_presets(batch) for batch in range(3)]
    assert batches == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 0, 1, 2]]  # wraps back to the start
    monkeypatch.setattr(app, "PRESETS", ["q0", "q1"])
    assert shown_presets(0) == [0, 1]  # fewer examples than a group: each shown once
