"""Parser for American Legal Publishing HTML exports (``format = amlegal_html``).

Files: the ``sf_*.html`` code exports (G01, G04, G09) and one file per Administrative
Bulletin (``administrative_bulletins/AB-xxx.html``, G13).

Splitting:

- Each record is a ``<div id="rid-0-0-0-N" class="...">``.
- Planning Code sections look like ``SEC. 311.  PERMIT REVIEW PROCEDURES.``; ``section`` is
  ``311``. The SF building-type codes follow the state code's SECTION numbering.
- Subsections such as ``(a)(1)`` are body text, not headings; long sections are split at
  their boundaries.
- Tables are chunks of their own, split by rows; each chunk repeats the caption and the
  header rows, and the rows naming the floor columns (``Controls by Story``, ``1st | 2nd |
  3rd+``) once they have appeared. A table's notes and the lead-in above it stay with it.
- In a definitions section, each term is a chunk of its own and ends ``heading_path``.
- Administrative Bulletins are split at their headings in capitals (``PLAN CHECKING
  PROCEDURE``), which go into ``heading_path``; bulletins without them are split by
  paragraph. The number, date and title in their header table are already in
  ``doc_title`` and ``version`` and are not repeated in ``text``.

Cleaning:

- Each SF amendment is preceded by an ``Explanation`` record (``Revise this section as
  follows:``). It stays out of ``text`` but may be appended to ``section_title``, e.g.
  ``Equivalency (Revise this section as follows)``.
- ``<span class="Unchanged">`` (state code wording) and the ``[←]`` deletion marker are
  kept as text for now.
- Dropped: amendment history (``AMENDMENT HISTORY``, ``History``, e.g. ``(Added by Ord.
  ...)``), editor's notes (mostly ``(See Interpretations related to this Section.)``),
  section lists, and the signature at the end of bulletins (``Originally Signed By:`` and
  the name).
- Superscripts and subscripts are written with ``^`` and ``_`` (``m^2``, ``MCE_R``). A note
  mark outside a table is dropped: its note is not in the export.
- ``<Link class="Jump">`` text ends in newlines and tabs, which leave spaces inside section
  references (``Section 136 ,``); join them back.

Citation: ``url`` fills ``{rid}`` with the record id without the ``rid-`` prefix
(``0-0-0-N``); ``pdf_page`` and ``printed_page`` are ``None``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from sfcode.ingest.parsers.common import (
    ChunkIdMaker,
    fill_url,
    fix_section_spaces,
    manifest_fields,
    split_long,
)
from sfcode.ingest.tokens import count_tokens
from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk, Citation

_RECORD_ID = re.compile(r"^rid-")

_HEADING_LEVELS = {
    "Article": 1,
    "Chapter": 1,
    "level-Part": 2,
    "Division": 2,
    "Subarticle": 3,
    "Section": 4,
    "Subsection": 5,
    "SubSection": 5,
}
_NOTE_LEVEL = 4
_NUMBERED_LEVEL = 5
_HEADING_ONLY_TOKENS = 20

# "New Ordinance Notice" records and the code's cover title
_SKIPPED_RECORDS = ("Section-NewOrd", "Subsection-NewOrd", "level-Code")
_NEW_ORDINANCE_NOTICE = "New Ordinance Notice"

_DROPPED_CLASSES = [
    "History",  # "(Amended by Ord. ...)"
    "History-Header",
    "History-Changed",
    "Changed-History",
    "Codification-Note",
    "EdNote",  # "(See Interpretations related to this Section.)"
    "ChapAn",  # list of the sections in an article
    "ChapAn-center",
    "NewOrdNotice",
    "NewOrdPubNote",
    "Currency",
]

_BLOCK_TAGS = ["div", "p", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "td", "th"]

# a break between table rows that survives collapsing the HTML's whitespace
_ROW_BREAK = "\x00"

# "[ ← ]": where San Francisco deleted state code text
_MARKER = re.compile(r"\[\s*←\s*\]")
_MARKER_TEXT = "[←]"
_SUPERSCRIPT = re.compile(r"vertical-align:\s*super")
_SUBSCRIPT = re.compile(r"vertical-align:\s*sub")
_TITLE_NOTE = re.compile(r"\s*\^\S+$")  # "… SIZE LIMITS.]^1"

# "SEC. 311.  PERMIT REVIEW PROCEDURES."
_SEC_HEADING = re.compile(r"^SEC\.?\s+(?P<number>\d[0-9A-Z.\-]*?)\.?\s+(?P<title>.+)$")
# "SECTION 101 – GENERAL", "TABLE 1A-A – BUILDING PERMIT FEES"
_KEYWORD_HEADING = re.compile(
    r"^(?P<keyword>SECTION|TABLE|FIGURE)\s+(?P<number>[0-9A-Z]+(?:[.\-][0-9A-Z]+)*)"
    r"\s*[–—-]?\s*(?P<title>.*)$"
)
# "APPENDIX J GRADING", "(CRC) APPENDIX BB TINY HOUSES"
_APPENDIX_HEADING = re.compile(
    r"^(?P<name>(?:\((?:CRC|CBC)\)\s*)?(?:APPENDIX|CHAPTER)\s+[0-9A-Z]{1,3}"
    r"(?:\s+TO\s+ARTICLE\s+[0-9.]+)?)(?=[\s(])\s*[–—-]?\s*(?P<title>.*)$"
)
# "Chapter 1A SAN FRANCISCO ADMINISTRATION", "ARTICLE 3: ZONING PROCEDURES"
_LEVEL_HEADING = re.compile(
    r"^(?P<keyword>Chapter|Division|ARTICLE|PART)\s+(?P<number>[0-9A-Z]+(?:\.[0-9A-Z]+)*)"
    r"(?P<colon>:?)\s+(?P<title>.+)$"
)
_STATE_CODE_NOTE = re.compile(r"^\((?:CRC|CBC)\)\s*(?:APPENDIX|CHAPTER)\s")
# "101.10 [←] Equivalency. Wherever ...", "106A.1.14.1. Information submittal. Within ..."
_NUMBERED_PARAGRAPH = re.compile(r"^(?P<number>[0-9A-Z]+(?:\.[0-9A-Z]+)+)\.?\s+(?P<rest>\S.*)$")
# "101.10 Revise this section as follows:"; some explanations have no number
_EXPLANATION = re.compile(r"^(?P<number>[0-9A-Z]*\d[0-9A-Z.\-]*)\s+(?P<instruction>.+)$")
# an explanation in a plain record: "5.106.5.3 Revise this section as follows:"
_UNMARKED_EXPLANATION = re.compile(r"^\S*\d\S*\s+(?:Revise|Replace|Modify|Add|Delete)\b.*:$")
# the letter headings that divide the definitions in SEC. 102: "A", "X, Y, Z"
_LETTER_HEADING = re.compile(r"^[A-Z](?:,\s*[A-Z])*$")
_EDITORS_NOTE = re.compile(r"^\*?Editor[’']s Notes?:")
_EDITORS_NOTE_LABEL = re.compile(r"^\*?Editor[’']s Notes?:$")
# history written as a plain paragraph: "(Added by Ord. 263-65, App. 10/22/65)"
_HISTORY_NOTE = re.compile(r"^\((?:Added|Amended|Derived|Formerly|Renumbered|Redesignated)\b.*\)$")
_INTERPRETATIONS = re.compile(r"\(See Interpretations related to this Section\.?\)")
# a list of the sections of an article; some of its rows are not marked
_SECTION_LISTS = ["ChapAn", "ChapAn-center"]
_CONTENTS_HEADING = "APPENDICES TO "  # "APPENDICES TO ARTICLE 10" lists the appendices after it

_LIMIT = 1024  # tokens per chunk
# the copy of a table's header rows that the site keeps on screen when scrolling
_HEADER_COPY = "xsl-table--header"
# a caption: "Table 151.1-1 OFF-STREET PARKING …", "Figure 3: …"
_CAPTION = re.compile(r"^(?:TABLE|FIGURE)\s", re.IGNORECASE)
_TABLE_NOTE = re.compile(r"^(?:\*|Notes?:)", re.IGNORECASE)  # "* Not listed below.", "Notes:"
_NUMBERED_NOTE = re.compile(r"^\((\d+)\)\s")  # "(1) P if …"
# a row whose next row names the floor columns: "Residential Uses | Controls by Story"
_STORY_ROW = re.compile(r"(?:^|\| )Controls by Story$", re.IGNORECASE)
# "Definitions", "Sign Definitions"; not "Definitions and Standards"
_DEFINITIONS_TITLE = re.compile(r"\bDefinitions?(?: \(.*\))?$", re.IGNORECASE)
# "“Affordable Price.” The price …", "(a) “Approval period” shall mean …"
_QUOTED_TERM = re.compile(r"^(?:\([0-9A-Za-z]+\)\s*)?[“\"]([^”\"]+)[”\"]")

_SIGNATURE = re.compile(
    r"^(?:(?:Original(?:ly)?|Revision)\s+)?Signed(?:\s+By)?\s*:|^/signed/", re.IGNORECASE
)
_HEADER_KEYS_DROPPED = ("NO.", "DATE", "TITLE")
_BULLETIN_HEADINGS = ("Administrative Bulletins",)
# a heading in capitals: "PLAN CHECKING PROCEDURE"; not "AND" or "L = 1 – (P’ / P),"
_SECTION_HEADING = re.compile(r"^[^a-z]*[A-Z]{4}[^a-z]*$")
_SECTION_HEADING_LENGTH = 150  # characters; headings in AB-046 reach 123
_CONTENTS = "CONTENTS"  # the heading of the list of sections in AB-112
# a page header or footer: "AB-112 2025 SAN FRANCISCO BUILDING CODE", "7/1/2026 (S-2) Page 112-1"
_PAGE_LINE = re.compile(r"^AB-\d+ \d{4} SAN FRANCISCO BUILDING CODE$|^\S+ \(S-\d+\) Page \d+-\d+$")

# lowercase in title case unless first; not "a", which is also a letter ("APPENDIX A")
_SMALL_WORDS = frozenset(
    "an and as at but by for from in into nor of on or per than the to via vs with".split()
)
_ROMAN_NUMERAL = re.compile(r"^[IVX]+$")
_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")


@dataclass
class _Table:
    caption: str  # "Table 731. NORIEGA …", or ""
    header: list[str]
    rows: list[str]  # with any notes in the same record


@dataclass
class _Paragraph:
    text: str
    table: _Table | None = None
    bold: str = ""  # "Accessory Use."
    rid: str = ""


@dataclass
class _Record:
    """One record of a code file, read into what the parser needs."""

    rid: str
    kind: str  # "heading", "explanation" or "text"
    level: int
    text: str
    bold: str = ""  # the bold text the record starts with: "101.10 [←] Equivalency."
    table: _Table | None = None


@dataclass
class _Section:
    """A heading or numbered paragraph with the body text under it."""

    level: int
    number: str | None  # the chunk's section; None for a heading without a number
    title: str
    label: str  # how the heading appears in heading_path
    rid: str
    is_paragraph: bool = False  # "101A.3 Scope.", not a heading record
    parents: tuple[_Section, ...] = ()
    paragraphs: list[_Paragraph] = field(default_factory=list)
    heading_only: bool = False


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one American Legal HTML file in document order."""
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")
    records = soup.find_all("div", id=_RECORD_ID)
    if Path(row.source_path).name.startswith("AB-"):
        sections = _bulletin_sections(records)
        _title_case_headings(sections, _lowercase_words(sections))
        yield from _bulletin_chunks(row, sections)
    else:
        sections = _sections(_read_records(records))
        _title_case_headings(sections, _lowercase_words(sections))
        yield from _code_chunks(row, sections)


def _record_text(record: Tag) -> str:
    """Return the cleaned text of one record: one line, or one line per table row."""
    for element in record.find_all(class_=_DROPPED_CLASSES):
        element.extract()
    for tag in record.find_all(_BLOCK_TAGS):
        tag.insert_after(" ")  # keep the words of neighboring blocks apart
    for table in record.find_all("table"):
        if table.find_parent("table") is None:  # nested tables are read with their cell
            rows = _table_rows(table)
            table.replace_with(_ROW_BREAK + _ROW_BREAK.join(rows) + _ROW_BREAK)

    lines = []
    for line in record.get_text().split(_ROW_BREAK):
        line = " ".join(_INTERPRETATIONS.sub("", line).split())
        if line:
            lines.append(fix_section_spaces(_MARKER.sub(_MARKER_TEXT, line)))
    return "\n".join(lines)


def _table_head(record: Tag) -> tuple[int, int]:
    """Count the caption lines and header rows a table record starts with; drop the header copy."""
    captions = 0
    header = 0
    for table in record.find_all("table"):
        if table.find_parent("table") is not None or table.find_parent(class_=_HEADER_COPY):
            continue
        if len(table.find_all(["td", "th"])) == 1:
            captions += len(_table_rows(table))  # a one-cell table above the rows: "Table 731. …"
            continue
        copy = None
        scroll = table.find_parent("scrolltable")
        if scroll is not None:
            copy = scroll.find(class_=_HEADER_COPY)
        header = 1  # without a copy, the first row
        if copy is not None:
            header = max(1, len(_table_rows(copy)))
        break
    for copy in record.find_all(class_=_HEADER_COPY):
        copy.extract()
    if header == 0:
        return 0, 0
    return captions, header


def _table(text: str, head: tuple[int, int]) -> _Table | None:
    """Split a table record's lines into caption, header and rows; ``None`` for other records."""
    captions, header = head
    lines = text.split("\n")
    if header > 0 and captions == 0 and _CAPTION.match(lines[0]) and " | " not in lines[0]:
        captions = 1  # "Table 735. INNER BALBOA …" as the first row
        if header > 1:
            header -= 1  # the header copy has the caption row too
    end = captions + header
    if header == 0 or len(lines) < end:
        return None
    return _Table(" ".join(lines[:captions]), lines[captions:end], lines[end:])


def _mark_scripts(record: Tag) -> None:
    """Write superscripts and subscripts with ``^`` and ``_``: ``m^2``, ``MCE_R``."""
    for tag in record.find_all(True):
        mark = ""
        if "Super" in tag.get("class", []):
            if tag.find_parent("table") is None:
                tag.extract()  # "loses,¹": its note on the wording is not in the export
                continue
            mark = "^"  # a table note: "C^1"
        elif _SUPERSCRIPT.search(tag.get("style", "")):
            mark = "^"
        elif _SUBSCRIPT.search(tag.get("style", "")):
            mark = "_"
        text = tag.get_text().strip()
        if mark and text:
            tag.string = mark + text


def _table_rows(table: Tag) -> list[str]:
    """Return one line per table row, with the non-empty cells joined by `` | ``."""
    rows = []
    for row in table.find_all("tr"):
        cells = []
        for cell in row.find_all(["td", "th"], recursive=False):
            text = " ".join(cell.get_text().split())
            if text:
                cells.append(text)
        if cells and not _EDITORS_NOTE.match(cells[0]):
            rows.append(" | ".join(cells))
    return rows


def _read_records(records: Sequence[Tag]) -> list[_Record]:
    """Read the records of a code file in order, without the empty and skipped ones."""
    result = []
    for record in records:
        classes = record.get("class", [])
        skipped = False
        level = 0
        for name in classes:
            if name in _SKIPPED_RECORDS:
                skipped = True
            if name in _HEADING_LEVELS:
                level = _HEADING_LEVELS[name]
        if skipped or record.find(class_=_SECTION_LISTS) is not None:
            continue

        if level > 0:
            kind = "heading"
        elif record.find(class_="Explanation") is not None:
            kind = "explanation"
        else:
            kind = "text"
        head = _table_head(record)
        _mark_scripts(record)
        bold = _leading_bold(record)  # before _record_text changes the record
        text = _record_text(record)
        if kind == "text" and _UNMARKED_EXPLANATION.match(text):
            kind = "explanation"
        if kind == "heading" and text == _NEW_ORDINANCE_NOTICE:
            continue  # one notice is marked as a Subsection
        if kind == "text" and _HISTORY_NOTE.match(text):
            continue
        if text:
            result.append(_Record(record["id"], kind, level, text, bold, _table(text, head)))
    return result


def _leading_bold(record: Tag) -> str:
    """Return the bold text at the start of a record, e.g. ``101.10 [←] Equivalency.``."""
    parts = []
    for text in record.find_all(string=True):
        if not text.strip() or _is_bold(text) or text.find_parent(class_="Highlighter-1"):
            parts.append(text)
        else:
            break
    bold = " ".join("".join(parts).split())
    return fix_section_spaces(_MARKER.sub(_MARKER_TEXT, bold))


def _is_bold(text: NavigableString) -> bool:
    """Whether ``text`` is inside a tag styled ``font-weight: bold``."""
    for parent in text.parents:
        if "font-weight: bold" in parent.get("style", ""):
            return True
    return False


def _sections(records: Sequence[_Record]) -> list[_Section]:
    """Group the records of a code file into sections, in document order."""
    sections: list[_Section] = []
    open_sections: list[_Section] = []  # the current section and those it is inside
    section_number = None  # number of the current SECTION, for numbered paragraphs
    explanation = None
    skipping = False  # in an editor's note or a list of appendices
    started = False

    for record in records:
        if not started:
            started = _starts_code(record)
            if not started:
                continue  # front matter
        if record.kind == "explanation":
            explanation = record.text
            continue

        section = None
        if record.kind == "heading":
            if _LETTER_HEADING.match(record.text):
                continue
            section = _heading_section(record)
            if _heading_text(record.text).startswith("SECTION "):
                section_number = section.number
            elif record.level <= _NOTE_LEVEL:
                section_number = None
        else:
            section = _paragraph_section(record, section_number)
            if section is None and not skipping and _SEC_HEADING.match(record.text):
                section = _plain_sec_section(record)  # "SEC. 316. [REPEALED.]"

        if section is None:
            if _EDITORS_NOTE.match(record.text):
                # a label alone means the note goes on until the next section
                skipping = _EDITORS_NOTE_LABEL.match(record.text) is not None
                continue
            if skipping or not open_sections:
                continue
            current = open_sections[-1]
            if explanation is not None:
                _add_explanation(current, explanation)
                explanation = None
            current.paragraphs.append(
                _Paragraph(record.text, record.table, record.bold, record.rid)
            )
            continue

        skipping = section.number is None and section.title.startswith(_CONTENTS_HEADING)
        if explanation is not None:
            if _explains(explanation, section) or not open_sections:
                _add_explanation(section, explanation)
            else:  # "J106.1 Delete all exceptions." at the end of SECTION J106
                _add_explanation(open_sections[-1], explanation)
            explanation = None
        while open_sections and open_sections[-1].level >= section.level:
            open_sections.pop()
        while open_sections and _outside(section, open_sections[-1]):
            open_sections.pop()  # 101.6.1 right after 101.4, when 101.6 is not amended
        section.parents = tuple(open_sections)
        open_sections.append(section)
        sections.append(section)
    return sections


def _starts_code(record: _Record) -> bool:
    """Whether ``record`` is the first heading after the front matter."""
    if record.kind != "heading" or record.level != 1:
        return False
    return record.text.startswith("Chapter ") or record.text.startswith("ARTICLE ")


def _heading_text(text: str) -> str:
    """A heading without its ``[←]`` markers: ``[←] SECTION 4.103 – ...``."""
    return " ".join(text.replace(_MARKER_TEXT, " ").split())


def _heading_section(record: _Record) -> _Section:
    """Make a section from a heading record or a state code note."""
    number, title, label = _parse_heading(_heading_text(record.text))
    level = record.level
    if level == 0:
        level = _NOTE_LEVEL
    return _Section(level, number, title, label, record.rid)


def _plain_sec_section(record: _Record) -> _Section:
    """Make a section from a plain paragraph that is a SEC. heading."""
    number, title, label = _parse_heading(record.text)
    level = _NOTE_LEVEL
    if "." in number:
        level = _NOTE_LEVEL + 1  # "SEC. 602.1 AREA (OF A SIGN)." under SEC. 602
    return _Section(level, number, title, label, record.rid)


def _outside(section: _Section, parent: _Section) -> bool:
    """Whether ``section`` does not belong under ``parent``: 101.6.1 is not under 101.4."""
    if not _numbered(section) or not _numbered(parent):
        return False
    return not section.number.startswith(parent.number + ".")


def _numbered(section: _Section) -> bool:
    """Whether the section's number is a section number, not a chapter, table or appendix."""
    return section.is_paragraph or section.label.startswith("Section ")


def _paragraph_section(record: _Record, section_number: str | None) -> _Section | None:
    """Make a section from a paragraph that starts one, or return ``None`` for body text."""
    if _STATE_CODE_NOTE.match(record.text):
        return _heading_section(record)
    if section_number is None:
        return None
    match = _NUMBERED_PARAGRAPH.match(record.text)
    if match is None:
        return None
    number = match["number"]
    if number != section_number and not number.startswith(section_number + "."):
        return None
    if not record.bold.startswith(number) or not record.text.startswith(record.bold):
        return None

    title = record.bold.removeprefix(number).removeprefix(".").strip()
    marker = ""
    if title.startswith(_MARKER_TEXT):
        marker = _MARKER_TEXT + " "
    title = _clean_title(title)
    if not title:
        return None
    body = record.text.removeprefix(record.bold).strip()

    level = _NUMBERED_LEVEL + number.count(".") - section_number.count(".")
    section = _Section(level, number, title, f"{number} {title}", record.rid, is_paragraph=True)
    if body:
        section.paragraphs.append(_Paragraph(marker + body, rid=record.rid))
    return section


def _parse_heading(text: str) -> tuple[str | None, str, str]:
    """Split a heading into its number, title and ``heading_path`` label."""
    match = _SEC_HEADING.match(text)
    if match:
        number = match["number"]
        title = _clean_title(match["title"])
        return number, title, f"Section {number} {title}"

    match = _KEYWORD_HEADING.match(text)
    if match:
        keyword = match["keyword"]
        number = match["number"]
        name = f"{keyword.capitalize()} {number}"
        title = _clean_title(match["title"])
        if keyword != "SECTION":
            number = f"{keyword} {number}"  # "TABLE 1A-A": the word is part of the name
        return number, title, f"{name} {title}".strip()

    match = _APPENDIX_HEADING.match(text)
    if match:
        # stays in capitals: the not_accepted_by_state list matches "(CRC) APPENDIX BB"
        name = " ".join(match["name"].split())
        title = _clean_title(match["title"])
        return name, title, f"{name} {title}".strip()

    match = _LEVEL_HEADING.match(text)
    if match:
        number = f"{match['keyword'].capitalize()} {match['number']}"  # "Chapter 3", not "3"
        title = _clean_title(match["title"])
        return number, title, f"{number}{match['colon']} {title}"

    title = _clean_title(text)
    return None, title, title


def _clean_title(text: str) -> str:
    """Drop ``[←]`` markers, a note mark, dashes and the final period from a title."""
    text = text.replace(_MARKER_TEXT, " ")
    text = _TITLE_NOTE.sub("", " ".join(text.split()))
    return text.strip(" .–—-")


def _lowercase_words(sections: Sequence[_Section]) -> set[str]:
    """Return, in lowercase, the words the body text writes with lowercase letters."""
    words = set()
    for section in sections:
        for paragraph in section.paragraphs:
            for word in _WORD.findall(paragraph.text):
                if word != word.upper():
                    words.add(word.lower())
    return words


def _title_case_headings(sections: Sequence[_Section], words: set[str]) -> None:
    """Write the titles and ``heading_path`` labels of all sections in title case."""
    for section in sections:
        section.title = _title_case(section.title, words)
        section.label = _title_case(section.label, words)


def _title_case(text: str, words: set[str]) -> str:
    """Write the capitalized words of a heading in title case (``ZONING`` -> ``Zoning``)."""

    def capitalize(match: re.Match[str]) -> str:
        word = match[0]  # one part of "FIRE-RESISTANCE" or "[DIVISION"
        if word.lower() in words or len(word) >= 5:
            return word.capitalize()
        return word

    result = []
    previous_is_word = False  # the word before is there and is not a number
    for word in text.split():
        core = word.strip("()[],.;:")
        if word != word.upper() or _has_digit(word) or _ROMAN_NUMERAL.match(core):
            result.append(word)
        elif previous_is_word and core.lower() in _SMALL_WORDS:
            result.append(word.lower())
        else:
            result.append(_WORD.sub(capitalize, word))
        previous_is_word = not _has_digit(word)
    return " ".join(result)


def _has_digit(word: str) -> bool:
    for character in word:
        if character.isdigit():
            return True
    return False


def _explains(explanation: str, section: _Section) -> bool:
    """Whether an Explanation record is about ``section``, the section right after it."""
    match = _EXPLANATION.match(explanation)
    if match is None:
        return True
    number = match["number"]
    if section.number is None:
        return False
    return section.number == number or section.number.startswith(number + ".")


def _add_explanation(section: _Section, explanation: str) -> None:
    """Append an Explanation record to the section's title, in parentheses."""
    number = None
    instruction = explanation
    match = _EXPLANATION.match(explanation)
    if match:
        number = match["number"]
        instruction = match["instruction"]
    instruction = instruction.replace(_MARKER_TEXT, " ")
    instruction = " ".join(instruction.split()).strip(" :.")
    if not instruction or instruction.lower() == section.title.lower():
        return
    if number is not None and number != section.number:
        instruction = f"{number} {instruction}"
    section.title = f"{section.title} ({instruction})"
    section.label = f"{section.label} ({instruction})"


def _code_chunks(row: ManifestRow, sections: Sequence[_Section]) -> Iterator[Chunk]:
    """Turn the sections of a code file into chunks."""
    copied = manifest_fields(row)
    make_ids = ChunkIdMaker(row.file_id)
    for n, section in enumerate(sections):
        if _has_subsections(sections, n):
            texts = []
            for paragraph in section.paragraphs:
                texts.append(paragraph.text)
            body = " ".join(texts)
            if count_tokens(body) < _HEADING_ONLY_TOKENS:
                section.heading_only = True
                if body:
                    section.label = f"{section.label}: {body}"  # its subsections carry the text
                continue

        if _DEFINITIONS_TITLE.search(section.title):
            parts = _definition_parts(section)
        else:
            parts = []
            for text in _parts(section.paragraphs):
                parts.append((text, "", section.rid))
        if not parts:
            parts = [(section.title, "", section.rid)]  # "[Repealed.]": the title is all there is
        number = section.number
        title = section.title
        heading_path = _heading_path(section)
        middle = number
        if number is None:
            # no number: the heading goes into heading_path, the file name into the id
            title = None
            heading_path = (*heading_path, section.label)
            middle = Path(row.source_path).stem

        ids = make_ids.ids(middle, section.rid.removeprefix("rid-"), len(parts))
        for chunk_id, (text, term, rid) in zip(ids, parts, strict=True):
            path = heading_path
            if term:
                path = (*heading_path, term)
            citation = Citation(
                url=fill_url(row.citation_url_template, rid=rid),
                pdf_page=None,
                printed_page=None,
            )
            yield Chunk(
                chunk_id=chunk_id,
                **copied,
                section=number,
                section_title=title,
                heading_path=path,
                text=text,
                citation=citation,
                labels=(),
                tokens=count_tokens(text),
            )


def _has_subsections(sections: Sequence[_Section], n: int) -> bool:
    """Whether the section after ``sections[n]`` is inside it."""
    if n + 1 >= len(sections):
        return False
    for parent in sections[n + 1].parents:
        if parent is sections[n]:
            return True
    return False


def _heading_path(section: _Section) -> tuple[str, ...]:
    """The labels of the sections above ``section``, outermost first."""
    labels = []
    for parent in section.parents:
        # parents come first, so heading_only is already set
        if not parent.is_paragraph or parent.heading_only:
            labels.append(parent.label)
    return tuple(labels)


def _definition_parts(section: _Section) -> list[tuple[str, str, str]]:
    """Pack each definition into parts of its own: (text, term, rid) of each part."""
    groups: list[tuple[str, list[_Paragraph]]] = []  # the text before the first term, each term
    for paragraph, term in zip(section.paragraphs, _terms(section.paragraphs), strict=True):
        if term and groups and groups[-1][1][-1].text.endswith(":"):
            lead_term, lead = groups[-1]  # "… are defined as follows:" opens the next term
            if not lead_term:
                lead_term = term
            groups[-1] = (lead_term, [*lead, paragraph])
        elif term or not groups:
            groups.append((term, [paragraph]))
        else:
            groups[-1][1].append(paragraph)
    parts = []
    for term, paragraphs in groups:
        rid = section.rid
        if term:
            rid = paragraphs[0].rid
        for text in _parts(paragraphs):
            parts.append((text, term, rid))
    return parts


def _terms(paragraphs: Sequence[_Paragraph]) -> list[str]:
    """Return the term each paragraph of a definitions section starts, or "" for the others."""
    bold_terms = []
    quoted_terms = []
    found_bold = False
    for paragraph in paragraphs:
        bold = ""
        if paragraph.table is None and paragraph.text.startswith(paragraph.bold):
            bold = paragraph.bold.strip(' “”".,:')
        quoted = ""
        match = _QUOTED_TERM.match(paragraph.text)
        if match is not None:
            quoted = match[1].strip(" .,:")
        bold_terms.append(bold)
        quoted_terms.append(quoted)
        if bold:
            found_bold = True
    # one way per section: in §102, "(b) "Guests" shall mean …" is inside a bold term
    if found_bold:
        return bold_terms
    return quoted_terms


def _parts(paragraphs: Sequence[_Paragraph]) -> list[str]:
    """Pack paragraphs into parts; each table gets parts of its own, with its notes."""
    parts: list[str] = []
    run: list[str] = []  # text paragraphs waiting to be packed
    last_caption = ""
    last_lines: list[str] = []  # the lines of the table right before, if no text came between
    index = 0
    while index < len(paragraphs):
        paragraph = paragraphs[index]
        index += 1
        if paragraph.table is None:
            run.append(paragraph.text)
            last_lines = []
            continue
        table = paragraph.table
        caption = table.caption
        if not caption and run and _CAPTION.match(run[-1].split("\n")[-1]):
            before, _, caption = run.pop().rpartition("\n")  # "Commentary: …\nTable B5.1.3.3. …"
            if before:
                run.append(before)
        elif not caption and table.header[0] in last_lines:
            caption = last_caption  # Table 731 goes on in the next record
        leads = []
        while run and run[-1].endswith(":"):
            leads.insert(0, run.pop())  # "… listed in Table 155(r)(1) below:"
        rows = list(table.rows)
        in_notes = False
        number = 0  # the last note number; "(3)" after "(16)" is body text
        while index < len(paragraphs):
            text = paragraphs[index].text
            numbered = _NUMBERED_NOTE.match(text)
            if _TABLE_NOTE.match(text):
                in_notes = True
            elif in_notes and numbered is not None and int(numbered[1]) == number + 1:
                number += 1
            else:
                break
            rows.append(text)
            index += 1
        parts.extend(split_long(_keep_leads(run)))
        run = []
        parts.extend(_table_parts("\n".join(leads), caption, table.header, rows))
        last_caption = caption
        last_lines = [*table.header, *rows]
    parts.extend(split_long(_keep_leads(run)))
    return parts


def _keep_leads(texts: Sequence[str]) -> list[str]:
    """Join each paragraph ending in a colon to the one after it, so no part ends on it."""
    joined: list[str] = []
    for text in texts:
        if joined and joined[-1].endswith(":"):
            joined[-1] = f"{joined[-1]}\n{text}"
        else:
            joined.append(text)
    return joined


def _table_parts(lead: str, caption: str, header: list[str], rows: list[str]) -> list[str]:
    """Pack one table's rows into parts that each start with its caption and header rows.

    Once the rows naming the floor columns have appeared, later parts repeat them too.
    """
    head = "\n".join(header)
    if caption:
        head = f"{caption}\n{head}"
    first = head
    if lead:
        first = f"{lead}\n{head}"
    budget = _LIMIT - count_tokens(first) - 1  # - 1 for the line break after the header
    if not rows or budget < _LIMIT // 2:  # a header-only or very wide table: pack it as text
        return split_long([lead, head, *rows])

    texts: list[str] = []
    story_tokens = 0
    for text in _keep_leads(rows):
        if texts and _STORY_ROW.search(texts[-1].split("\n")[-1]):
            texts[-1] = f"{texts[-1]}\n{text}"  # the floor rows stay in one part
        else:
            texts.append(text)
    for text in texts:
        story = _story_rows(text, "")
        if story:
            story_tokens = max(story_tokens, count_tokens(story) + 1)

    pieces = split_long(texts, limit=budget - story_tokens)
    parts = [f"{first}\n{pieces[0]}"]
    story = _story_rows(pieces[0], "")
    for piece in pieces[1:]:
        piece_head = head
        if story and not piece.startswith(story) and not _TABLE_NOTE.match(piece):
            piece_head = f"{head}\n{story}"
        parts.append(f"{piece_head}\n{piece}")
        story = _story_rows(piece, story)
    return parts


def _story_rows(text: str, story: str) -> str:
    """The floor rows in force after ``text``: ``story`` or a later pair; none in the notes."""
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if _TABLE_NOTE.match(line):
            story = ""
        elif _STORY_ROW.search(line) and index + 1 < len(lines):
            story = f"{line}\n{lines[index + 1]}"  # "… | Controls by Story\n1st | 2nd | 3rd+"
    return story


def _bulletin_sections(records: Sequence[Tag]) -> list[_Section]:
    """Group a bulletin's paragraphs under its headings in capitals; the header comes first."""
    sections = [_Section(0, None, "", "", records[0]["id"])]
    skipping = False  # in a list of the sections
    for record in records[1:]:
        head = _table_head(record)
        _mark_scripts(record)
        header = _header_lines(record)
        if header is not None:
            for line in header:
                sections[-1].paragraphs.append(_Paragraph(line))
            continue
        in_table = record.find("table") is not None  # before _record_text changes the record
        text = _record_text(record)
        if _SIGNATURE.match(text):
            break
        if not text or _PAGE_LINE.match(text):
            continue
        if not in_table and len(text) <= _SECTION_HEADING_LENGTH and _SECTION_HEADING.match(text):
            skipping = text == _CONTENTS
            if not skipping:
                title = text.rstrip(":")  # "FEES:"
                sections.append(_Section(0, None, title, title, record["id"]))
        elif not skipping:
            sections[-1].paragraphs.append(_Paragraph(text, _table(text, head)))
    return sections


def _bulletin_chunks(row: ManifestRow, sections: Sequence[_Section]) -> Iterator[Chunk]:
    """Turn the sections of one Administrative Bulletin into chunks; each section starts one."""
    parts = []  # (section, text) of each chunk
    for section in sections:
        for text in _parts(section.paragraphs):
            parts.append((section, text))
    rid = sections[0].rid
    stem = Path(row.source_path).stem
    ids = ChunkIdMaker(row.file_id).ids(stem, rid.removeprefix("rid-"), len(parts))
    copied = manifest_fields(row)
    for chunk_id, (section, text) in zip(ids, parts, strict=True):
        heading_path = _BULLETIN_HEADINGS
        if section.label:
            heading_path = (*_BULLETIN_HEADINGS, section.label)
        citation = Citation(
            url=fill_url(row.citation_url_template, rid=section.rid),
            pdf_page=None,
            printed_page=None,
        )
        yield Chunk(
            chunk_id=chunk_id,
            **copied,
            section=None,
            section_title=None,
            heading_path=heading_path,
            text=text,
            citation=citation,
            labels=(),
            tokens=count_tokens(text),
        )


def _header_lines(record: Tag) -> list[str] | None:
    """Read a bulletin's header table as ``KEY: value`` lines, or return ``None``."""
    rows = record.find_all("tr")
    if not rows or not _cell_text(rows[0]).startswith("NO."):
        return None
    lines = []
    for row in rows:
        cells = row.find_all(["td", "th"], recursive=False)
        if len(cells) < 2:
            continue
        key = _cell_text(cells[0]).rstrip(" :")
        value = _cell_text(cells[1])
        if not value or key.startswith(_HEADER_KEYS_DROPPED):
            continue
        lines.append(fix_section_spaces(f"{key}: {value}"))
    return lines


def _cell_text(cell: Tag) -> str:
    """The text of a table cell or row, with the HTML's spacing collapsed."""
    for tag in cell.find_all(_BLOCK_TAGS):
        tag.insert_after(" ")
    return " ".join(cell.get_text().split())
