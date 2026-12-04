"""Web page: a chat where each question gets one reply, and each source number opens it.

Run from the repository root while the API is running::

    uv run --group ui streamlit run src/sfcode/ui/app.py

The page asks the API at ``API_URL`` (``http://localhost:8000`` by default).
Each question is sent alone: one retrieval and one answer, without the earlier questions.
The answer is shown as Markdown, with each ``[n]`` drawn as a circled number (❶) and any
fixed notes under it. A source opens in a popup built from plain HTML and the
browser's ``popover`` attribute, because Streamlit's own dialogs only open from buttons,
which cannot sit inside text. Under each reply, a flag button opens a dialog for reporting a
wrong answer. The page runs no JavaScript.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from sfcode.config import load_settings

API_URL = load_settings().api_url  # http://localhost:8000 unless API_URL is set
TIMEOUT = 120  # seconds; a model answer can take a while
START_API = "uv run --env-file .env uvicorn sfcode.api.app:create_app --factory"
STYLE_FILE = Path(__file__).with_name("style.css")  # style.css next to this file

# a list marker followed by whitespace: "•", "o", "-", "1.", "a.", "iv.", "(a)", "(iv)", "(1)"
# (?=\s) checks for the whitespace without consuming it; the text after it is sliced off
_MARKER = re.compile(r"(?:•|o|-|\d+\.|[A-Za-z]\.|[ivx]{2,}\.|\([a-z0-9]+\))(?=\s)")
# markers that open a list; any other first marker continues a list from an earlier chunk
_STARTS = {"•", "o", "-", "1.", "a.", "A.", "i.", "I.", "(1)", "(a)", "(A)", "(i)"}
_CITE = re.compile(r"\[(\d+)\]")  # "[3]" in the answer
_BULLETS = ("•", "◦", "▪")  # bullet for each depth of the footer path
# who issued a group's documents, where the title says only "Information Sheet G-25: ..."
_ISSUERS = {"G13": "SF Department of Building Inspection"}
# what kind of document the rest are, by jurisdiction and doc_type
_KINDS = {
    ("CA", "code"): "California state code",
    ("SF", "amendment"): "San Francisco amendments to the California code",
    ("SF", "code"): "San Francisco local law",
    ("US", "code"): "Federal standard",
}


def title_parts(source: dict[str, Any]) -> list[str]:
    """Return the doc title, each parent heading and the section line of one cited chunk."""
    section = f"{source['section']} {source['section_title']}" if source["section"] else None
    parts = [source["doc_title"], *source["heading_path"], section]
    return [part for part in parts if part]  # skip None and empty parts


def doc_names(source: dict[str, Any]) -> tuple[str, str]:
    """Return a grey line saying who issued the document and what it is, then its subject.

    Readers outside SF do not know what "Information Sheet G-25" is, so the issuer and the
    document number go in the grey line and the title shows only the subject.
    """
    title = source["doc_title"]
    issuer = _ISSUERS.get(source["group"])
    if issuer and ": " in title:
        kind, subject = title.split(": ", 1)  # "Information Sheet G-25: Permit and ..."
        return f"{issuer} · {kind}", subject
    kind = _KINDS.get((source["jurisdiction"], source["doc_type"]))
    return kind or f"{source['jurisdiction']} {source['doc_type']}", title


def marker(n: int) -> str:
    """Return source number ``n`` as a filled circled digit (❶ for 1), or ``[n]`` past ❿."""
    # chr: the character with this code; ❶ to ❿ are U+2776 to U+277F, the only ones Unicode has
    return chr(0x2775 + n) if 1 <= n <= 10 else f"[{n}]"


def source_heading(n: int, source: dict[str, Any]) -> str:
    """Return ``❶ subject > … > bottom``; the full path is in the popup footer."""
    parts = [doc_names(source)[1], *title_parts(source)[1:]]
    if len(parts) > 2:
        parts = [parts[0], "…", parts[-1]]  # keep the first and last, hide the middle
    return f"{marker(n)} " + " > ".join(parts)


def version_line(source: dict[str, Any]) -> str:
    """Return the version with a label that says what kind of date it is."""
    # interpretations carry the date printed on them; codes carry effective date and edition
    label = "Date on document" if source["doc_type"] == "interpretation" else "Version"
    return f"{label}: {source['version']}"


def page_line(source: dict[str, Any]) -> str | None:
    """Return the page the chunk starts on, saying whether it is the printed or PDF number."""
    citation = source["citation"]
    if citation["printed_page"]:
        return f"Printed page {citation['printed_page']}"
    if citation["pdf_page"]:
        return f"PDF page {citation['pdf_page']} (no printed page number)"
    return None  # HTML sources have no pages


def split_marker(line: str) -> tuple[str, str] | None:
    """Return ``(marker, text)`` when ``line`` starts with a list marker, else ``None``."""
    match = _MARKER.match(line)  # match() only looks at the start of the line
    if match is None:
        return None
    return match.group(), line[match.end() :].strip()  # [end:]: everything after the marker


def path_html(source: dict[str, Any]) -> str:
    """Return the full path: the document title, then each heading as a nested list item.

    A heading that starts with a number or letter, like ``8. Do I need ...``, keeps it.
    """
    title, *headings = title_parts(source)  # *: headings gets all parts after the first
    items = [f"<div>{html.escape(title)}</div>"]  # the document itself has no marker
    for level, part in enumerate(headings, start=1):
        marker, label = split_marker(part) or (_BULLETS[min(level - 1, 2)], part)
        items.append(
            f'<div class="li" style="margin-left: {level * 1.2}em"><span class="m">'
            f"{html.escape(marker)}</span><span>{html.escape(label)}</span></div>"
        )
    return "".join(items)


def marker_style(marker: str, last_letter: str) -> str:
    """Return the numbering style of a list marker; ``1.`` and ``7.`` share one style.

    ``i``, ``v`` and ``x`` count as roman numerals unless they follow ``h``, ``u`` or ``w``.
    """
    if marker in ("•", "o", "-"):
        return marker
    core = marker.strip("().")  # "(iv)" -> "iv", "a." -> "a"
    after_letter = len(core) == 1 and last_letter == chr(ord(core) - 1)  # "i" right after "h"
    if core.isdigit():
        kind = "digit"
    elif re.fullmatch(r"[ivx]+", core) and not after_letter:
        kind = "roman"
    else:
        kind = "lower" if core.islower() else "upper"
    return kind + ("()" if marker.startswith("(") else ".")


def list_levels(markers: list[str]) -> list[int]:
    """Return a nesting level for each marker of one run of list lines.

    Chunk text has no indentation, so levels are guessed: a style whose first item starts a
    list (``1.``, ``a.``, ``(i)``, a bullet) nests inside the styles seen so far; one that
    starts mid-way (``4.``, ``j.``) continues a list begun before this chunk, so it goes
    outside them.
    """
    styles: list[str] = []  # outermost first
    item_styles = []
    last_letter = ""
    for marker in markers:
        style = marker_style(marker, last_letter)
        if style not in styles:
            if marker in _STARTS:
                styles.append(style)
            else:
                styles.insert(0, style)  # mid-way: an outer list from an earlier chunk
        item_styles.append(style)
        core = marker.strip("().")
        if len(core) == 1 and core.isalpha():
            last_letter = core
    return [styles.index(style) for style in item_styles]


def list_html(items: list[tuple[str, str]]) -> str:
    """Return one run of ``(marker, text)`` list lines, each indented by its level."""
    levels = list_levels([marker for marker, _ in items])
    return "".join(
        f'<div class="li" style="margin-left: {level * 1.8}em"><span class="m">'
        f"{html.escape(marker)}</span><span>{html.escape(rest)}</span></div>"
        # strict=True: raise if the two lists differ in length instead of dropping items
        for (marker, rest), level in zip(items, levels, strict=True)
    )


def table_html(rows: list[str]) -> str:
    """Return ``|``-separated lines as one table."""
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c.strip())}</td>" for c in row.split("|")) + "</tr>"
        for row in rows
    )
    return f'<div class="tbl"><table>{body}</table></div>'


def text_html(text: str) -> str:
    """Return chunk text as HTML: one paragraph per line, nested list items and tables.

    A paragraph between list lines starts a new run, whose levels are guessed afresh.
    """
    out: list[str] = []
    rows: list[str] = []  # table lines waiting to be drawn
    items: list[tuple[str, str]] = []  # list lines waiting for their levels
    for line in [*text.split("\n"), ""]:  # the extra "" flushes what is waiting
        is_row = " | " in line or line.startswith("| ")
        item = None if is_row else split_marker(line)
        if items and not item:
            out.append(list_html(items))
            items = []
        if rows and not is_row:
            out.append(table_html(rows))
            rows = []
        if is_row:
            rows.append(line)
        elif item:
            items.append(item)
        elif line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    return "".join(out)


def popup_html(pop_id: str, n: int, source: dict[str, Any]) -> str:
    """Return the popup of source ``n``: heading, text, then path, date, page and link."""
    url = html.escape(source["citation"]["url"])
    meta = [version_line(source), page_line(source), *source["labels"]]
    meta_html = "".join(f"<div>{html.escape(line)}</div>" for line in meta if line)
    return (
        # popover: the browser keeps the div hidden until a button names it in popovertarget
        f'<div id="{pop_id}" popover class="pop">'
        f'<div class="pop-head"><div class="ttl"><div class="kind">'
        f"{html.escape(doc_names(source)[0])}</div>"
        f"<b>{html.escape(source_heading(n, source))}</b></div>"
        f'<button class="close" popovertarget="{pop_id}" popovertargetaction="hide">×</button>'
        f"</div><div>{text_html(source['text'])}</div>"
        f'<div class="pop-foot">{path_html(source)}<div class="meta">{meta_html}'
        f'<div><a href="{url}" target="_blank">View online</a> (the online version may be newer)'
        "</div></div></div></div>"
    )


def cite_button(key: str, n: int) -> str:
    """Return the ❶ button that opens the popup of source ``n``."""
    return f'<button class="cite" popovertarget="{key}-{n}">{marker(n)}</button>'


def split_note(note: str) -> tuple[list[int], str]:
    """Split ``"[1], [3]: text"`` into the source numbers and the text after them."""
    markers, _, text = note.partition(": ")  # partition: split at the first ": " only
    numbers = [int(n) for n in _CITE.findall(markers)]
    if not numbers or not text:
        return [], note  # not in the expected shape: show it whole
    return numbers, text


def notes_html(reply: dict[str, Any], key: str) -> str:
    """Return the notes under the answer, each led by buttons for the sources it is about."""
    lines = []
    for note in reply.get("notes", []):  # an answer without notes gives an empty list
        numbers, text = split_note(note)
        buttons = "".join(cite_button(key, n) for n in numbers)
        lines.append(f"<div>{buttons} {html.escape(text)}</div>")
    return f'<div class="notes">{"".join(lines)}</div>' if lines else ""


def answer_markdown(reply: dict[str, Any], key: str) -> str:
    """Return the answer as Markdown where each ``[n]`` is a button that opens source ``n``."""
    count = len(reply["sources"])

    def cite(match: re.Match[str]) -> str:
        """Replace one ``[n]`` with its button, or leave it when there is no source ``n``."""
        n = int(match.group(1))
        if not 1 <= n <= count:
            return match.group(0)  # group(0): the whole match, "[n]" unchanged
        return cite_button(key, n)

    # escape <, > and & so model text cannot add HTML; Markdown syntax still renders
    return _CITE.sub(cite, html.escape(reply["answer"], quote=False))


def send_feedback(question: str, reply: dict[str, Any], comment: str) -> str | None:
    """Send one wrong-answer report to the API; return an error message, or ``None`` if saved."""
    import httpx

    report = {
        "question": question,
        "answer": reply["answer"],
        "citations": reply["citations"],
        "refused": reply["refused"],
        "comment": comment,
    }
    try:
        httpx.post(f"{API_URL}/feedback", json=report, timeout=10).raise_for_status()
    except httpx.HTTPError as error:
        return f"The report was not saved: {error}."
    return None


def report_dialog(question: str, reply: dict[str, Any]) -> None:
    """Open a dialog where the reader says what is wrong with one reply and sends it."""
    import streamlit as st

    # the decorator turns show() into a modal dialog; calling it opens the dialog
    @st.dialog("Report a wrong answer")
    def show() -> None:
        """Draw the dialog; sending closes it and thanks the reader."""
        # the same input as the chat: Enter or the arrow sends, and it cannot send empty text
        comment = st.chat_input("What is wrong with this answer?")
        if comment and comment.strip():  # Shift+Enter can send only line breaks; skip those
            error = send_feedback(question, reply, comment.strip())
            if error:
                st.error(error)
                return
            st.session_state["report_sent"] = True
            st.rerun()  # rerun the whole page, which closes the dialog

    show()


def ask_api(question: str) -> dict[str, Any]:
    """Send one question to the API; return its JSON, or ``{"error": ...}`` if that fails."""
    import httpx  # imported here so CI, which does not install the ui group, can import us

    try:
        response = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=TIMEOUT)
        response.raise_for_status()
    except httpx.ConnectError:
        return {"error": f"No API at {API_URL}, so there is no answer. Start it: `{START_API}`"}
    except httpx.TimeoutException:
        return {"error": f"No answer within {TIMEOUT} seconds. Try again."}
    except httpx.HTTPStatusError as error:  # the API answered with an error status
        detail = error_detail(error.response)
        return {"error": detail or f"The API failed ({error}). Its terminal shows the details."}
    return response.json()


def error_detail(response: Any) -> str | None:
    """Return the API's own explanation of an error (FastAPI's ``detail``), if it gave one."""
    try:
        detail = response.json().get("detail")
    except ValueError:  # the body is not JSON
        return None
    return detail if isinstance(detail, str) else None


def show_reply(reply: dict[str, Any], key: str, question: str) -> None:
    """Draw one reply and its action bar; ``key`` keeps popup ids and buttons unique."""
    import streamlit as st

    if "error" in reply:
        st.error(reply["error"])
        return
    if reply["refused"]:
        st.warning("The indexed documents do not hold enough evidence to answer this question.")
    else:
        notes = notes_html(reply, key)
        st.markdown(answer_markdown(reply, key) + "\n\n" + notes, unsafe_allow_html=True)
        sources = reply["sources"]
        st.html("".join(popup_html(f"{key}-{n}", n, s) for n, s in enumerate(sources, start=1)))
    if st.button(
        "", icon=":material/flag:", key=f"flag-{key}", type="tertiary", help="Report a wrong answer"
    ):
        report_dialog(question, reply)


def main() -> None:
    """Draw the chat; Streamlit runs this again after every new question."""
    import streamlit as st

    # the tab icon is a Material icon, which the browser loads from Google's font servers
    st.set_page_config(page_title="SF Building Code Assistant", page_icon=":material/text_compare:")
    st.html(f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>")
    if st.session_state.pop("report_sent", False):  # pop: read the flag and remove it
        st.toast("Thanks, the report was saved.")
    st.title("SF Building Code Assistant")
    # session_state keeps the chat between reruns, one list per browser tab
    messages = st.session_state.setdefault("messages", [])
    for i, message in enumerate(messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                show_reply(message["content"], key=f"m{i}", question=messages[i - 1]["content"])

    question = st.chat_input("Ask anything about SF and California building codes")
    if not question or not question.strip():  # nothing, or only spaces and line breaks
        return
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching and answering..."):
            reply = ask_api(question)
        show_reply(reply, key=f"m{len(messages) + 1}", question=question)  # index once appended
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":  # true when Streamlit runs this file as the page
    main()
