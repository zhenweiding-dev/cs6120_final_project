"""Web page: a chat where each question gets one reply, and each source number opens it.

Run from the repository root while the API is running::

    uv run --group ui streamlit run src/sfcode/ui/app.py

The page asks the API at ``API_URL`` (``http://localhost:8000`` by default).
Each question is sent alone: one retrieval and one answer, without the earlier questions.
The answer is shown as Markdown, with each ``[n]`` drawn as a circled number (❶) and any
fixed notes under it. A source opens in a popup built from plain HTML and the
browser's ``popover`` attribute, because Streamlit's own dialogs only open from buttons,
which cannot sit inside text. At the end of each reply, a ``⋯`` menu opens a dialog for
reporting a wrong answer. Above the input, a "Try asking" box lists example questions.
Behind the chat, cubes.svg repeats as a faint pattern. The page runs no JavaScript.
"""

from __future__ import annotations

import html
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote

from sfcode.config import load_settings

API_URL = load_settings().api_url  # http://localhost:8000 unless API_URL is set
TIMEOUT = 120  # seconds; a model answer can take a while
START_API = "uv run --env-file .env uvicorn sfcode.api.app:create_app --factory"
STYLE_FILE = Path(__file__).with_name("style.css")  # style.css next to this file
CUBES_FILE = Path(__file__).with_name("cubes.svg")  # the background pattern, one tile
TITLE = "SF Building Code Assistant"
REFUSED = "The indexed documents do not hold enough evidence to answer this question."
# example questions in the "Try asking" box, PER_BATCH at a time; "Other questions" shows the next
# groups 1-8 each end with a question the documents cannot answer, to show a refusal
PRESETS = [
    "How tall can my backyard fence be before I need a permit in San Francisco?",
    "Why don't new apartments in San Francisco have gas stoves anymore?",
    "How big does my bedroom window need to be so I can climb out in a fire?",
    "What's the best burrito in the Mission?",
    "Can I build a backyard ADU and list it on Airbnb in San Francisco?",
    "Does a nap pod in our office need a building permit?",
    "Does a new house in California have to come with solar panels?",
    "Is it legal to have a ball pit in my office?",
    "Why doesn't my San Francisco apartment come with a free parking space?",
    "Would a new skyscraper be allowed if it blocks the sun in Dolores Park?",
    "What's the penalty for doing work without a permit in San Francisco?",
    "Can I rent out my apartment on Airbnb?",
    "Is there a minimum room temperature requirement for apartments?",
    "Can I pour concrete over my whole front yard in San Francisco?",
    "Can I put up a billboard in front of my house facing the street in San Francisco?",
    "Can my landlord evict me for having a cat?",
    "Can our office building have a helipad on the roof?",
    "Do I need a handrail on my three front porch steps?",
    "Do I need a permit to install an EV charger in my garage?",
    "Is it legal to sleep in my car in San Francisco?",
    "How big can my backyard shed be without a permit?",
    "Can I build my roof deck out of wood?",
    "Does my backyard swimming pool need a fence?",
    "Why do some doors push and some pull?",
    (
        "I can hear my neighbors through the wall. Is there a building code standard for "
        "soundproofing between apartments?"
    ),
    "Why do I need a smoke alarm in my bedroom? Isn't one in the kitchen enough?",
    "How small can an efficiency dwelling unit be in San Francisco?",
    "Can I smoke on my balcony in San Francisco?",
    "Can I build a wood-burning fireplace in a new house in California?",
    (
        "Lots of San Francisco houses have windows that stick out over the sidewalk. How far are "
        "bay windows allowed to stick out?"
    ),
    "How big can a junior ADU inside my house be?",
    "There's mold on my apartment walls. Who do I call?",
    "If I convert my attic into a bedroom, does it count as another story?",
    "Can I build a rooftop garden instead of solar panels on a new building in San Francisco?",
    "Do windows on upper floors need protection so kids don't fall out?",
    "How long do exit signs have to stay lit during a power outage?",
    "How loud does a fire alarm have to be?",
    "Can I use the space under my stairs as a closet?",
    "Can I turn my garage into an apartment for my mother-in-law?",
    "How big can a detached ADU be in San Francisco?",
    "Is a playhouse in my backyard exempt from a building permit?",
    "Can I sell my ADU separately from my house?",
    "Why do the doors in my apartment hallway close by themselves?",
    "Why are there sprinkler heads in every room of my apartment?",
    "Why do the hallway lights in my building dim when nobody is around?",
    "Why does my apartment window only open a few inches?",
    "Can my landlord rent me a basement bedroom with no window?",
    "Why is there a smoke alarm in the hallway outside my bedroom too?",
    "If I build an ADU in San Francisco, will it fall under rent control?",
    "Do new houses in San Francisco have to come with an EV charger?",
    "Is there a way to pay extra to get my building permit faster in San Francisco?",
    "Why do the lights in our conference room keep turning off during long meetings?",
    "Do I need a permit to replace the interior doors in my house in San Francisco?",
    "Do I need a permit to patch part of my roof in San Francisco?",
    "How tall can a retaining wall in my backyard be before I need a permit in San Francisco?",
    "Do I need a permit for an above-ground pool in my backyard?",
    "My apartment barely gets any natural light. Is that against the building code?",
    "Do I need a permit to put solar panels on my house in San Francisco?",
    "Do my neighbors get a say if I build an ADU in my backyard in San Francisco?",
    "Does my ADU need its own front door?",
]
PER_BATCH = 4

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


def shown_presets(batch: int) -> list[int]:
    """Return the indexes in ``PRESETS`` of the ``batch``-th group, wrapping round to the start.

    A group never holds a question twice, so each button can be keyed by its question.
    """
    start = batch * PER_BATCH
    # %: wrap past the last question back to the first
    return [(start + i) % len(PRESETS) for i in range(min(PER_BATCH, len(PRESETS)))]


def add_turn(question: str) -> None:
    """Save a question with no reply yet, and close the "Try asking" box.

    Both callers are callbacks, which Streamlit runs before the page reruns, so a click that
    interrupts the page cannot drop the question.
    """
    import streamlit as st

    st.session_state.setdefault("turns", []).append({"question": question, "reply": None})
    st.session_state["presets"] = False  # the box's open state, under its key


def save_typed() -> None:
    """Save the question typed into the chat input, unless it is only spaces and line breaks."""
    import streamlit as st

    question = st.session_state["typed"]  # the chat input's value, under its key
    if question and question.strip():
        add_turn(question)


def next_batch() -> None:
    """Show the next group of example questions."""
    import streamlit as st

    st.session_state["batch"] = st.session_state.get("batch", 0) + 1


def presets_box(empty: bool) -> None:
    """Draw the "Try asking" box above the chat input, open on an empty page.

    style.css lets the open box grow upward over the chat, so the chat does not move.
    """
    import streamlit as st

    with st.bottom:  # the bar at the bottom of the page that holds the chat input
        # on_change="rerun" makes the box keep its open state under its key, so code can close it
        box = st.expander(
            "Try asking",
            expanded=empty,
            icon=":material/lightbulb:",
            key="presets",
            on_change="rerun",
        )
        with box:
            for i in shown_presets(st.session_state.get("batch", 0)):
                # keyed by the question, so a click that lands just as the group changes still
                # asks the question that was clicked; args: what on_click is called with
                st.button(
                    PRESETS[i],
                    key=f"ask-{i}",
                    on_click=add_turn,
                    args=(PRESETS[i],),
                    type="tertiary",
                )
            st.button(
                "Other questions",
                icon=":material/refresh:",
                key="refresh",
                on_click=next_batch,
                type="tertiary",
            )


def show_reply(reply: dict[str, Any], key: str, question: str) -> None:
    """Draw one reply with a ``⋯`` menu at its end; ``key`` keeps popup ids and buttons unique."""
    import streamlit as st

    if "error" in reply:
        st.error(reply["error"])
        return
    # the reply and its menu side by side, the menu level with the reply's last line
    row = st.container(horizontal=True, wrap=False, vertical_alignment="bottom", key=f"row-{key}")
    with row:
        if reply["refused"]:
            st.warning(REFUSED)
        else:
            notes = notes_html(reply, key)
            st.markdown(answer_markdown(reply, key) + "\n\n" + notes, unsafe_allow_html=True)
        # a menu button returns the picked option once, then None on later reruns
        picked = st.menu_button(
            "",
            ["Report a wrong answer"],
            icon=":material/more_horiz:",
            type="tertiary",
            key=f"more-{key}",
        )
    if not reply["refused"]:
        sources = reply["sources"]
        st.html("".join(popup_html(f"{key}-{n}", n, s) for n, s in enumerate(sources, start=1)))
    if picked:
        report_dialog(question, reply)


def wait_for_reply(turn: dict[str, Any]) -> dict[str, Any]:
    """Wait for the API's reply to one question, sent earlier by the tab's worker."""
    try:
        return turn["future"].result()  # result(): block until the request is done
    except Exception as error:  # a bug, not an API error; show it once, not on every rerun
        return {"error": f"The page failed to get an answer: {error!r}."}


def main() -> None:
    """Draw the chat; Streamlit runs this again after every click and every new question."""
    import streamlit as st

    # the tab icon is a Material icon, which the browser loads from Google's font servers
    st.set_page_config(page_title=TITLE, page_icon=":material/text_compare:")
    # the pattern goes in as a data URL; quote() percent-encodes its "<" and ">", since st.html
    # drops a style block that holds anything like a tag
    cubes = quote(CUBES_FILE.read_text(encoding="utf-8"))
    style = STYLE_FILE.read_text(encoding="utf-8")
    st.html(f'<style>:root {{ --cubes: url("data:image/svg+xml,{cubes}"); }} {style}</style>')
    if st.session_state.pop("report_sent", False):  # pop: read the flag and remove it
        st.toast("Thanks, the report was saved.")
    # two titles: a slim bar stuck to the top, under a big title that covers it at first;
    # style.css shows the big one at the top of the page and the bar once the chat is scrolled
    with st.container(key="headbar"):
        st.markdown(f"**{TITLE}**")
    with st.container(key="headbig"):
        st.title(TITLE)
    # session_state keeps the chat between reruns, one list per browser tab;
    # each turn is {"question": ..., "reply": None until the API answers}
    turns = st.session_state.setdefault("turns", [])
    presets_box(empty=not turns)
    st.chat_input(
        "Ask anything about SF and California building codes", key="typed", on_submit=save_typed
    )
    # one worker per tab sends its questions one at a time, in order; a click reruns the page
    # at once, and the request keeps running, so the rerun waits for it instead of asking again
    if "pool" not in st.session_state:
        st.session_state["pool"] = ThreadPoolExecutor(max_workers=1)
    for turn in turns:
        if turn["reply"] is None and "future" not in turn:
            turn["future"] = st.session_state["pool"].submit(ask_api, turn["question"])
    # every question first, each with an empty reply box, so a question asked while another is
    # answered shows at once; then fill the boxes in order, waiting where a reply is not back
    boxes = []
    for turn in turns:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        boxes.append(st.chat_message("assistant"))
    for i, (turn, box) in enumerate(zip(turns, boxes, strict=True)):
        with box:
            if turn["reply"] is None:
                with st.spinner("Searching and answering..."):
                    turn["reply"] = wait_for_reply(turn)
            try:
                show_reply(turn["reply"], key=f"m{i}", question=turn["question"])
            except Exception as error:  # a reply the page cannot draw; the others still show
                st.error(f"The page could not show this reply: {error!r}.")


if __name__ == "__main__":  # true when Streamlit runs this file as the page
    main()
