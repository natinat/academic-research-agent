"""Render the final Markdown as a standalone HTML reading copy."""

import re

import mistune


class _ReportRenderer(mistune.HTMLRenderer):
    def text(self, text: str) -> str:
        return (super().text(text)
                .replace("🔵", '<span class="corrected-marker">🔵</span>')
                .replace("🟠", '<span class="review-marker">🟠</span>'))


def _link_citations(body: str) -> str:
    """Number only report citations with a matching list entry, leaving audit notes alone."""
    content, heading, rest = body.partition("<h2>References</h2>")
    if not heading:
        return body
    references, next_heading, tail = rest.partition("<h2>")
    entries = {}
    for item in re.findall(r"<li>.*?</li>", references, re.S):
        ids = re.findall(r"\[(W\d+)\]", item)
        if len(ids) != 1 or ids[0] in entries:
            return body
        entries[ids[0]] = item
    if not entries:
        return body

    numbers = {}

    def citation(match):
        links = []
        for pid in match[1].split(", "):
            if pid in entries:
                number = numbers.setdefault(pid, len(numbers) + 1)
                links.append(f'<a href="#ref-{pid}" title="{pid}">{number}</a>')
            else:
                links.append(pid)
        return "[" + ", ".join(links) + "]"

    # Writer citations end a statement, immediately before any blue correction note.
    content = re.sub(r'\[(W\d+(?:, W\d+)*)\](?=</(?:li|p)>| <span class="corrected-marker">)',
                     citation, content)
    for pid in entries:
        numbers.setdefault(pid, len(numbers) + 1)
    ordered = [
        f'<li id="ref-{pid}"><strong>[{number}]</strong> {entries[pid][4:]}'
        for pid, number in numbers.items()
    ]
    references = references[:references.index("<li>")] + "\n".join(ordered) + references[references.rindex("</li>") + 5:]
    return content + heading + references + next_heading + tail


def render_report_html(markdown: str) -> str:
    """Render tables and lists while escaping raw HTML from the report."""
    markdown_to_html = mistune.create_markdown(
        renderer=_ReportRenderer(escape=True), plugins=["table"],
    )
    body = _link_citations(markdown_to_html(markdown))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Preliminary Literature Exploration Report</title>
<style>
:root {{ font-family: system-ui, sans-serif; color: #172734; background: #f1f5f8; }}
body {{ margin: 0; line-height: 1.55; }}
main {{ max-width: 780px; margin: 32px auto; padding: 32px 40px;
        background: white; border: 1px solid #d6e0e7; overflow-wrap: anywhere; }}
h1 {{ font-size: 1.9rem; line-height: 1.2; margin-top: 0; }}
h2 {{ font-size: 1.2rem; margin-top: 1.6em; }}
main > ul > li + li, main > ol > li + li {{ margin-top: .5em; }}
a {{ color: #155e9d; text-underline-offset: .15em; }}
li[id^="ref-"] {{ list-style: none; scroll-margin-top: 1em; }}
li:target {{ outline: 2px solid #3475ab; outline-offset: 3px; }}
td .corrected-marker + em {{ display: block; font-size: .9em; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ text-align: left; vertical-align: top; padding: .45em .6em;
          border-bottom: 1px solid #d6e0e7; }}
th {{ background: #edf2f6; }}
/* Reserve space for the coverage target while allowing correction notes to wrap. */
tr > :nth-child(3):last-child {{ width: 7em; }}
tr > :nth-child(3):last-child:not(:has(.corrected-marker)) {{ white-space: nowrap; }}
tr > :nth-child(2):nth-last-child(2) {{ width: 28%; }}
blockquote {{ margin-left: 0; padding-left: .8em; border-left: 3px solid #9aabba; }}
.corrected-marker, :is(p, li, td):has(.corrected-marker) {{ background: #deeeff; color: #124787; }}
.review-marker, :is(p, li, td):has(.review-marker) {{ background: #fff0d6; color: #713c05; }}
@media (max-width: 650px) {{
    main {{ margin: 0; padding: 16px; }}
    main > ul {{ padding-left: 1.3em; }}
    th, td {{ font-size: .875rem; padding: .45em .3em; }}
    tr > :nth-child(3):last-child {{ width: 6em; }}
    tr > :nth-child(2):nth-last-child(2) {{ width: 34%; }}
}}
@media print {{ main {{ margin: 0; padding: 0; border: 0; }} }}
</style>
</head>
<body>
<main>
{body}</main>
</body>
</html>
"""
