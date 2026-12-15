from agent.report_html import render_report_html


def test_html_export_renders_tables_and_annotations_and_escapes_raw_html():
    result = render_report_html(
        "# Report\n\n"
        "| Criterion | Count |\n|---|---|\n| Population | 2 🔵 *corrected from 3* |\n\n"
        "- 🟠 Crossref conflict\n\n"
        "<script>alert(1)</script>\n"
    )
    assert "<h1>Report</h1>" in result
    assert "<table>" in result
    assert 'class="corrected-marker"' in result
    assert "<em>corrected from 3</em>" in result
    assert 'class="review-marker"' in result
    assert "<script>" not in result
    assert "&lt;script&gt;" in result


def test_numbered_citations_link_in_first_appearance_order_without_changing_correction_notes():
    html = render_report_html(
        "Summary [W3, W1, W2]\n\n- Finding [W1] 🔵 *restored from \\[W3\\]*\n\n"
        "## References\n\n- A \\[W1\\]\n- B \\[W2\\]\n- C \\[W3\\]\n\n"
        "## Bibliography\n\n- Other \\[W4\\]\n"
    )
    for number, pid in enumerate(("W3", "W1", "W2"), 1):
        assert f'href="#ref-{pid}" title="{pid}">{number}</a>' in html
        assert html.count(f'id="ref-{pid}"') == 1
    assert html.index('id="ref-W3"') < html.index('id="ref-W1"') < html.index('id="ref-W2"')
    assert html.count('href="#ref-W1"') == 2
    assert 'class="corrected-marker"' in html and "restored from [W3]" in html
    assert "ref-W4" not in html and "Other [W4]" in html
