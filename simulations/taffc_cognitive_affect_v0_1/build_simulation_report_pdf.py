#!/usr/bin/env python3
"""Build an optional ReportLab preview from the simulation's maintained Markdown.

Usage:
  .venv/Scripts/python.exe build_simulation_report_pdf.py

The canonical TAFFC_SIMULATION_REPORT_20261127.pdf is generated from the
maintained TeX source with MiKTeX/pdflatex. This optional preview uses a distinct
filename so it cannot overwrite the TeX-compiled report.
Markdown is rendered locally with Python-Markdown and ReportLab; external links
remain clickable, while relative links appear as readable link labels.
"""
from __future__ import annotations

import argparse
import html
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import markdown
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    LongTable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = [
    ("环境与任务定义", HERE / "README.md"),
    ("文献基线和模型", HERE / "LITERATURE_MODELS_20261127.md"),
    ("Baseline、结果和迭代反馈", HERE / "BASELINES_AND_RESULTS_20261127.md"),
    ("数学模型、实验合同与伪代码", HERE / "ITERATIVE_TUNING_DESIGN.md"),
    ("第八轮逐情景结果报告", HERE / "ROUND8_RESULTS_20261127.md"),
]
DEFAULT_OUTPUT = HERE / "TAFFC_SIMULATION_REPORT_20261127_REPORTLAB_PREVIEW.pdf"


@dataclass
class Node:
    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    children: list["Node | str"] = field(default_factory=list)


class TreeParser(HTMLParser):
    VOID = {"br", "hr", "img", "meta", "input"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, dict(attrs)))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


GREEK = {
    "\\eta": "η", "\\kappa": "κ", "\\tau": "τ", "\\pi": "π",
    "\\delta": "δ", "\\alpha": "α", "\\gamma": "γ", "\\rho": "ρ",
    "\\epsilon": "ε", "\\mu": "μ", "\\lambda": "λ", "\\theta": "θ",
    "\\phi": "φ", "\\nu": "ν", "\\omega": "ω", "\\sigma": "σ",
    "\\xi": "ξ", "\\beta": "β", "\\in": "∈", "\\le": "≤",
    "\\ge": "≥", "\\approx": "≈", "\\times": "×", "\\cdot": "·",
    "\\infty": "∞", "\\mathbb{R}": "ℝ", "\\mathbf{1}": "1",
    "\\mathbf{x}": "x", "\\mathbf{g}": "g", "\\Delta": "Δ",
}
SUBSCRIPT = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
SUBSCRIPT_LETTERS = str.maketrans({"a": "ₐ", "e": "ₑ", "i": "ᵢ", "j": "ⱼ",
    "k": "ₖ", "l": "ₗ", "m": "ₘ", "n": "ₙ", "o": "ₒ", "p": "ₚ",
    "r": "ᵣ", "s": "ₛ", "t": "ₜ", "u": "ᵤ", "v": "ᵥ", "x": "ₓ"})
SUPERSCRIPT = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")


def formula_to_text(value: str) -> str:
    """Convert common TeX notation to a compact, legible Unicode formula line."""
    s = value.strip()
    s = s.replace("\\[", "").replace("\\]", "").replace("\\(", "").replace("\\)", "")
    if s.startswith("["):
        s = s[1:]
    if s.endswith("]"):
        s = s[:-1]
    s = re.sub(r"\\tag\{[^{}]*\}|\\label\{[^{}]*\}", "", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\quad", "   ").replace("\\qquad", "   ").replace("\\,", " ")
    s = s.replace("\\displaystyle", "").replace("\\limits", "")
    s = expand_tex_fractions(s)
    s = s.replace("\\operatorname{clip}", "clip").replace("\\operatorname{CategoricalInverseCDF}", "CategoricalInverseCDF")
    s = s.replace("\\operatorname{mean}", "mean").replace("\\arg\\max", "arg max")
    s = s.replace("\\max", "max").replace("\\min", "min").replace("\\exp", "exp")
    s = s.replace("\\sum", "Σ").replace("\\prod", "Π")
    s = s.replace("\\cdot", "·").replace("\\times", "×")
    s = s.replace("\\to", "→").replace("\\in", "∈").replace("\\le", "≤").replace("\\ge", "≥")
    s = s.replace("\\ne", "≠").replace("\\approx", "≈").replace("\\infty", "∞")
    for old, new in sorted(GREEK.items(), key=lambda x: -len(x[0])):
        s = s.replace(old, new)
    s = re.sub(r"([α-ωΑ-Ω])(?=(?:max|min|clip|exp|Σ|Π)\b)", r"\1 ", s)
    s = re.sub(r"\\begin\{aligned\}|\\end\{aligned\}|\\begin\{array\}.*?\\end\{array\}", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathcal|mathsf|mathbf|mathbb|operatorname)\{([^{}]*)\}", r"\1", s)
    # Use explicit ASCII indices: the chosen Chinese font lacks Unicode subscripts.
    s = re.sub(r"_\{([^{}]+)\}", lambda m: f"_({m.group(1)})", s)
    s = re.sub(r"\^\{([^{}]+)\}", lambda m: f"^({m.group(1)})", s)
    s = s.replace("\\\\", "     ").replace("&", " ")
    s = s.replace("\\{", "{").replace("\\}", "}")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def read_tex_group(text: str, start: int) -> tuple[str, int]:
    """Read one balanced {...} group starting at an opening brace."""
    if start >= len(text) or text[start] != "{":
        return "", start
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start+1:index], index+1
    return text[start+1:], len(text)


def read_tex_atom(text: str, start: int) -> tuple[str, int]:
    """Read a braced TeX group or one unbraced TeX atom."""
    while start < len(text) and text[start].isspace():
        start += 1
    if start < len(text) and text[start] == "{":
        return read_tex_group(text, start)
    if start < len(text) and text[start] == "\\":
        match = re.match(r"\\[A-Za-z]+", text[start:])
        if match:
            return match.group(0), start + len(match.group(0))
    if start < len(text):
        return text[start], start + 1
    return "", start


def expand_tex_fractions(text: str) -> str:
    """Expand nested \u005cfrac{numerator}{denominator} groups into a readable ratio."""
    while True:
        matches = [(text.find(command), command) for command in ("\\dfrac", "\\tfrac", "\\frac")]
        matches = [(i, command) for i, command in matches if i >= 0]
        if not matches:
            return text
        at, command = min(matches)
        numerator_start = at + len(command)
        numerator, after_numerator = read_tex_atom(text, numerator_start)
        denominator, after_denominator = read_tex_atom(text, after_numerator)
        if after_numerator == numerator_start or after_denominator == after_numerator:
            return text.replace(command, "frac", 1)
        replacement = f"({expand_tex_fractions(numerator)})/({expand_tex_fractions(denominator)})"
        text = text[:at] + replacement + text[after_denominator:]


def inline_text_with_math(text: str) -> str:
    """Escape normal text and convert inline \u005c(...\u005c) formula spans."""
    pieces = re.split(r"(\\\(.*?\\\))", text, flags=re.DOTALL)
    out = []
    for piece in pieces:
        if piece.startswith("\\(") and piece.endswith("\\)"):
            out.append(f'<font name="ReportCode">{html.escape(formula_to_text(piece))}</font>')
        else:
            out.append(html.escape(piece, quote=False))
    return "".join(out)


def plain_text(node: Node | str) -> str:
    if isinstance(node, str):
        return node
    if node.tag in ("br",):
        return "\n"
    return "".join(plain_text(x) for x in node.children)


def inline_markup(node: Node | str) -> str:
    if isinstance(node, str):
        return inline_text_with_math(node)
    content = "".join(inline_markup(x) for x in node.children)
    if node.tag in ("strong", "b"):
        return f"<b>{content}</b>"
    if node.tag in ("em", "i"):
        return f"<i>{content}</i>"
    if node.tag == "code":
        return f'<font name="ReportCode">{content}</font>'
    if node.tag == "a":
        href = node.attrs.get("href", "")
        if href.startswith(("https://", "http://", "mailto:")):
            return f'<link href="{html.escape(href, quote=True)}" color="#176B87">{content}</link>'
        return content
    if node.tag in ("sub", "sup"):
        return f"<{node.tag}>{content}</{node.tag}>"
    if node.tag == "br":
        return "<br/>"
    return content


def register_fonts():
    winfonts = Path("C:/Windows/Fonts")
    candidates = [
        ("ReportCJK", winfonts / "Deng.ttf"),
        ("ReportCJK-Bold", winfonts / "Dengb.ttf"),
        ("ReportCode", winfonts / "Deng.ttf"),
    ]
    for name, path in candidates:
        if not path.exists():
            raise FileNotFoundError(f"Required Chinese PDF font not found: {path}")
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily("ReportCJK", normal="ReportCJK", bold="ReportCJK-Bold",
                                  italic="ReportCJK", boldItalic="ReportCJK-Bold")


def make_styles():
    base = getSampleStyleSheet()
    return {
        "body": ParagraphStyle("BodyCN", parent=base["BodyText"], fontName="ReportCJK",
            fontSize=8.6, leading=13.2, textColor=colors.HexColor("#243247"),
            spaceAfter=6, wordWrap="CJK", allowWidows=0, allowOrphans=0),
        "h1": ParagraphStyle("H1CN", fontName="ReportCJK-Bold", fontSize=19, leading=25,
            textColor=colors.HexColor("#142B45"), spaceBefore=2, spaceAfter=14,
            keepWithNext=True, wordWrap="CJK"),
        "h2": ParagraphStyle("H2CN", fontName="ReportCJK-Bold", fontSize=14, leading=19,
            textColor=colors.HexColor("#164E70"), spaceBefore=14, spaceAfter=7,
            keepWithNext=True, wordWrap="CJK"),
        "h3": ParagraphStyle("H3CN", fontName="ReportCJK-Bold", fontSize=11, leading=15,
            textColor=colors.HexColor("#2F657F"), spaceBefore=10, spaceAfter=5,
            keepWithNext=True, wordWrap="CJK"),
        "table": ParagraphStyle("TableCN", fontName="ReportCJK", fontSize=7.3, leading=10,
            textColor=colors.HexColor("#243247"), wordWrap="CJK", spaceAfter=0),
        "table_head": ParagraphStyle("TableHeadCN", fontName="ReportCJK-Bold", fontSize=7.4,
            leading=10, textColor=colors.white, wordWrap="CJK", spaceAfter=0),
        "code": ParagraphStyle("CodeCN", fontName="ReportCode", fontSize=7.2, leading=9.5,
            textColor=colors.HexColor("#1C3348"), backColor=colors.HexColor("#F2F5F8"),
            borderColor=colors.HexColor("#DCE4EA"), borderWidth=.4, borderPadding=7,
            leftIndent=3, rightIndent=3, spaceBefore=3, spaceAfter=9, wordWrap="CJK"),
        "formula": ParagraphStyle("FormulaCN", fontName="ReportCode", fontSize=8.2, leading=12,
            textColor=colors.HexColor("#173B57"), backColor=colors.HexColor("#F0F5F8"),
            borderColor=colors.HexColor("#C9D9E4"), borderWidth=.6, borderPadding=8,
            leftIndent=3, rightIndent=3, spaceBefore=5, spaceAfter=9, wordWrap="CJK"),
        "quote": ParagraphStyle("QuoteCN", fontName="ReportCJK", fontSize=8.4, leading=12.5,
            textColor=colors.HexColor("#40566D"), leftIndent=9, rightIndent=8,
            borderColor=colors.HexColor("#9EB7C8"), borderWidth=0, borderPadding=5,
            backColor=colors.HexColor("#F4F7F9"), spaceBefore=4, spaceAfter=8, wordWrap="CJK"),
        "bullet": ParagraphStyle("BulletCN", fontName="ReportCJK", fontSize=8.6, leading=13,
            leftIndent=15, firstLineIndent=-9, spaceAfter=3, wordWrap="CJK"),
        "title": ParagraphStyle("TitleCN", fontName="ReportCJK-Bold", fontSize=25, leading=34,
            alignment=TA_CENTER, textColor=colors.HexColor("#142B45"), spaceAfter=14,
            wordWrap="CJK"),
        "subtitle": ParagraphStyle("SubtitleCN", fontName="ReportCJK", fontSize=12, leading=19,
            alignment=TA_CENTER, textColor=colors.HexColor("#47647D"), spaceAfter=8,
            wordWrap="CJK"),
        "small": ParagraphStyle("SmallCN", fontName="ReportCJK", fontSize=8, leading=12,
            alignment=TA_CENTER, textColor=colors.HexColor("#617789"), wordWrap="CJK"),
        "toc": ParagraphStyle("TOCCN", fontName="ReportCJK", fontSize=8.7, leading=13,
            leftIndent=14, firstLineIndent=-14, spaceBefore=2, wordWrap="CJK"),
        "toc1": ParagraphStyle("TOC1CN", fontName="ReportCJK-Bold", fontSize=10, leading=15,
            leftIndent=0, firstLineIndent=0, spaceBefore=6, wordWrap="CJK"),
    }


class SimulationDoc(BaseDocTemplate):
    def __init__(self, path, **kwargs):
        super().__init__(str(path), pagesize=A4, **kwargs)
        frame = Frame(42, 46, A4[0]-84, A4[1]-91, id="normal", leftPadding=0,
                      rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=self.decorate)])
        self._toc_counter = 0

    def beforeDocument(self):
        self._toc_counter = 0

    def decorate(self, canvas, doc):
        canvas.saveState()
        width, height = A4
        if doc.page > 2:
            canvas.setStrokeColor(colors.HexColor("#D7E0E7"))
            canvas.setLineWidth(.5)
            canvas.line(42, height-31, width-42, height-31)
            canvas.setFont("ReportCJK", 7.5)
            canvas.setFillColor(colors.HexColor("#657A8C"))
            canvas.drawString(42, height-24, "TAFFC 认知—情感仿真 | 文献基线、实验结果与调优记录")
            canvas.line(42, 34, width-42, 34)
            canvas.drawString(42, 21, "本地实验记录 · 2026-11-27")
            canvas.drawRightString(width-42, 21, f"第 {doc.page} 页")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        style_name = flowable.style.name
        level = {"H1CN": 0, "H2CN": 1, "H3CN": 2}.get(style_name)
        if level is None:
            return
        text_value = flowable.getPlainText()
        if text_value.strip() == "目录":
            return
        key = f"sim-toc-{self._toc_counter}"
        self._toc_counter += 1
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text_value[:100], key, level=level, closed=(level > 0))
        self.notify("TOCEntry", (level, text_value, self.page, key))


def extract_table_rows(node: Node):
    rows = []
    def walk(n):
        if isinstance(n, Node):
            if n.tag == "tr":
                cells = [x for x in n.children if isinstance(x, Node) and x.tag in ("th", "td")]
                rows.append(cells)
            else:
                for child in n.children:
                    walk(child)
    walk(node)
    return rows


def render_table(node: Node, styles, avail_width):
    rows = extract_table_rows(node)
    if not rows:
        return []
    ncols = max(len(r) for r in rows)
    if ncols == 0:
        return []
    widths_score = [1.0] * ncols
    for cells in rows:
        for j, cell in enumerate(cells):
            content = re.sub(r"\s+", " ", plain_text(cell)).strip()
            # Limit overly long descriptions so compact columns do not swallow the page.
            widths_score[j] = max(widths_score[j], min(30.0, len(content) ** .55))
    minimum = min(42.0, avail_width / ncols)
    raw = [max(minimum, s) for s in widths_score]
    total = sum(raw)
    widths = [x * avail_width / total for x in raw]
    data = []
    for ri, cells in enumerate(rows):
        row = []
        for j in range(ncols):
            if j >= len(cells):
                row.append(Paragraph("", styles["table"]))
                continue
            cell = cells[j]
            txt = inline_markup(cell)
            style = styles["table_head"] if cell.tag == "th" or ri == 0 else styles["table"]
            row.append(Paragraph(txt, style))
        data.append(row)
    table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT", splitByRow=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#245B78")),
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#CBD6DE")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")]),
    ]))
    return [Spacer(1, 3), table, Spacer(1, 8)]


def formula_block(node: Node, styles):
    raw = plain_text(node).replace("\n", " ").strip()
    converted = formula_to_text(raw)
    if len(converted) <= 240:
        return Paragraph(html.escape(converted), styles["formula"])
    # Preserve long derivations without silently clipping them.
    lines = [formula_to_text(x) for x in plain_text(node).splitlines() if x.strip()]
    return Preformatted("\n".join(lines), styles["code"], maxLineLength=95,
                        splitChars=" \t,;:/|+-=()[]")


def render_markdown_source(source_text: str) -> str:
    """Protect TeX spans from Markdown's escape/link parser, then render them."""
    display_formulas: dict[str, str] = {}

    def replace_display(match):
        token = f"SIMULATIONDISPLAYMATH{len(display_formulas):04d}TOKEN"
        display_formulas[token] = formula_to_text(match.group(1))
        return f"\n\n{token}\n\n"

    protected = re.sub(r"\\\[(.*?)\\\]", replace_display, source_text, flags=re.DOTALL)
    protected = re.sub(r"\\\((.*?)\\\)",
        lambda m: f"<code>{html.escape(formula_to_text(m.group(1)))}</code>", protected, flags=re.DOTALL)
    rendered = markdown.markdown(protected, extensions=["tables", "fenced_code", "sane_lists"])
    for token, formula in display_formulas.items():
        replacement = f'<div class="math-display">{html.escape(formula)}</div>'
        rendered = rendered.replace(f"<p>{token}</p>", replacement)
    return rendered


def convert_html_to_flowables(html_text: str, styles, avail_width):
    parser = TreeParser()
    parser.feed(html_text)
    out = []
    list_stack = []

    def append_block(node: Node):
        tag = node.tag
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            style = styles["h1"] if level <= 1 else styles["h2"] if level == 2 else styles["h3"]
            out.append(Paragraph(inline_markup(node), style))
        elif tag == "p":
            raw = plain_text(node)
            stripped = raw.strip()
            is_latex_display = (stripped.startswith(("\\[", "[")) and
                any(token in stripped for token in ("\\eta", "\\pi", "\\frac", "\\sum", "\\operatorname", "\\delta", "\\gamma", "\\theta", "\\mathbf")))
            if is_latex_display:
                out.append(formula_block(node, styles))
            else:
                out.append(Paragraph(inline_markup(node), styles["body"]))
        elif tag == "pre":
            value = plain_text(node).rstrip("\n")
            if value.strip().startswith("\\["):
                out.append(formula_block(node, styles))
            else:
                escaped = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                out.append(Preformatted(escaped, styles["code"], maxLineLength=100,
                                        splitChars=" \t,;:/|+-=()[]"))
        elif tag == "table":
            out.extend(render_table(node, styles, avail_width))
        elif tag == "div" and node.attrs.get("class") == "math-display":
            out.append(Paragraph(html.escape(plain_text(node)), styles["formula"]))
        elif tag in ("ul", "ol"):
            ordered = tag == "ol"
            items = [x for x in node.children if isinstance(x, Node) and x.tag == "li"]
            for i, item in enumerate(items, 1):
                content = "".join(inline_markup(c) for c in item.children if not isinstance(c, Node) or c.tag not in ("ul", "ol"))
                bullet = f"{i}." if ordered else "•"
                out.append(Paragraph(f"{bullet} {content}", styles["bullet"]))
                for nested in (c for c in item.children if isinstance(c, Node) and c.tag in ("ul", "ol")):
                    append_block(nested)
            out.append(Spacer(1, 2))
        elif tag == "blockquote":
            for child in node.children:
                if isinstance(child, Node) and child.tag == "p":
                    p = Paragraph(inline_markup(child), styles["quote"])
                    box = Table([[p]], colWidths=[avail_width])
                    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F4F7F9")),
                        ("BOX", (0, 0), (-1, -1), .5, colors.HexColor("#9EB7C8")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
                    out.extend([box, Spacer(1, 5)])
        elif tag == "hr":
            line = Table([[""]], colWidths=[avail_width], rowHeights=[1])
            line.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,-1), colors.HexColor("#D6E0E7"))]))
            out.extend([Spacer(1, 4), line, Spacer(1, 8)])
        elif tag in ("div", "section", "main"):
            for child in node.children:
                if isinstance(child, Node):
                    append_block(child)

    for child in parser.root.children:
        if isinstance(child, Node):
            append_block(child)
    return out


def build_pdf(output: Path):
    register_fonts()
    styles = make_styles()
    missing = [path for _, path in SOURCES if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing source Markdown: " + ", ".join(map(str, missing)))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    doc = SimulationDoc(output, title="TAFFC 认知—情感仿真：文献基线与实验报告",
                        author="本地研究记录", subject="文献 baseline、仿真实验、数学模型及调优结果")
    story = [Spacer(1, 105),
        Paragraph("认知—情感机制仿真", styles["title"]),
        Paragraph("文献 baseline、逐情景诊断、单步干预与迭代调优", styles["subtitle"]),
        Spacer(1, 15),
        Paragraph("阶段性实验汇编 · 本地版本", styles["small"]),
        Paragraph("2026 年 11 月 27 日", styles["small"]),
        Spacer(1, 48)]
    cover_text = ("本报告整合仿真环境定义、实际运行的文献方法、首至第八轮比较、数学模型、"
                  "种子和逐情景反馈。报告中的通过率属于指定合成环境；历史 proxy 用法及其假设均在正文说明。")
    story.append(Paragraph(cover_text, styles["quote"]))
    story.extend([Spacer(1, 20), PageBreak(), Paragraph("目录", styles["h1"])])
    toc = TableOfContents()
    toc.levelStyles = [styles["toc1"], styles["toc"], styles["toc"]]
    toc.dotsMinLevel = 0
    story.extend([toc, PageBreak()])

    avail_width = A4[0] - 84
    for index, (label, source) in enumerate(SOURCES):
        if index:
            story.append(PageBreak())
        text = source.read_text(encoding="utf-8-sig")
        rendered = render_markdown_source(text)
        story.extend(convert_html_to_flowables(rendered, styles, avail_width))
    doc.multiBuild(story)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    path = build_pdf(args.out.resolve())
    print(f"Built {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
