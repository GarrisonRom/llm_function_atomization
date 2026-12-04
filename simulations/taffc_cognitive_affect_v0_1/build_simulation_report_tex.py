#!/usr/bin/env python3
"""Convert the maintained simulation Markdown files to a pdflatex source.

The generated PDF is built separately with the project's MiKTeX/pdflatex
compiler helper. This script only generates the editable .tex source.
"""
from __future__ import annotations

import argparse
import html
import re
from html.parser import HTMLParser
from pathlib import Path

import markdown


HERE = Path(__file__).resolve().parent
SOURCES = [
    ("环境与任务定义", HERE / "README.md"),
    ("文献基线和模型", HERE / "LITERATURE_MODELS_20261127.md"),
    ("Baseline、结果和迭代反馈", HERE / "BASELINES_AND_RESULTS_20261127.md"),
    ("数学模型、实验合同与伪代码", HERE / "ITERATIVE_TUNING_DESIGN.md"),
    ("第八轮逐情景结果报告", HERE / "ROUND8_RESULTS_20261127.md"),
]
DEFAULT_OUTPUT = HERE / "TAFFC_SIMULATION_REPORT_20261127.tex"


class Node:
    def __init__(self, tag: str, attrs=None):
        self.tag = tag
        self.attrs = dict(attrs or [])
        self.children: list[Node | str] = []


class TreeParser(HTMLParser):
    VOID = {"br", "hr", "img", "meta", "input"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def tex_escape(text: str) -> str:
    mapping = {
        "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
        "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&",
        "_": r"\_\allowbreak{}", "/": r"/\allowbreak{}",
        "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
        "−": "-", "×": r"$\times$",
    }
    return "".join(mapping.get(ch, ch) for ch in text)


def tex_url(url: str) -> str:
    # hyperref accepts these escaped special characters in URL arguments.
    return (url.replace("\\", r"\textbackslash{}")
            .replace("%", r"\%")
            .replace("#", r"\#")
            .replace("_", r"\_")
            .replace("&", r"\&"))


def protect_markdown_code(source: str, code_map: dict[str, str]) -> str:
    fence_re = re.compile(
        r"(?ms)^(?P<indent> {0,3})(?P<fence>`{3,}|~{3,})[^\r\n]*\r?\n"
        r".*?^(?P=indent)(?P=fence)[ \t]*(?:\r?\n|$)"
    )

    def save_fence(match):
        token = f"SIMTEXCODEBLOCK{len(code_map):05d}TOKEN"
        body = match.group(0)
        first_newline = body.find("\n")
        last_line = re.search(r"(?m)^ {0,3}(?:`{3,}|~{3,})[ \t]*\r?$", body[first_newline + 1:])
        if last_line:
            code = body[first_newline + 1:first_newline + 1 + last_line.start()]
        else:
            code = body[first_newline + 1:]
        code_map[token] = code.rstrip("\r\n")
        return f"\n\n{token}\n\n"

    return fence_re.sub(save_fence, source)


def render_markdown(source: str, token_map: dict[str, tuple[str, str]], code_map: dict[str, str]) -> str:
    source = protect_markdown_code(source, code_map)
    inline_code_map: dict[str, str] = {}
    inline_re = re.compile(r"(?<!`)`+[^`\n]*`+(?!`)")

    def protect_inline_code(match):
        token = f"SIMTEXINLINECODE{len(inline_code_map):05d}TOKEN"
        raw = match.group(0)
        marker = re.match(r"`+", raw).group(0)
        inline_code_map[token] = raw[len(marker):-len(marker)]
        return token

    source = inline_re.sub(protect_inline_code, source)

    def protect_display(match):
        token = f"SIMTEXDISPLAYMATH{len(token_map):05d}TOKEN"
        token_map[token] = ("display", match.group(1).strip())
        return f"\n\n{token}\n\n"

    def protect_inline(match):
        token = f"SIMTEXINLINEMATH{len(token_map):05d}TOKEN"
        token_map[token] = ("inline", match.group(1).strip())
        return token

    source = re.sub(r"\\\[(.*?)\\\]", protect_display, source, flags=re.DOTALL)
    source = re.sub(r"\\\((.*?)\\\)", protect_inline, source, flags=re.DOTALL)
    for token, value in inline_code_map.items():
        source = source.replace(token, f"<code>{html.escape(value, quote=False)}</code>")
    rendered = markdown.markdown(source, extensions=["tables", "fenced_code", "sane_lists"])
    for token, formula in token_map.items():
        if formula[0] == "display":
            rendered = rendered.replace(f"<p>{token}</p>", f'<div class="tex-display">{token}</div>')
    for token, code in code_map.items():
        escaped = html.escape(code, quote=False)
        rendered = rendered.replace(
            f"<p>{token}</p>", f"<pre><code>{escaped}</code></pre>"
        )
    return rendered


def expand_tokens(text: str, token_map: dict[str, tuple[str, str]]) -> str:
    pattern = re.compile("|".join(re.escape(key) for key in sorted(token_map, key=len, reverse=True))) if token_map else None
    if pattern is None:
        return tex_escape(text)
    out = []
    last = 0
    for match in pattern.finditer(text):
        out.append(tex_escape(text[last:match.start()]))
        kind, formula = token_map[match.group(0)]
        if kind == "inline":
            formula = formula.replace(",", ",\\allowbreak ")
            out.append(f"\\({formula}\\)")
        else:
            out.append(f"\\[{formula}\\]")
        last = match.end()
    out.append(tex_escape(text[last:]))
    return "".join(out)


def render_inline(node: Node | str, token_map: dict[str, tuple[str, str]]) -> str:
    if isinstance(node, str):
        return expand_tokens(node, token_map)
    content = "".join(render_inline(child, token_map) for child in node.children)
    if node.tag in ("strong", "b"):
        return rf"\textbf{{{content}}}"
    if node.tag in ("em", "i"):
        return rf"\emph{{{content}}}"
    if node.tag == "code":
        raw_code = node_text(node).replace("×", "x")
        raw_code = re.sub(r"([A-Za-z0-9]{8})(?=[A-Za-z0-9])", r"\1SIMTEXBREAKTOKEN", raw_code)
        content = tex_escape(raw_code).replace("SIMTEXBREAKTOKEN", r"\allowbreak{}")
        content = re.sub(r"([,;/=+\-])", r"\1\\allowbreak{}", content)
        return rf"\texttt{{{content}}}"
    if node.tag == "a":
        href = node.attrs.get("href", "")
        if href.startswith(("https://", "http://", "mailto:")):
            content = content.replace(" ", r" \allowbreak{} ")
            return rf"\href{{{tex_url(href)}}}{{{content}}}"
        return content
    if node.tag == "br":
        return r"\newline{}"
    if node.tag == "sub":
        return rf"\textsubscript{{{content}}}"
    if node.tag == "sup":
        return rf"\textsuperscript{{{content}}}"
    if node.tag == "img":
        return expand_tokens(node.attrs.get("alt", ""), token_map)
    return content


def table_rows(node: Node):
    rows = []

    def visit(current):
        if isinstance(current, Node):
            if current.tag == "tr":
                rows.append([c for c in current.children if isinstance(c, Node) and c.tag in ("th", "td")])
            else:
                for child in current.children:
                    visit(child)
    visit(node)
    return rows


def render_table(node: Node, token_map: dict[str, tuple[str, str]]) -> str:
    rows = table_rows(node)
    ncols = max((len(row) for row in rows), default=0)
    if not ncols:
        return ""
    scores = [1.0] * ncols
    for row in rows:
        for j, cell in enumerate(row):
            raw = "".join(c if isinstance(c, str) else "".join(str(x) for x in c.children) for c in cell.children)
            scores[j] = max(scores[j], min(35.0, max(1, len(raw)) ** 0.45))
    scores = [max(0.55, s) for s in scores]
    total = sum(scores)
    table_ratio = max(0.78, 1.0 - 0.014 * ncols)
    widths = [table_ratio * s / total for s in scores]
    cols = "".join(r">{\raggedright\arraybackslash}p{" + f"{w:.4f}\\linewidth" + "}" for w in widths)

    def row_tex(row, header=False):
        cells = []
        for j in range(ncols):
            if j < len(row):
                value = "".join(render_inline(child, token_map) for child in row[j].children)
            else:
                value = ""
            cells.append(rf"\textbf{{{value}}}" if header else value)
        return " & ".join(cells) + r" \\" + "\n"

    out = [r"\begingroup\small\setlength{\tabcolsep}{3pt}",
           rf"\begin{{longtable}}{{@{{}}{cols}@{{}}}}", r"\toprule", row_tex(rows[0], True),
           r"\midrule", r"\endfirsthead", r"\toprule", row_tex(rows[0], True),
           r"\midrule", r"\endhead"]
    for row in rows[1:]:
        out.append(row_tex(row))
    out.extend([r"\bottomrule", r"\end{longtable}", r"\endgroup", ""])
    return "\n".join(out)


def render_list(node: Node, token_map: dict[str, tuple[str, str]]) -> str:
    env = "enumerate" if node.tag == "ol" else "itemize"
    out = [rf"\begin{{{env}}}"]
    for item in (child for child in node.children if isinstance(child, Node) and child.tag == "li"):
        out.append(r"\item ")
        inline_parts = []
        nested_parts = []
        for child in item.children:
            if isinstance(child, Node) and child.tag in ("ul", "ol"):
                nested_parts.append(render_list(child, token_map))
            elif isinstance(child, Node) and child.tag == "p":
                inline_parts.append("".join(render_inline(c, token_map) for c in child.children))
            elif isinstance(child, Node) and child.tag in ("pre", "table", "blockquote"):
                nested_parts.append(render_block(child, token_map))
            else:
                inline_parts.append(render_inline(child, token_map))
        out.append(" ".join(part for part in inline_parts if part))
        out.extend(nested_parts)
    out.append(rf"\end{{{env}}}")
    return "\n".join(out) + "\n"


def render_block(node: Node, token_map: dict[str, tuple[str, str]]) -> str:
    tag = node.tag
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = int(tag[1])
        command = {1: "section", 2: "subsection", 3: "subsubsection", 4: "paragraph", 5: "subparagraph", 6: "subparagraph"}[level]
        content = "".join(render_inline(child, token_map) for child in node.children)
        # The Markdown sources already prefix headings with their local numbers;
        # the LaTeX section counters provide the single report-wide numbering.
        content = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s+", "", content)
        return rf"\{command}{{{content}}}" + "\n"
    if tag == "p":
        content = "".join(render_inline(child, token_map) for child in node.children)
        return content + "\n\n" if content.strip() else ""
    if tag == "pre":
        content = "".join(node_text(child) for child in node.children).rstrip("\n")
        return "\\begin{Verbatim}\n" + content + "\n\\end{Verbatim}\n"
    if tag == "table":
        return render_table(node, token_map)
    if tag == "div" and node.attrs.get("class") == "tex-display":
        raw = node_text(node).strip()
        kind, formula = token_map[raw]
        return f"\\[{formula}\\]\n"
    if tag in ("ul", "ol"):
        return render_list(node, token_map)
    if tag == "blockquote":
        content = "".join(render_block(child, token_map) if isinstance(child, Node) and child.tag in ("p", "ul", "ol")
                          else render_inline(child, token_map) for child in node.children)
        return "\\begin{quote}\n" + content + "\\end{quote}\n"
    if tag == "hr":
        return "\\medskip\\noindent\\rule{\\linewidth}{0.4pt}\\medskip\n"
    if tag in ("div", "section", "main"):
        return "".join(render_block(child, token_map) for child in node.children if isinstance(child, Node))
    if tag in ("thead", "tbody", "tr", "td", "th"):
        return ""
    return "".join(render_block(child, token_map) if isinstance(child, Node)
                    else expand_tokens(child, token_map) for child in node.children)


def node_text(node: Node | str) -> str:
    if isinstance(node, str):
        return node
    return "".join(node_text(child) for child in node.children)


def markdown_to_latex(source: str) -> str:
    token_map: dict[str, tuple[str, str]] = {}
    code_map: dict[str, str] = {}
    html_text = render_markdown(source, token_map, code_map)
    parser = TreeParser()
    parser.feed(html_text)
    return "".join(render_block(child, token_map) if isinstance(child, Node)
                    else expand_tokens(child, token_map) for child in parser.root.children)


def build_tex(output: Path):
    missing = [path for _, path in SOURCES if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing source Markdown: " + ", ".join(map(str, missing)))
    preamble = r"""\documentclass[UTF8,11pt,a4paper]{ctexart}
\ctexset{punct=plain}
\usepackage[margin=22mm,headheight=15pt]{geometry}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{booktabs,longtable,array}
\usepackage[table]{xcolor}
\usepackage{fvextra}
\usepackage{enumitem}
\usepackage{hyperref}
\setlength{\parskip}{0.35em}
\setlength{\parindent}{2em}
\setlength{\emergencystretch}{5em}
\sloppy
\setlength{\LTpre}{0.5em}
\setlength{\LTpost}{0.8em}
\setlength{\tabcolsep}{2.5pt}
\setlength{\extrarowheight}{1.5pt}
\newcommand{\ReportClearPage}{\par\ifdim\pagetotal>0pt\clearpage\fi}
\setlist[itemize]{leftmargin=2em,itemsep=0.2em,topsep=0.25em}
\setlist[enumerate]{leftmargin=2.2em,itemsep=0.2em,topsep=0.25em}
\fvset{fontsize=\footnotesize,breaklines=true,breakanywhere=true}
\hypersetup{colorlinks=true,linkcolor=blue!45!black,urlcolor=blue!55!black,citecolor=blue!45!black}
\title{认知—情感机制仿真：文献基线、实验结果与调优记录}
\author{本地研究记录}
\date{2026年11月27日}
\begin{document}
\maketitle
\begin{abstract}
本报告汇集本地 TAFFC 合成仿真环境、文献 baseline、各轮实验结果、数学模型与逐情景调优设计。文中通过率均属于明确规定的合成环境；历史 proxy 的用途、额外假设及适用限制均在正文说明。
\end{abstract}
\clearpage
\tableofcontents
\ReportClearPage
"""
    chunks = [preamble]
    for index, (label, source) in enumerate(SOURCES):
        if index:
            chunks.append("\\ReportClearPage\n")
        chunks.append(f"% Source: {source.name}\n")
        chunks.append(markdown_to_latex(source.read_text(encoding="utf-8-sig")))
        chunks.append("\n")
    chunks.append("\\end{document}\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(chunks), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = build_tex(args.out.resolve())
    print(f"Generated {result} ({result.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
