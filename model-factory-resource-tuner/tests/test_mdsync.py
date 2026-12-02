"""paper/scripts/mdsync.py: paper.md <-> sections/*.tex stays lossless."""
import importlib.util
import os

import pytest

PAPER = os.path.join(os.path.dirname(__file__), "..", "paper")
spec = importlib.util.spec_from_file_location("mdsync", os.path.join(PAPER, "scripts", "mdsync.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test_every_section_round_trips():
    for p in M.section_files():
        tex = M.read(p + ".tex")
        assert M.parse_md("<!-- file: x -->\n" + "\n".join(M.to_md_lines(tex)))["x"] == tex, p


def test_paper_md_matches_the_latex():
    assert M.read("paper.md") == M.to_md(M.section_files()), "run `make md` or `make sync` in paper/"


@pytest.mark.parametrize("md, tex", [
    ("see @sec:intro and @Tab:grid,fig:overview.", r"see \cref{sec:intro} and \Cref{tab:grid,fig:overview}."),
    ("as before [@flyte; @k8svpa].", r"as before \citep{flyte,k8svpa}."),
    ("*regret* is **cost**, 12% & up", r"\emph{regret} is \textbf{cost}, 12\% \& up"),
    ('the "dollars" here', r"the ``dollars'' here"),
    ("`ru_maxrss` and `emptyDir: {}`", r"\code{ru\_maxrss} and \code{emptyDir: \{\}}"),
    ("{{rTestPoolDec|stale}}% and {{codeSeenN}} pods", r"\rTestPoolDec\% and \codeSeenN{} pods"),
    ("$x_i$ costs \\$3, at 70\\,MiB", r"$x_i$ costs \$3, at 70\,MiB"),
    ("<https://example.org/a>", r"\url{https://example.org/a}"),
])
def test_inline(md, tex):
    assert M.tex_inline(md) == tex
    assert M.tex_inline(M.md_inline(tex)) == tex


def test_blocks():
    md = """# Results {#sec:results}
#### Intended use.
Text with a list:
1. **one** item
   that wraps
2. two

::: table [tbp] {#tab:grid}
```latex
\\centering\\small
```
The request grid, 17 cells.
```latex
\\begin{tabular}{@{}lr@{}}
a & b \\\\
\\end{tabular}
```
:::"""
    tex = M.parse_md("<!-- file: x -->\n" + md)["x"]
    assert tex == """\\section{Results}
\\label{sec:results}
\\paragraph{Intended use.}
Text with a list:
\\begin{enumerate}
  \\item \\textbf{one} item
  that wraps
  \\item two
\\end{enumerate}

\\begin{table}[tbp]
\\centering\\small
\\caption{The request grid, 17 cells.}
\\label{tab:grid}
\\begin{tabular}{@{}lr@{}}
a & b \\\\
\\end{tabular}
\\end{table}
"""
    assert "\n".join(M.to_md_lines(tex)) == md


def test_unknown_number_macro_is_an_error():
    with pytest.raises(M.Unsupported):
        M.tex_inline("{{rTestNoSuchArm}}")
