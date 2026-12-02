"""Keep paper.md (the editing copy of the paper) and sections/*.tex in sync.

    python scripts/mdsync.py to-tex [--force]   paper.md -> sections/*.tex
    python scripts/mdsync.py to-md  [--force]   sections/*.tex -> paper.md (also refreshes the numbers shown)
    python scripts/mdsync.py check              exit 1 unless the two agree and the round trip is stable

The LaTeX sections stay what the PDF (main.tex) and the HTML report (to_html.py) are built from; paper.md is a
lossless rendering of them in a small Markdown dialect, so an edit in either place can be carried to the other.
The dialect is documented at the top of paper.md (HEADER below). Anything it has no syntax for stays LaTeX:
inline commands pass through untouched, and environments other than lists, figures, tables and the abstract
become ```latex blocks.

.mdsync.json records the hash of every file as of the last sync. A sync refuses to overwrite a file that changed
since then (it would lose that edit) unless --force is given.
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MD = os.path.join(HERE, "paper.md")
STATE = os.path.join(HERE, ".mdsync.json")


def read(p):
    with open(os.path.join(HERE, p)) as f:
        return f.read()


def section_files():
    return re.findall(r"\\input\{(sections/[^}]+)\}", read("main.tex"))


def numbers():
    """The number macros the tables script generates (generated/num_*.tex): name -> value."""
    out = {}
    for f in sorted(os.listdir(os.path.join(HERE, "generated"))):
        if f.startswith("num_") and f.endswith(".tex"):
            out.update(re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", read(f"generated/{f}"), re.M))
    return out


NUM = numbers()
LABEL = r"[a-z]+:[A-Za-z0-9-]+"
CODE_ESC = "_{}#%&$"


class Unsupported(ValueError):
    pass


def group(s, i):
    """s[i] == '{': the index just past its matching '}' (escaped braces do not count)."""
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        depth += {"{": 1, "}": -1}.get(c, 0)
        j += 1
        if depth == 0:
            return j
    raise Unsupported(f"unbalanced braces: {s[i:i + 60]!r}")


# ── LaTeX -> Markdown, inline ───────────────────────────────────────────
def md_inline(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "$":
            j = i + 1
            while j < len(s) and not (s[j] == "$" and s[j - 1] != "\\"):
                j += 1
            out.append(s[i:j + 1])
            i = j + 1
        elif c == "\\":
            m = re.match(r"\\([A-Za-z]+)", s[i:])
            if not m:
                pair = s[i:i + 2]
                out.append({"\\%": "%", "\\&": "&"}.get(pair, pair))
                i += 2
                continue
            name, k = m.group(1), i + len(m.group(0))
            arg = k < len(s) and s[k] == "{"
            if name == "code" and arg:
                e = group(s, k)
                body = s[k + 1:e - 1]
                if re.fullmatch(r"(?:[^\\`{}]|\\[" + re.escape(CODE_ESC) + r"])*", body):
                    out.append("`" + re.sub(r"\\(.)", r"\1", body) + "`")
                else:
                    out.append(s[i:e])
                i = e
            elif name in ("emph", "textbf") and arg:
                e = group(s, k)
                body = md_inline(s[k + 1:e - 1])
                mark = "*" if name == "emph" else "**"
                out.append(mark + body + mark)
                i = e
            elif name == "citep" and arg:
                e = group(s, k)
                out.append("[" + "; ".join("@" + x.strip() for x in s[k + 1:e - 1].split(",")) + "]")
                i = e
            elif name in ("cref", "Cref") and arg:
                e = group(s, k)
                keys = [x.strip() for x in s[k + 1:e - 1].split(",")]
                if not all(re.fullmatch(LABEL, x) for x in keys):
                    raise Unsupported(f"label {keys}")
                if name == "Cref":
                    keys[0] = keys[0][0].upper() + keys[0][1:]
                out.append("@" + ",".join(keys))
                i = e
            elif name == "url" and arg:
                e = group(s, k)
                out.append("<" + s[k + 1:e - 1] + ">")
                i = e
            elif name in NUM:
                if s[k:k + 2] in ("{}", "\\ "):
                    tail = "" if s[k:k + 2] == "{}" else " "
                    k += 2
                else:
                    tail = ""
                    while k < len(s) and s[k] == " ":  # TeX drops spaces after a control word
                        k += 1
                out.append("{{" + name + "|" + NUM[name] + "}}" + tail)
                i = k
            else:
                out.append(m.group(0))
                i = k
        elif s.startswith("``", i) or s.startswith("''", i):
            out.append('"')
            i += 2
        elif c in '*`"%' or s.startswith("{{", i) or s.startswith(":::", i):
            raise Unsupported(f"{c!r} in prose: {s!r}")
        else:
            out.append(c)
            i += 1
    return "".join(out)


# ── Markdown -> LaTeX, inline ───────────────────────────────────────────
def tex_inline(s):
    protected, text, i = [], [], 0

    def keep(t):
        protected.append(t)
        text.append(f"\x00{len(protected) - 1}\x00")

    while i < len(s):
        c = s[i]
        if c == "\\":
            keep(s[i:i + 2])
            i += 2
        elif c == "$":
            j = i + 1
            while j < len(s) and not (s[j] == "$" and s[j - 1] != "\\"):
                j += 1
            keep(s[i:j + 1])
            i = j + 1
        elif c == "`":
            j = s.index("`", i + 1)
            body = s[i + 1:j]
            if "\\" in body:
                raise Unsupported(f"backslash in a code span: {body!r} (write \\code{{..}} instead)")
            keep("\\code{" + "".join("\\" + ch if ch in CODE_ESC else ch for ch in body) + "}")
            i = j + 1
        elif s.startswith("{{", i):
            j = s.index("}}", i)
            name = s[i + 2:j].split("|")[0].strip()
            if name not in NUM:
                raise Unsupported(f"unknown number macro {{{{{name}}}}}")
            i = j + 2
            nxt = s[i:i + 1]
            keep("\\" + name + ("{}" if nxt == " " or nxt.isalpha() or nxt == "" else ""))
        elif c == "<" and re.match(r"<https?://[^>\s]+>", s[i:]):
            j = s.index(">", i)
            keep("\\url{" + s[i + 1:j] + "}")
            i = j + 1
        else:
            text.append(c)
            i += 1
    t = "".join(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"\*(.+?)\*", r"\\emph{\1}", t)
    t = re.sub(r"\[(@[^\]]+)\]", lambda m: "\\citep{" + ",".join(x.strip().lstrip("@") for x in m.group(1).split(";")) + "}", t)

    def ref(m):
        keys = m.group(1).split(",")
        cap = keys[0][0].isupper()
        keys[0] = keys[0][0].lower() + keys[0][1:]
        return ("\\Cref{" if cap else "\\cref{") + ",".join(keys) + "}"
    t = re.sub(r"(?<![\w@])@([A-Za-z]+:[A-Za-z0-9-]+(?:,[a-z]+:[A-Za-z0-9-]+)*)", ref, t)
    t = t.replace("%", "\\%").replace("&", "\\&")
    t = re.sub(r'(?<![^\s(\[~])"', "``", t).replace('"', "''")  # opening after a space or bracket
    t = re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], t)
    return t


# ── LaTeX -> Markdown, blocks ───────────────────────────────────────────
LIST_ENVS = {"enumerate": "1.", "itemize": "-"}
FLOATS = ("figure", "table")


def env_end(lines, i, name):
    depth = 0
    for j in range(i, len(lines)):
        depth += lines[j].count("\\begin{" + name + "}") - lines[j].count("\\end{" + name + "}")
        if depth == 0:
            if lines[j].strip() != "\\end{" + name + "}":
                raise Unsupported(f"\\end{{{name}}} must be alone on its line: {lines[j]!r}")
            return j
    raise Unsupported(f"unclosed {name}")


def raw(lines):
    return ["```latex", *lines, "```"]


def md_float(name, opts, inner):
    """A figure or table: its caption as Markdown, everything else as LaTeX blocks."""
    text = "\n".join(inner)
    if text.count("\\caption{") != 1:
        return None
    c = text.index("\\caption{")
    if c > 0 and text[c - 1] != "\n":
        return None
    e = group(text, c + 8)
    m = re.match(r"\n?\\label\{(" + LABEL + r")\}(\n|$)", text[e:])
    if not m:
        return None
    before = text[:c].split("\n")[:-1] if c else []
    after_text = text[e + m.end():]
    after = after_text.split("\n") if after_text else []
    out = [f"::: {name}" + (f" [{opts}]" if opts else "") + f" {{#{m.group(1)}}}"]
    if before:
        out += raw(before)
    out += [md_inline(x) for x in text[c + 9:e - 1].split("\n")]
    if after:
        out += raw(after)
    return out + [":::"]


def to_md_lines(tex):
    lines, out, i = tex.rstrip("\n").split("\n"), [], 0
    while i < len(lines):
        L = lines[i]
        h = re.fullmatch(r"\\(section|subsection|subsubsection)\{(.*)\}", L)
        if h and group(L, len(h.group(1)) + 1) == len(L):
            hashes = {"section": "#", "subsection": "##", "subsubsection": "###"}[h.group(1)]
            lab = re.fullmatch(r"\\label\{(" + LABEL + r")\}", lines[i + 1]) if i + 1 < len(lines) else None
            out.append(f"{hashes} {md_inline(h.group(2))}" + (f" {{#{lab.group(1)}}}" if lab else ""))
            i += 2 if lab else 1
            continue
        if L.startswith("\\paragraph{"):
            e = group(L, 10)
            out.append("#### " + md_inline(L[11:e - 1]))
            if L[e:].strip():
                out.append(md_inline(L[e:].lstrip()))
            i += 1
            continue
        b = re.match(r"\\begin\{([a-z*]+)\}(?:\[([^\]]*)\])?", L)
        if b:
            name, j = b.group(1), env_end(lines, i, b.group(1))
            if L != b.group(0):
                out += raw(lines[i:j + 1])
            elif name in LIST_ENVS and all(re.match(r"  \S", x) for x in lines[i + 1:j]) \
                    and lines[i + 1].startswith("  \\item "):
                n = 0
                for x in lines[i + 1:j]:
                    if x.startswith("  \\item "):
                        n += 1
                        mark = f"{n}." if name == "enumerate" else "-"
                        out.append(f"{mark} {md_inline(x[8:])}")
                    else:
                        out.append(" " * (3 if name == "enumerate" else 2) + md_inline(x[2:]))
            elif name == "abstract":
                out += ["::: abstract", *[md_inline(x) for x in lines[i + 1:j]], ":::"]
            elif name in FLOATS and (f := md_float(name, b.group(2), lines[i + 1:j])):
                out += f
            else:
                out += raw(lines[i:j + 1])
            i = j + 1
            continue
        if re.match(r"(#|\d+\. |- |```|:::|<!--)", L.lstrip()) or L.startswith("  "):
            raise Unsupported(f"a prose line that would read as Markdown structure: {L!r}")
        out.append(md_inline(L))
        i += 1
    return out


HEADER = """<!--
paper.md: the editing copy of the RightSize Bench paper. Edit here, then from paper/:

  make sync    this file -> sections/*.tex
  make         sync, then build main.pdf
  make report  sync, build, and write the HTML report and PDF in ../benchmarks/
  make md      sections/*.tex -> this file (after editing the LaTeX, or to refresh the numbers shown)

Each "file:" comment starts the text of one LaTeX file; keep them. The dialect:

  # Title {#sec:label}         \\section (## \\subsection, ### \\subsubsection); #### Title is \\paragraph{Title}
  *word*  **word**  `code`     \\emph, \\textbf, \\code
  [@key; @key2]                \\citep (keys in refs.bib)
  @sec:label  @Sec:label       \\cref and \\Cref; several: @tab:a,fig:b
  {{rTestPoolDec|11.7}}        a number from generated/num_*.tex; the text after | is a preview and is ignored
  "quoted"  %  &               ``quoted'', \\%, \\&
  1. item / - item             enumerate / itemize; indent continuation lines
  ::: figure [tbp] {#fig:x}    a float; the plain lines inside are its caption, the ```latex blocks its body
  ```latex ... ```             LaTeX passed through unchanged
  $x$, ~, --, \\, and any other LaTeX command pass through unchanged.

Line breaks are kept as they are, so a reflowed paragraph shows up as a diff in the LaTeX too.
-->
"""


def to_md(files):
    out = [HEADER]
    for p in files:
        out += [f"<!-- file: {p}.tex -->", *to_md_lines(read(p + ".tex")), ""]
    return "\n".join(out)


# ── Markdown -> LaTeX, blocks ───────────────────────────────────────────
def to_tex_lines(lines):
    out, i = [], 0
    while i < len(lines):
        L = lines[i]
        if L == "```latex":
            j = lines.index("```", i + 1)
            out += lines[i + 1:j]
            i = j + 1
            continue
        d = re.fullmatch(r"::: (\w+)(?: \[([^\]]*)\])?(?: \{#(" + LABEL + r")\})?", L)
        if d:
            name, opts, lab = d.groups()
            j = lines.index(":::", i + 1)
            inner = lines[i + 1:j]
            if name == "abstract":
                out += ["\\begin{abstract}", *[tex_inline(x) for x in inner], "\\end{abstract}"]
            else:
                if not lab:
                    raise Unsupported(f"{L!r}: a float needs a {{#label}}")
                out.append(f"\\begin{{{name}}}" + (f"[{opts}]" if opts else ""))
                k, cap = 0, []
                while k < len(inner):
                    if inner[k] == "```latex":
                        e = inner.index("```", k + 1)
                        if cap:
                            out += ["\\caption{" + "\n".join(cap) + "}", f"\\label{{{lab}}}"]
                            cap = None
                        out += inner[k + 1:e]
                        k = e + 1
                    else:
                        if cap is None:
                            raise Unsupported(f"{L!r}: one caption per float")
                        cap.append(tex_inline(inner[k]))
                        k += 1
                if cap:
                    out += ["\\caption{" + "\n".join(cap) + "}", f"\\label{{{lab}}}"]
                out.append(f"\\end{{{name}}}")
            i = j + 1
            continue
        h = re.fullmatch(r"(#{1,4}) (.*?)(?: \{#(" + LABEL + r")\})?", L)
        if h:
            n, title, lab = len(h.group(1)), tex_inline(h.group(2)), h.group(3)
            cmd = ["section", "subsection", "subsubsection", "paragraph"][n - 1]
            out.append(f"\\{cmd}{{{title}}}")
            if lab:
                out.append(f"\\label{{{lab}}}")
            i += 1
            continue
        m = re.match(r"(\d+\.|-) ", L)
        if m:
            name = "itemize" if m.group(1) == "-" else "enumerate"
            out.append(f"\\begin{{{name}}}")
            while i < len(lines) and (re.match(r"(\d+\.|-) ", lines[i]) or re.match(r"  +\S", lines[i])):
                x = lines[i]
                im = re.match(r"(\d+\.|-) (.*)", x)
                out.append("  \\item " + tex_inline(im.group(2)) if im else "  " + tex_inline(x.lstrip()))
                i += 1
            out.append(f"\\end{{{name}}}")
            continue
        out.append(tex_inline(L))
        i += 1
    return out


def parse_md(md):
    """paper.md -> {path: tex}."""
    files, cur = {}, None
    for line in md.split("\n"):
        m = re.fullmatch(r"<!-- file: (\S+) -->", line)
        if m:
            cur = m.group(1)
            files[cur] = []
        elif cur:
            files[cur].append(line)
    out = {}
    for p, lines in files.items():
        while lines and not lines[-1].strip():
            lines.pop()
        out[p] = "\n".join(to_tex_lines(lines)) + "\n"
    return out


# ── sync ────────────────────────────────────────────────────────────────
def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save_state(md, tex):
    json.dump({"paper.md": sha(md), **{p: sha(t) for p, t in sorted(tex.items())}}, open(STATE, "w"), indent=1)
    open(STATE, "a").write("\n")


def current_tex(paths):
    return {p: read(p) for p in paths if os.path.exists(os.path.join(HERE, p))}


def main(argv):
    cmd, force = argv[0], "--force" in argv
    paths = [p + ".tex" for p in section_files()]
    st = state()
    if cmd == "to-md":
        new = to_md(section_files())
        old = read("paper.md") if os.path.exists(MD) else ""
        if old and old != new and st.get("paper.md") != sha(old) and not force:
            sys.exit("paper.md changed since the last sync; run `make sync` first, or pass --force to discard it")
        if old != new:
            open(MD, "w").write(new)
        save_state(new, current_tex(paths))
        print("paper.md", "updated" if old != new else "unchanged")
    elif cmd == "to-tex":
        md = read("paper.md")
        new = parse_md(md)
        if set(new) != set(paths):
            sys.exit(f"paper.md's file: markers {sorted(set(new) ^ set(paths))} do not match main.tex's \\input list")
        cur = current_tex(paths)
        stale = [p for p in paths if cur.get(p) != new[p] and p in st and st[p] != sha(cur.get(p, ""))]
        if stale and not force:
            sys.exit(f"{', '.join(stale)} changed since the last sync; run `make md` first, or pass --force to discard")
        changed = [p for p in paths if cur.get(p) != new[p]]
        for p in changed:
            open(os.path.join(HERE, p), "w").write(new[p])
        save_state(md, new)
        print("wrote", ", ".join(changed) if changed else "nothing (in sync)")
    elif cmd == "check":
        md = to_md(section_files())
        bad = [p for p, t in parse_md(md).items() if t != read(p)]
        if bad:
            sys.exit(f"LaTeX -> Markdown -> LaTeX changes {bad}")
        if os.path.exists(MD) and read("paper.md") != md:
            sys.exit("paper.md and sections/*.tex differ; run `make sync` or `make md`")
        print("in sync; round trip stable")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or ["help"])
