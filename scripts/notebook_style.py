"""Cell helpers shared by the notebook builders: code cells are written without comments."""
from __future__ import annotations

import io
import tokenize


def bare(src: str) -> str:
    """Remove comments from a code cell (shell lines starting with ! are kept as they are)."""
    lines = src.split("\n")
    shell = {i: l for i, l in enumerate(lines) if l.lstrip().startswith(("!", "%"))}
    code = "\n".join("pass" if i in shell else l for i, l in enumerate(lines))
    drop, out = set(), code.split("\n")
    for t in reversed(list(tokenize.generate_tokens(io.StringIO(code).readline))):
        if t.type == tokenize.COMMENT:
            r, c = t.start
            kept = out[r - 1][:c].rstrip()
            if not kept:
                drop.add(r - 1)
            out[r - 1] = kept
    for i, l in shell.items():
        out[i] = l
    return "\n".join(l for i, l in enumerate(out) if i not in drop)


def code(src: str) -> dict:
    body = src if src.startswith("%%writefile") else bare(src)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": body.splitlines(keepends=True)}


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}
