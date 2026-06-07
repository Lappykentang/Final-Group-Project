"""Lightweight static checks for report.tex (no TeX engine needed).
Checks: environment begin/end matching, brace balance, \\cite keys present in
reference.bib, and \\input / \\includegraphics targets exist on disk."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
tex = (HERE / "report.tex").read_text(encoding="utf-8")
bib = (HERE / "reference.bib").read_text(encoding="utf-8")
problems = []

# strip comments (line-leading % or unescaped %)
def strip_comments(s):
    out = []
    for line in s.splitlines():
        m = re.search(r"(?<!\\)%", line)
        out.append(line[:m.start()] if m else line)
    return "\n".join(out)

t = strip_comments(tex)

# expand \input{...} so labels/braces in fragments are checked too
def expand_inputs(s):
    def repl(m):
        path = m.group(1)
        f = HERE / (path if path.endswith(".tex") else path + ".tex")
        return strip_comments(f.read_text(encoding="utf-8")) if f.exists() else m.group(0)
    return re.sub(r"\\input\{([^}]+)\}", repl, s)

t_full = expand_inputs(t)

# 1) environment matching
begins = re.findall(r"\\begin\{([^}]+)\}", t)
ends = re.findall(r"\\end\{([^}]+)\}", t)
stack = []
for tok, name in re.findall(r"\\(begin|end)\{([^}]+)\}", t):
    if tok == "begin":
        stack.append(name)
    else:
        if not stack or stack[-1] != name:
            problems.append(f"env mismatch: \\end{{{name}}} (stack top={stack[-1] if stack else None})")
        else:
            stack.pop()
if stack:
    problems.append(f"unclosed envs: {stack}")

# 2) brace balance
depth = 0
for i, ch in enumerate(t):
    if ch == "{" and (i == 0 or t[i-1] != "\\"):
        depth += 1
    elif ch == "}" and (i == 0 or t[i-1] != "\\"):
        depth -= 1
    if depth < 0:
        problems.append("brace went negative")
        break
if depth != 0:
    problems.append(f"unbalanced braces: net depth {depth}")

# 3) cite keys
bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
used = set()
for grp in re.findall(r"\\cite\{([^}]+)\}", t):
    for k in grp.split(","):
        used.add(k.strip())
missing = used - bibkeys
if missing:
    problems.append(f"cite keys missing from bib: {sorted(missing)}")
print(f"bib keys: {sorted(bibkeys)}")
print(f"cited:    {sorted(used)}")
print(f"uncited (ok): {sorted(bibkeys - used)}")

# 4) file targets
for path in re.findall(r"\\input\{([^}]+)\}", t):
    p = HERE / (path if path.endswith(".tex") else path + ".tex")
    if not p.exists():
        problems.append(f"\\input target missing: {path}")
for path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", t):
    p = HERE / path
    if not (p.exists() or p.with_suffix(".pdf").exists() or p.with_suffix(".png").exists()):
        problems.append(f"\\includegraphics target missing: {path}")

# 5) labels vs refs (use input-expanded text so fragment labels count)
labels = set(re.findall(r"\\label\{([^}]+)\}", t_full))
refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", t_full))
badrefs = refs - labels
if badrefs:
    problems.append(f"\\ref/\\eqref with no matching \\label: {sorted(badrefs)}")
print(f"labels: {sorted(labels)}")
print(f"refs:   {sorted(refs)}")

print("\n=== RESULT ===")
if problems:
    for p in problems:
        print("PROBLEM:", p)
else:
    print("No structural problems found.")
