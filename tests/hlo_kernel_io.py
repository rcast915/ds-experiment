"""hlo_kernel_io.py — what each kernel of an optimized XLA module reads and writes.

    python3 tests/hlo_kernel_io.py <module...sm_*_gpu_after_optimizations.txt> [...]

For every fusion (one GPU kernel each) outside the fused computations, prints
its inputs and outputs (dtype, shape) and the bytes it moves per element of
the largest array. Arrays written by one kernel and read by a later one are
intermediates that travel through DRAM. No dependencies beyond the standard
library, so it runs on a host without NumPy or JAX.

Used on the optimized HLO that `DS_AB_HLO=1 tests/run_split_ab.sh` dumps for
Black-Scholes, to see which arrays the Veltkamp and mask builds pass between
kernels.
"""

import re
import sys
from pathlib import Path

DTYPE_BYTES = {"pred": 1, "s8": 1, "u8": 1, "s16": 2, "u16": 2, "f16": 2, "bf16": 2,
               "s32": 4, "u32": 4, "f32": 4, "s64": 8, "u64": 8, "f64": 8}
ARRAY = re.compile(r"\b(pred|[su](?:8|16|32|64)|bf16|f16|f32|f64)\[([\d,]*)\]")


def arrays(type_text):
    """[(dtype, n_elements)] for every array in a (possibly tuple) type."""
    out = []
    for dt, dims in ARRAY.findall(type_text):
        n = 1
        for d in filter(None, dims.split(",")):
            n *= int(d)
        out.append((dt, n))
    return out


def nbytes(type_text):
    return sum(DTYPE_BYTES[dt] * n for dt, n in arrays(type_text))


def matching(s, i):
    """Index of the parenthesis closing the one at s[i]."""
    depth = 0
    for j in range(i, len(s)):
        depth += {"(": 1, ")": -1}.get(s[j], 0)
        if depth == 0:
            return j
    return len(s) - 1


def split_top(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            parts.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def tuple_elements(type_text):
    """Element types of a tuple type; [type_text] for a plain array type."""
    t = re.sub(r"/\*.*?\*/", "", type_text).strip()
    if not t.startswith("("):
        return [t]
    return split_top(t[1:matching(t, 0)])


def operand_type(name, types):
    """Type of an operand; `fusion#k` is element k of fusion's tuple output."""
    if name in types:
        return types[name]
    base, _, k = name.partition("#")
    if k.isdigit() and base in types:
        elems = tuple_elements(types[base])
        if int(k) < len(elems):
            return elems[int(k)]
    return "?"


def parse_instr(line):
    """(name, type_text, opcode, [operand names], rest) or None."""
    m = re.match(r"\s*(?:ROOT\s+)?%?([\w.\-]+)\s*=\s*(.*)$", line)
    if not m:
        return None
    name, rhs = m.groups()
    if rhs.startswith("("):
        end = matching(rhs, 0)
        type_text, rhs = rhs[:end + 1], rhs[end + 1:].lstrip()
    else:
        type_text, _, rhs = rhs.partition(" ")
    m = re.match(r"([\w\-]+)\(", rhs)
    if not m:
        return None
    opcode = m.group(1)
    open_i = m.end() - 1
    close_i = matching(rhs, open_i)
    args = re.sub(r"/\*.*?\*/", "", rhs[open_i + 1:close_i])   # XLA's /*index=N*/ markers
    operands = [p.split()[-1].lstrip("%") for p in split_top(args) if p.strip()]
    return name, type_text, opcode, operands, rhs[close_i + 1:]


def main(path):
    text = Path(path).read_text(errors="replace")
    # Computations: header line "... %name (...) -> ... {" up to a line "}".
    comps, cur = {}, None
    for line in text.splitlines():
        h = re.match(r"^(ENTRY\s+)?%?([\w.\-]+)\s*\(.*\{\s*$", line)
        if h and cur is None:
            cur = h.group(2); comps[cur] = {"entry": bool(h.group(1)), "lines": []}
            continue
        if line.startswith("}"):
            cur = None
            continue
        if cur:
            comps[cur]["lines"].append(line)

    fused = set()
    for c in comps.values():
        for line in c["lines"]:
            fused.update(re.findall(r"calls=%?([\w.\-]+)", line))

    types, kernels = {}, []
    for cname, c in comps.items():
        if cname in fused:
            continue
        for line in c["lines"]:
            p = parse_instr(line)
            if not p:
                continue
            name, type_text, opcode, operands, rest = p
            types[name] = type_text
            if opcode in ("fusion", "custom-call", "copy", "gather", "scatter", "sort", "reduce"):
                kind = re.search(r"kind=(k\w+)", rest)
                kernels.append((name, opcode, kind.group(1) if kind else "", type_text, operands))

    n_ref = max((n for t in types.values() for _, n in arrays(t)), default=1)
    print(f"{path}\n  {len(kernels)} kernels; bytes are per element of the {n_ref:,}-element arrays\n")
    produced = {k[0] for k in kernels}
    total = 0.0
    for i, (name, opcode, kind, out_type, operands) in enumerate(kernels, 1):
        ins = [(o, operand_type(o, types)) for o in operands]
        in_b = sum(nbytes(t) for _, t in ins) / n_ref
        out_b = nbytes(out_type) / n_ref
        total += in_b + out_b
        print(f"  [{i}] {name} ({opcode} {kind})  reads {in_b:.1f} B, writes {out_b:.1f} B per element")
        for o, t in ins:
            if nbytes(t) >= n_ref:   # skip scalars and small tables
                src = "kernel output" if o.partition("#")[0] in produced else "input"
                print(f"        in : {t:<40} {o}  ({src})")
        for dt, n in arrays(out_type):
            if n >= n_ref:
                print(f"        out: {dt}[{n}]")
    print(f"\n  total DRAM traffic implied by kernel inputs/outputs: {total:.1f} B per element\n")
    return len(kernels), total


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        main(p)
