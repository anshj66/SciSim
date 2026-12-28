"""Shared machinery: configuration, provenance, statistics and report writing."""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
from pathlib import Path

import numpy as np

from .. import __version__
from ..core.results import clean_json, environment


def fingerprint(config: dict) -> str:
    """Short hash that identifies a configuration."""
    return hashlib.sha256(json.dumps(clean_json(config), sort_keys=True).encode()).hexdigest()[:12]


def fit_power_law(x, y):
    """Exponent q of y ~ x^q with its standard error, by least squares in logarithms."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    good = (x > 0) & (y > 0) & np.isfinite(y)
    if good.sum() < 3:
        return float("nan"), float("nan")
    (slope, _), cov = np.polyfit(np.log(x[good]), np.log(y[good]), 1, cov=True)
    return float(slope), float(np.sqrt(cov[0, 0]))


def running_envelope(t, values, windows=24, start=None):
    """Largest |value| seen up to a set of logarithmically spaced times."""
    t, a = np.asarray(t), np.abs(np.asarray(values))
    edges = np.geomspace(start or max(t[1], t[-1] * 1e-4), t[-1], windows)
    peak = np.maximum.accumulate(a)
    idx = np.clip(np.searchsorted(t, edges, side="right") - 1, 0, len(t) - 1)
    return edges, peak[idx]


def save_results(results: dict, out: Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "data.json"
    path.write_text(json.dumps(clean_json(results), indent=1), encoding="utf-8")
    return path


def load_results(out) -> dict:
    return json.loads((Path(out) / "data.json").read_text(encoding="utf-8"))


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start


def provenance(study: str, mode: str, config: dict, seconds: float) -> dict:
    return {
        "study": study,
        "mode": mode,
        "config": config,
        "config_id": fingerprint(config),
        "scisim": __version__,
        "environment": environment(),
        "run_time_s": round(seconds, 1),
    }


# -- Markdown report ---------------------------------------------------------------------------


def table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join(lines)


_RAISED = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_LOWERED = {chr(raised): chr(plain) for plain, raised in _RAISED.items()}


def sci(value, digits=2) -> str:
    """Number for a table: plain when readable, otherwise in powers of ten."""
    if value is None or not np.isfinite(value):
        return "-"
    if value == 0:
        return "0"
    if 1e-3 <= abs(value) < 1e5:
        return f"{value:.{max(digits, 1) + 1}g}"
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    return f"{mantissa}×10{str(int(exponent)).translate(_RAISED)}"


def provenance_section(p: dict) -> str:
    env = p["environment"]
    rows = [
        ("Command", f"`python -m scisim research {p['study']} --{p['mode']}`"),
        ("Configuration id", f"`{p['config_id']}`"),
        ("SciSim", p["scisim"]),
        ("Python, NumPy, SciPy, Numba", f"{env['python']}, {env['numpy']}, {env['scipy']}, {env['numba']}"),
        ("Machine", f"{env['platform']}"),
        ("Run time", f"{p['run_time_s']:g} s"),
    ]
    return (
        "## Reproducing this report\n\n"
        + table(["Item", "Value"], rows)
        + "\n\nAll numbers above are in `data.json` next to this file. Physical results repeat exactly for the same configuration on the same machine; "
        "run times depend on the hardware.\n"
    )


_CSS = """body{font:16px/1.6 Georgia,'Times New Roman',serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#191919;background:#fff}
h1{font-size:1.7rem;line-height:1.25}h2{font-size:1.25rem;margin-top:2.2rem}img{max-width:100%;height:auto}
table{border-collapse:collapse;font:13px/1.45 system-ui,sans-serif;margin:1rem 0;display:block;overflow-x:auto}
th,td{border-bottom:1px solid #ddd;padding:.35rem .7rem .35rem 0;text-align:left;vertical-align:top}code{font-size:.88em}
figure{margin:1.5rem 0}figcaption{font:13px/1.5 system-ui,sans-serif;color:#555}
@media(prefers-color-scheme:dark){body{background:#fff}}"""


def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    # real superscripts look the same in every font
    return re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: f"<sup>{''.join(_LOWERED[c] for c in m[0])}</sup>", text)


def markdown_to_html(md: str, title: str) -> str:
    """Convert the small Markdown subset used in reports; needs no extra package."""
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{_inline(line[level:].strip())}</h{level}>")
            i += 1
        elif line.startswith("!["):
            alt, src = re.match(r"!\[(.*?)\]\((.*?)\)", line).groups()
            caption = lines[i + 2] if i + 2 < len(lines) and lines[i + 2].startswith("*") else ""
            out.append(
                f"<figure><img src='{html.escape(src)}' alt='{html.escape(alt)}'>"
                + (f"<figcaption>{_inline(caption.strip('*'))}</figcaption>" if caption else "")
                + "</figure>"
            )
            i += 3 if caption else 1
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append([c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", lines[i].strip())[1:-1]])
                i += 1
            head, body = block[0], block[2:]
            out.append(
                "<table><thead><tr>"
                + "".join(f"<th>{_inline(c)}</th>" for c in head)
                + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body)
                + "</tbody></table>"
            )
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "- ", "![")):
                para.append(lines[i])
                i += 1
            out.append(f"<p>{_inline(' '.join(para))}</p>")
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        f"<title>{html.escape(title)}</title><style>{_CSS}</style></head><body>{''.join(out)}</body></html>"
    )


def write_report(out: Path, title: str, sections: list[str]) -> Path:
    """Write ``report.md`` and an equivalent ``report.html``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    md = f"# {title}\n\n" + "\n\n".join(s.strip() for s in sections) + "\n"
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "report.html").write_text(markdown_to_html(md, title), encoding="utf-8")
    return out / "report.md"


def figure(name: str, alt: str, caption: str) -> str:
    return f"![{alt}]({name})\n\n*{caption}*"
