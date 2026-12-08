# ruff: noqa: E501  (HTML and CSS template lines kept as written)
"""Figure 5: an example VERITUM report (KRAS G12V, COAD; test slice, run 1, arm 5).
All text is read from the saved report JSON; long line texts are cut with an ellipsis."""

import html
import json
import sys
from collections import Counter

src, out = sys.argv[1], sys.argv[2]
d = json.load(open(src))
r = d["report"]
q = r["query"]
lines = {ln["line_id"]: ln for ln in r["lines"]}
verd = {v["sentence_id"]: v for v in r["verdicts"]}

KIND = {
    "known": ("Known", "#257de0"),
    "germline": ("Germline", "#257de0"),
    "therapy": ("Therapy", "#257de0"),
    "predicted": ("Predicted", "#00a383"),
    "measured": ("Measured", "#e8691f"),
    "literature": ("Literature", "#d6457f"),
    "tumor_context": ("Tumor context", "#1f3a68"),
    "population": ("Population", "#1f3a68"),
}
FOCUS = "S04"
e = html.escape


def cut(t, n):
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


counts = Counter(ln["section"] for ln in r["lines"])
order = ["known", "germline", "predicted", "measured", "tumor_context", "literature", "therapy"]
total = sum(counts.values())
bar = "".join(
    f'<div class="seg" style="flex:{counts[s]};background:{KIND[s][1]}"></div>'
    for s in order
    if counts[s]
)
legend = " ".join(
    f'<span class="lg"><i style="background:{KIND[s][1]}"></i>{KIND[s][0]} {counts[s]}</span>'
    for s in order
    if counts[s]
)
nc = "; ".join(f"{x['source']} ({x['reason'].replace('_', ' ')})" for x in r["not_covered"])

sents = []
for s in r["summary"]:
    v = verd[s["sentence_id"]]
    chips = "".join(f'<span class="lid">{c}</span>' for c in s["cites"])
    cls = "sent focus" if s["sentence_id"] == FOCUS else "sent"
    sents.append(
        f'<div class="{cls}"><b class="sid">{s["sentence_id"]}</b> {e(s["text"])} {chips}'
        f'<div class="tags"><span class="tag">{s["kind"]}</span><span class="tag ok">verifier: {v["verdict"]}</span>'
        f'<span class="tag">{v["action"]}</span></div></div>'
    )


def line_card(lid, n=230, focus=False):
    ln = lines[lid]
    name, col = KIND[ln["section"]]
    quote = ""
    if ln.get("quote"):
        qq = ln["quote"]
        quote = (
            f'<div class="quote">“{e(qq["sentence"])}” <span class="mut">{qq["identifier"]}, '
            f"{qq['field']} chars {qq['start']}–{qq['end']}, {qq['verification']}</span></div>"
        )
    meta = [f"record {e(str(ln['source_record_id']))}"]
    if ln.get("cancer_type_match"):
        meta.append(f"cancer type: {ln['cancer_type_match'].replace('_', ' ')}")
    if ln.get("match_level"):
        meta.append(f"match: {ln['match_level']}")
    meta.append("tool call …" + ln["tool_call_id"][-8:])
    return (
        f'<div class="line{" focus" if focus else ""}" style="border-left-color:{col}"><div class="lh"><span class="lid">{lid}</span>'
        f'<span class="sec" style="color:{col}">{name}</span><span class="src">{e(ln["source"])}</span></div>'
        f'<div class="lt">{e(cut(ln["text"], n))}</div>{quote}<div class="mut">{" · ".join(meta)}</div></div>'
    )


focus_cites = next(s["cites"] for s in r["summary"] if s["sentence_id"] == FOCUS)
shown = focus_cites[:3]
rest = [c for c in focus_cites if c not in shown]
cards_focus = "".join(line_card(c, 150, True) for c in shown)
more = f'<div class="more">+ {len(rest)} more evidence records cited by {FOCUS}: {", ".join(rest)}</div>'
cards_other = "".join(line_card(c, 130) for c in ["L15", "L19", "L25", "L35"])
vf = verd[FOCUS]

page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box}} body{{margin:0;background:#fff;color:#000;font-family:Arial,'Liberation Sans',Helvetica,sans-serif;font-size:14px;line-height:1.3}}
.wrap{{width:1000px;padding:16px 18px}}
h1{{font-size:20px;margin:0 0 2px}} h1 span{{font-weight:400}}
.sub{{margin-bottom:12px;font-size:13.5px}}
.pl{{font-weight:700;font-size:22px;margin-right:8px;display:inline-block;width:20px}}
h2{{font-size:15.5px;margin:0 0 8px;display:flex;align-items:baseline}}
h2 small{{font-weight:400;font-size:13.5px;margin-left:8px}}
.bar{{display:flex;height:14px;border-radius:4px;overflow:hidden;gap:2px;margin:6px 0 6px}}
.lg{{margin-right:14px;font-size:13.5px}} .lg i{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px;vertical-align:-1px}}
.nc{{font-size:13.5px;margin-top:4px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:14px}}
.sent{{border:1px solid #bbb;border-radius:8px;padding:5px 8px;margin-bottom:6px;font-size:13.5px}}
.sent.focus,.line.focus{{border-color:#6a4ce2;box-shadow:0 0 0 1.5px #6a4ce2 inset}}
.sid{{font-family:'DejaVu Sans Mono',monospace;font-size:12.5px}}
.lid{{font-family:'DejaVu Sans Mono',monospace;font-size:12px;background:#e3edfa;color:#000;border-radius:4px;padding:0 4px;margin-left:3px;white-space:nowrap}}
.tags{{margin-top:3px}} .tag{{font-size:12px;background:#eeeeee;border-radius:10px;padding:1px 8px;margin-right:5px;color:#000}}
.tag.ok{{background:#dff2e6;color:#000}}
.line{{border:1px solid #bbb;border-left:6px solid;border-radius:8px;padding:5px 8px;margin-bottom:6px}}
.lh{{margin-bottom:2px}} .lh .lid{{margin-left:0;margin-right:6px}}
.sec{{font-weight:700;font-size:13px;margin-right:8px;color:#000 !important}} .src{{font-size:13px}}
.lt{{font-size:13.5px}} .mut{{font-size:12.5px;margin-top:2px;color:#000}}
.quote{{font-size:13.5px;font-style:italic;background:#fbf0f5;border-radius:6px;padding:4px 8px;margin-top:4px}} .quote .mut{{font-style:normal}}
.more{{font-size:13.5px;margin:-1px 0 12px 4px}}
.ver{{border:1px dashed #6a4ce2;border-radius:8px;padding:7px 9px;font-size:13.5px;margin-top:6px}}
.ver b{{color:#000}}
.sh{{font-size:13.5px;margin:12px 0 6px;font-weight:700}}
</style></head><body><div class="wrap">
<h1>{e(q.get("gene") or "")} {e(q.get("protein_change") or "")} <span>in {e(r["cancer_type"])} · {e(r["sample_id"] or "")} · GRCh38 chr12:25245350 C&gt;A</span></h1>
<div class="sub">Example VERITUM report from the sealed test slice (run 1, full workflow). Research use only; never a diagnosis or treatment recommendation.</div>
<h2><span class="pl">A</span>Evidence records collected by code <small>{total} evidence records in {len([s for s in order if counts[s]])} sections, identical in all three runs</small></h2>
<div class="bar">{bar}</div><div>{legend}</div>
<div class="nc">Listed as not covered or not found (never read as benign): {e(nc)}</div>
<div class="grid"><div>
<h2><span class="pl">B</span>Summary <small>{len(r["summary"])} sentences; each cites evidence record IDs and carries the verifier's verdict</small></h2>
{"".join(sents)}
</div><div>
<h2><span class="pl">C</span>Cited evidence records (excerpt)</h2>
<div class="sh">Evidence records cited by {FOCUS} (same-cancer resistance)</div>
{cards_focus}{more}
<div class="ver"><b>Verifier on {FOCUS}</b> ({e(vf["checker_model"])}, sees only the cited evidence records): {e(vf["verdict"])}. “{e(vf["reason"])}”</div>
<div class="sh">Other evidence record types</div>
{cards_other}
</div></div></div></body></html>"""
open(out, "w").write(page)
print("ok", total)
