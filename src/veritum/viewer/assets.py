"""Inline CSS and JavaScript of the viewer pages (no external files, fonts or requests)."""

from __future__ import annotations

CSS = """
:root {
  --bg: #fbfbfa; --fg: #1d1f21; --muted: #5f6368; --line: #dcdcd8; --card: #ffffff;
  --accent: #1f5fa8; --hi: #fff4c2; --ok: #1e7b3c; --warn: #9a5b00; --bad: #b3261e;
  --tag: #eef1f5; --tag-fg: #33404d;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #17191c; --fg: #e6e6e3; --muted: #a0a4a8; --line: #33373c; --card: #1f2226;
    --accent: #7fb0ea; --hi: #4a4120; --ok: #6cc28a; --warn: #e0a85a; --bad: #f08a80;
    --tag: #2a2f36; --tag-fg: #cfd6de;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 16px; }
a { color: var(--accent); }
h1 { font-size: 1.45rem; margin: 0.4rem 0 0.2rem; }
h2 { font-size: 1.15rem; margin: 1.6rem 0 0.5rem; border-bottom: 1px solid var(--line);
  padding-bottom: 0.2rem; }
h3 { font-size: 1rem; margin: 1.1rem 0 0.4rem; }
.muted { color: var(--muted); }
.small { font-size: 0.85rem; }
.disclaimer { border: 1px solid var(--line); background: var(--card); padding: 8px 12px;
  border-radius: 6px; font-size: 0.9rem; }
.meta { display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px;
  font-size: 0.9rem; }
.meta dt { color: var(--muted); }
.meta dd { margin: 0; overflow-wrap: anywhere; }
td.nowrap { white-space: nowrap; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 6px;
  padding: 10px 12px; margin: 8px 0; }
.sentence { cursor: pointer; }
.sentence.dropped { opacity: 0.8; }
.cite { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem;
  text-decoration: none; padding: 0 3px; border-radius: 3px; background: var(--tag); }
.tag { display: inline-block; font-size: 0.75rem; padding: 1px 7px; margin: 2px 3px 2px 0;
  border-radius: 10px; background: var(--tag); color: var(--tag-fg); white-space: nowrap; }
.tag.ok { color: var(--ok); } .tag.warn { color: var(--warn); } .tag.bad { color: var(--bad); }
.tag.germline { outline: 1px solid var(--warn); }
.line { scroll-margin-top: 12px; }
.line:target, .line.hi, .entry:target { background: var(--hi); }
.lid { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }
blockquote { margin: 6px 0 2px; padding: 4px 10px; border-left: 3px solid var(--line);
  color: var(--fg); font-style: italic; }
table { border-collapse: collapse; width: 100%; font-size: 0.9rem; }
th, td { text-align: left; border-bottom: 1px solid var(--line); padding: 4px 6px;
  vertical-align: top; }
th { color: var(--muted); font-weight: 600; }
.table-wrap { overflow-x: auto; }
input[type=search], input[type=text], textarea { font: inherit; color: var(--fg);
  background: var(--card); border: 1px solid var(--line); border-radius: 4px; padding: 5px 8px; }
input[type=search] { width: 100%; max-width: 420px; }
button { font: inherit; padding: 4px 12px; border-radius: 4px; border: 1px solid var(--line);
  background: var(--card); color: var(--fg); cursor: pointer; }
button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
details > summary { cursor: pointer; }
.choices label { margin-right: 14px; white-space: nowrap; }
.note { width: 100%; margin-top: 4px; }
.toolbar { position: sticky; top: 0; background: var(--bg); padding: 8px 0;
  border-bottom: 1px solid var(--line); z-index: 2; display: flex; flex-wrap: wrap; gap: 8px;
  align-items: center; }
footer { margin: 2rem 0 1rem; font-size: 0.8rem; color: var(--muted); white-space: pre-wrap; }
"""

REPORT_JS = """
(function () {
  function clear() {
    document.querySelectorAll('.line.hi').forEach(function (e) { e.classList.remove('hi'); });
  }
  document.querySelectorAll('.sentence').forEach(function (s) {
    s.addEventListener('click', function (ev) {
      if (ev.target.tagName === 'A' || ev.target.tagName === 'SUMMARY') { return; }
      clear();
      (s.getAttribute('data-cites') || '').split(' ').forEach(function (id) {
        var el = document.getElementById(id);
        if (el) { el.classList.add('hi'); }
      });
    });
  });
})();
"""

INDEX_JS = """
(function () {
  var box = document.getElementById('q');
  var rows = Array.prototype.slice.call(document.querySelectorAll('tbody tr'));
  var count = document.getElementById('count');
  function apply() {
    var q = box.value.trim().toLowerCase();
    var shown = 0;
    rows.forEach(function (r) {
      var gene = (r.getAttribute('data-gene') || '').toLowerCase();
      var ok = !q || gene.indexOf(q) === 0;
      r.style.display = ok ? '' : 'none';
      if (ok) { shown += 1; }
    });
    count.textContent = shown + ' of ' + rows.length + ' variants';
  }
  box.addEventListener('input', apply);
  apply();
})();
"""

# The audit page: answers are kept in the browser (localStorage, per page) and saved as the
# two Markdown sheets the hand-audit helper reads. `sheetText` must stay equal to
# veritum.viewer.audit.filled_sheet (tests/test_viewer.py checks the Python side; this function
# was checked against it in a browser).
AUDIT_JS = """
(function () {
  var DATA = JSON.parse(document.getElementById('audit-data').textContent);
  var KEY = 'veritum-audit-' + DATA.fingerprint;
  var answers = {};
  try { answers = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { answers = {}; }

  function oneLine(s) { return String(s || '').replace(/[\\r\\n\\t]+/g, ' ').trim(); }
  function store() {
    try { localStorage.setItem(KEY, JSON.stringify(answers)); } catch (e) { /* not kept */ }
    progress();
  }
  function progress() {
    ['sentences', 'literature'].forEach(function (part) {
      var n = DATA[part].entries.length, done = 0;
      DATA[part].entries.forEach(function (e) {
        if ((answers[e.sheet_id] || {}).label) { done += 1; }
      });
      var el = document.getElementById('progress-' + part);
      if (el) { el.textContent = done + ' of ' + n + ' answered'; }
    });
  }
  function sheetText(part) {
    var sheet = DATA[part], out = sheet.header;
    sheet.entries.forEach(function (e) {
      var a = answers[e.sheet_id] || {};
      var label = a.label || '', note = oneLine(a.note);
      out += e.block;
      if (label) {
        out += sheet.field + ': ' + label + '   Note:' + (note ? ' ' + note : '') + '\\n';
      } else {
        out += e.blank_tail;
      }
      out += e.after;
    });
    return out + sheet.footer;
  }
  window.veritumAuditSheet = sheetText;
  function save(part) {
    var blob = new Blob([sheetText(part)], { type: 'text/markdown' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = DATA[part].filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }
  function parseSheet(text, field) {
    var cur = null, found = {};
    var labels = field === 'Verdict' ? DATA.sentences.labels : DATA.literature.labels;
    text.split(/\\r?\\n/).forEach(function (line) {
      var h = line.match(/^##\\s+([AL]\\d{3})\\b/);
      if (h) { cur = h[1]; return; }
      var re = new RegExp('^\\\\s*' + field + ':\\\\s*(.*?)(?:\\\\s+Note:(.*))?$', 'i');
      var m = line.match(re);
      if (m && cur) {
        var words = (m[1] || '').toLowerCase().match(/[a-z_]+/g) || [];
        var hits = labels.filter(function (l) { return words.indexOf(l) >= 0; });
        if (hits.length === 1) { found[cur] = { label: hits[0], note: oneLine(m[2]) }; }
      }
    });
    return found;
  }
  var loadedTotal = 0;
  function load(file) {
    var reader = new FileReader();
    reader.onload = function () {
      var text = String(reader.result || '');
      var got = Object.assign(parseSheet(text, 'Verdict'), parseSheet(text, 'Relevant'));
      var n = 0;
      Object.keys(got).forEach(function (k) { answers[k] = got[k]; n += 1; });
      loadedTotal += n;
      store();
      render();
      document.getElementById('load-status').textContent = 'Loaded ' + loadedTotal + ' answers.';
    };
    reader.readAsText(file);
  }
  function render() {
    document.querySelectorAll('.entry').forEach(function (el) {
      var id = el.getAttribute('data-id');
      var a = answers[id] || {};
      el.querySelectorAll('input[type=radio]').forEach(function (r) {
        r.checked = (r.value === a.label);
      });
      var note = el.querySelector('.note');
      if (note) { note.value = a.note || ''; }
    });
    progress();
  }
  document.querySelectorAll('.entry').forEach(function (el) {
    var id = el.getAttribute('data-id');
    el.querySelectorAll('input[type=radio]').forEach(function (r) {
      r.addEventListener('change', function () {
        answers[id] = answers[id] || {};
        answers[id].label = r.value;
        store();
      });
    });
    var note = el.querySelector('.note');
    if (note) {
      note.addEventListener('input', function () {
        answers[id] = answers[id] || {};
        answers[id].note = note.value;
        store();
      });
    }
    var clear = el.querySelector('.clear');
    if (clear) {
      clear.addEventListener('click', function () { delete answers[id]; store(); render(); });
    }
  });
  ['sentences', 'literature'].forEach(function (part) {
    document.getElementById('save-' + part).addEventListener('click', function () {
      save(part);
    });
  });
  document.getElementById('load').addEventListener('change', function (ev) {
    loadedTotal = 0;
    Array.prototype.forEach.call(ev.target.files || [], load);
  });
  document.querySelectorAll('a.cite').forEach(function (a) {
    a.addEventListener('click', function () {
      var d = document.getElementById(a.getAttribute('href').slice(1));
      if (d) { d.open = true; }
    });
  });
  document.getElementById('expand').addEventListener('click', function () {
    var open = this.getAttribute('data-open') !== '1';
    document.querySelectorAll('details.cited').forEach(function (d) { d.open = open; });
    this.setAttribute('data-open', open ? '1' : '0');
    this.textContent = open ? 'Collapse cited lines' : 'Expand cited lines';
  });
  render();
})();
"""
