"""Single-file zero-dependency HTML playground served at GET / (no npm, no build step, no LLM).

Safety notes: every value coming from the API is written with `textContent` (never innerHTML), so
LLM-generated fact text cannot inject markup. The reviewer key typed into the page lives only in
the browser tab's memory and is sent only as an X-Reviewer-Key header to POST /generate.
"""

PLAYGROUND_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Verified Fun Facts - Playground</title>
<style>
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:900px;margin:24px auto;padding:0 14px;color:#1b1f23}
 h1{font-size:1.4rem;margin-bottom:2px} h2{font-size:1.05rem;margin-top:26px}
 .sub{color:#57606a;font-size:.9rem;margin-bottom:14px}
 fieldset{border:1px solid #d0d7de;border-radius:8px;padding:12px;margin:0 0 14px}
 label{display:inline-block;margin:4px 10px 4px 0;font-size:.85rem}
 input,select{padding:5px;font-size:.9rem} button{padding:6px 12px;font-size:.9rem;cursor:pointer}
 .badge{display:inline-block;background:#ddf4ff;border-radius:10px;padding:1px 8px;font-size:.75rem;margin-right:6px}
 .warn{background:#fff8c5}.bad{background:#ffebe9}.ok{background:#dafbe1}
 .fact{border:1px solid #d0d7de;border-radius:8px;padding:8px 10px;margin:8px 0}
 pre{background:#f6f8fa;padding:8px;border-radius:6px;overflow:auto;font-size:.78rem;white-space:pre-wrap}
 a{color:#0969da}
</style></head><body>
<h1>Verified Fun Facts &mdash; Playground</h1>
<div class="sub">Facts for readers aged 6&ndash;12. <code>/fetch</code> never calls an LLM. Links:
 <a href="/docs">API docs</a> &middot; <a href="/healthz">/healthz</a> &middot; <a href="/metrics">/metrics</a></div>

<fieldset><legend><b>1. Fetch facts</b> (public, no key)</legend>
 <label>Topic <input id="topic" value="cow" size="16"></label>
 <label>Reader ID <input id="reader" value="demo_reader_1" size="14"></label>
 <label>Age band <select id="age"><option>6-12</option><option>6-8</option><option>9-12</option></select></label>
 <label>Strictness <select id="strict"><option>standard</option><option>strict</option></select></label>
 <label>Sense <input id="sense" size="9" placeholder="optional"></label>
 <label>Limit <input id="limit" type="number" value="3" min="1" max="10" style="width:52px"></label>
 <button id="goFetch">Fetch</button>
 <div id="fetchMeta" style="margin-top:8px"></div><div id="fetchOut"></div>
</fieldset>

<fieldset><legend><b>2. Audit a fact</b> (evidence + all 7 checks + cost)</legend>
 <pre id="auditOut">Click "Audit" on any fact above.</pre>
</fieldset>

<fieldset><legend><b>3. Generate a new topic</b> (reviewer key required; limited to protect free-tier quota)</legend>
 <label>Reviewer key <input id="rkey" type="password" size="22" autocomplete="off"></label>
 <label>Topic <input id="gtopic" size="18" maxlength="80" placeholder="e.g. honeybee"></label>
 <button id="goGen">Generate</button>
 <div id="genMeta" style="margin-top:8px"></div><div id="genOut"></div>
</fieldset>

<script>
const $ = (id) => document.getElementById(id);
function el(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
function badge(parent, text, cls) { parent.appendChild(el('span', text, 'badge ' + (cls || ''))); }

async function doAudit(factId) {
  $('auditOut').textContent = 'Loading...';
  try {
    const r = await fetch('/facts/' + encodeURIComponent(factId) + '/audit');
    const d = await r.json();
    $('auditOut').textContent = JSON.stringify(d, null, 2);
  } catch (e) { $('auditOut').textContent = 'Audit failed: ' + e; }
}

function renderFacts(container, facts) {
  container.replaceChildren();
  facts.forEach((f) => {
    const box = el('div', undefined, 'fact');
    box.appendChild(el('div', f.fact_text));
    const meta = el('div');
    badge(meta, 'fun ' + f.fun_score); badge(meta, 'min age ' + f.min_age); badge(meta, f.safety_level);
    badge(meta, f.topic_title + (f.sense_label ? ' (' + f.sense_label + ')' : ''));
    const b = el('button', 'Audit'); b.onclick = () => doAudit(f.fact_id); meta.appendChild(b);
    box.appendChild(meta); container.appendChild(box);
  });
}

$('goFetch').onclick = async () => {
  const p = new URLSearchParams({ topic: $('topic').value, reader_id: $('reader').value,
    age_band: $('age').value, strictness: $('strict').value, limit: $('limit').value });
  if ($('sense').value.trim()) p.set('sense', $('sense').value.trim());
  $('fetchMeta').replaceChildren(); $('fetchOut').replaceChildren();
  const t0 = performance.now();
  try {
    const r = await fetch('/fetch?' + p.toString());
    const rt = (performance.now() - t0).toFixed(1);
    const d = await r.json();
    if (!r.ok) { badge($('fetchMeta'), 'HTTP ' + r.status, 'bad'); $('fetchOut').textContent = JSON.stringify(d); return; }
    badge($('fetchMeta'), d.hit ? 'HIT' : 'MISS: ' + d.miss_reason, d.hit ? 'ok' : 'warn');
    badge($('fetchMeta'), 'server ' + d.server_latency_ms + ' ms'); badge($('fetchMeta'), 'round-trip ' + rt + ' ms');
    badge($('fetchMeta'), 'match: ' + d.match_strategy);
    if (d.ambiguous) badge($('fetchMeta'), 'ambiguous: ' + d.available_senses.join(' / '), 'warn');
    renderFacts($('fetchOut'), d.facts || []);
  } catch (e) { badge($('fetchMeta'), 'Request failed: ' + e, 'bad'); }
};

$('goGen').onclick = async () => {
  $('genMeta').replaceChildren(); $('genOut').replaceChildren();
  badge($('genMeta'), 'Running pipeline (can take 10-40 s)...', 'warn');
  try {
    const r = await fetch('/generate', { method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Reviewer-Key': $('rkey').value },
      body: JSON.stringify({ topic: $('gtopic').value, ingest: true }) });
    const d = await r.json();
    $('genMeta').replaceChildren();
    if (!r.ok) { badge($('genMeta'), 'HTTP ' + r.status, 'bad'); $('genOut').textContent = typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail); return; }
    badge($('genMeta'), d.cached_result ? 'served from catalogue (0 LLM calls)' : 'live pipeline run', d.cached_result ? 'ok' : '');
    badge($('genMeta'), d.kept_facts.length + ' kept'); badge($('genMeta'), d.rejected_candidates.length + ' rejected');
    if (d.cost_per_1000_kept_usd != null) badge($('genMeta'), '$' + d.cost_per_1000_kept_usd + ' per 1,000 kept');
    const kept = el('div'); kept.appendChild(el('h2', 'Kept (best first)')); $('genOut').appendChild(kept);
    renderFacts(kept, d.kept_facts.map((k) => ({ fact_id: '', fact_text: k.fact_text, fun_score: k.fun_score, min_age: k.min_age,
      safety_level: k.safety_level, topic_title: k.resolved_topic, sense_label: k.sense_label })));
    kept.querySelectorAll('button').forEach((b) => b.remove());
    const rej = el('div'); rej.appendChild(el('h2', 'Rejected, with recorded reasons'));
    d.rejected_candidates.forEach((x) => { const b = el('div', undefined, 'fact'); b.appendChild(el('div', x.fact_text));
      b.appendChild(el('div', x.rejection_reasons.join(' | '), 'badge bad')); rej.appendChild(b); });
    $('genOut').appendChild(rej);
  } catch (e) { $('genMeta').replaceChildren(); badge($('genMeta'), 'Request failed: ' + e, 'bad'); }
};
</script></body></html>
"""
