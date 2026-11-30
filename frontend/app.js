// CareerCompass frontend: plain JavaScript, no build step. Talks to the FastAPI service at window.API_URL.
// Every value from the API is inserted with textContent (never innerHTML), so nothing it returns can inject HTML.

const API = (window.API_URL || "http://localhost:8000").replace(/\/$/, "");
const MIN_SKILLS = 5;
const MAX_SKILLS = 60; // the API rejects more (schemas.py: MAX_SKILLS)
const PREFILL_TOTAL = 15; // resume pre-fill: all Skills-section skills, topped up to this many
const $ = (id) => document.getElementById(id);

const state = { skills: [], suggestions: [], active: -1, resumeReady: false, analyzing: false };

// ── tiny helpers ──────────────────────────────────────────────────────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}

async function api(path, options = {}, timeoutMs = 30000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(API + path, { ...options, signal: ctrl.signal });
    const body = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, body };
  } finally {
    clearTimeout(timer);
  }
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

const pct = (x) => `${Math.round(x * 100)}%`;

// ── connect (the free server sleeps when idle, so the first call can take a few minutes) ─────

async function connect() {
  const started = Date.now();
  for (;;) {
    try {
      const { ok, body } = await api("/health", {}, 10000);
      if (ok) {
        $("model-info").textContent =
          `Model: ${body.model} · version ${body.version} · ${body.algorithm ?? "unknown algorithm"}`;
        $("model-info").setAttribute("data-connected", "");
        state.resumeReady = Boolean(body.features?.resume_upload);
        if (!state.resumeReady) {
          $("resume").disabled = true;
          $("resume-status").textContent = "Resume upload is not available on this server.";
        }
        setStatus("");
        return;
      }
    } catch {
      /* not up yet */
    }
    const waited = Math.round((Date.now() - started) / 1000);
    if (waited > 300) {
      setStatus("Can't reach the server. Please try again later.", true);
      return;
    }
    setStatus(`Waking up the server (free hosting sleeps when idle)… ${waited}s`);
    await new Promise((r) => setTimeout(r, 5000));
  }
}

// ── skills: chips + autocomplete ─────────────────────────────────────────────

function renderChips() {
  $("chips").replaceChildren(
    ...state.skills.map((s) =>
      el("span", { class: "chip" }, s,
        el("button", { type: "button", "aria-label": `Remove ${s}`, onclick: () => removeSkill(s) }, "×")),
    ),
  );
  const missing = MIN_SKILLS - state.skills.length;
  const analyze = $("analyze");
  analyze.disabled = state.analyzing || missing > 0;
  analyze.toggleAttribute("data-pending", state.analyzing);
  analyze.textContent = "Find career matches";
  if (state.analyzing) analyze.textContent = "Finding career matches…";
  else if (missing > 0) analyze.textContent = `Add ${missing} more skill${missing > 1 ? "s" : ""}`;
}

function addSkill(skill) {
  const s = skill.trim().toLowerCase();
  if (!s || state.skills.includes(s)) return;
  if (state.skills.length >= MAX_SKILLS) {
    setStatus(`Up to ${MAX_SKILLS} skills. Remove one to add another.`, true);
    return;
  }
  state.skills.push(s);
  renderChips();
}

function removeSkill(skill) {
  state.skills = state.skills.filter((s) => s !== skill);
  renderChips();
}

function renderSuggestions() {
  const list = $("suggestions");
  const input = $("skill-input");
  const items = state.suggestions.filter((s) => !state.skills.includes(s));
  list.replaceChildren(
    ...items.map((s, i) =>
      el("li", {
        id: `skill-option-${i}`,
        role: "option",
        "aria-selected": String(i === state.active),
        onmousedown: () => pick(s),
      }, s),
    ),
  );
  list.hidden = items.length === 0;
  input.setAttribute("aria-expanded", String(!list.hidden));
  const active = list.children[state.active];
  if (active) input.setAttribute("aria-activedescendant", active.id);
  else input.removeAttribute("aria-activedescendant");
}

function pick(skill) {
  addSkill(skill);
  $("skill-input").value = "";
  state.suggestions = [];
  state.active = -1;
  renderSuggestions();
  $("skill-input").focus();
}

let searchTimer;
$("skill-input").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  const q = e.target.value.trim();
  if (!q) {
    state.suggestions = [];
    state.active = -1;
    renderSuggestions();
    return;
  }
  searchTimer = setTimeout(async () => {
    try {
      const { ok, body } = await api(`/skills?q=${encodeURIComponent(q)}&limit=8`);
      const input = $("skill-input");
      if (ok && document.activeElement === input && input.value.trim() === q) {
        state.suggestions = body.matches;
        state.active = body.matches.length ? 0 : -1;
        renderSuggestions();
      }
    } catch {
      /* ignore: next keystroke retries */
    }
  }, 150);
});

$("skill-input").addEventListener("keydown", (e) => {
  const visible = state.suggestions.filter((s) => !state.skills.includes(s));
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    if (!visible.length) return;
    const step = e.key === "ArrowDown" ? 1 : -1;
    state.active = (state.active + step + visible.length) % visible.length;
    renderSuggestions();
  } else if (e.key === "Enter" || e.key === ",") {
    e.preventDefault();
    // Only skills the model knows can be added, so pick from the suggestions.
    if (visible.length) pick(visible[Math.max(state.active, 0)]);
  } else if (e.key === "Backspace" && !e.target.value && state.skills.length) {
    removeSkill(state.skills[state.skills.length - 1]);
  } else if (e.key === "Escape") {
    state.suggestions = [];
    renderSuggestions();
  }
});
$("skill-input").addEventListener("blur", () => {
  clearTimeout(searchTimer);
  state.suggestions = [];
  state.active = -1;
  renderSuggestions();
});

// ── resume upload ────────────────────────────────────────────────────────────

$("resume").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("resume-status").textContent = "Reading your resume…";
  const form = new FormData();
  form.append("file", file);
  try {
    const { ok, status, body } = await api("/extract-skills", { method: "POST", body: form }, 60000);
    if (ok) {
      // Every skill from the resume's Skills section (reliable), plus the best of the rest up to 15 in total:
      // skills picked up from sentences are noisier, and noise makes predictions worse.
      const listed = new Set(body.from_skills_section ?? []);
      const prefill = [];
      for (const s of body.skills) {
        if (prefill.length >= MAX_SKILLS) break;
        if (listed.has(s) || prefill.length < PREFILL_TOTAL) prefill.push(s);
      }
      prefill.forEach(addSkill);
      const note = body.warnings?.length ? ` ${body.warnings.join(" ")}` : "";
      $("resume-status").textContent = prefill.length
        ? `Added ${prefill.length} skills from your resume. Check them below and remove any that are wrong.${note}`
        : (body.message ?? "No skills found in this file. Add them by hand below.");
    } else {
      $("resume-status").textContent =
        typeof body.detail === "string" ? body.detail : `Couldn't read that file (error ${status}).`;
    }
  } catch {
    $("resume-status").textContent = "Upload failed. Please try again.";
  }
  e.target.value = "";
});

// ── analyze + results ────────────────────────────────────────────────────────

$("analyze").addEventListener("click", async () => {
  if (state.analyzing) return;
  const exp = $("experience").value;
  const consent = $("training-consent").checked;
  state.analyzing = true;
  setStatus("Finding your career matches…");
  $("consent-note").textContent = "";
  renderChips();
  try {
    const { ok, body } = await api("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        skills: state.skills,
        experience_years: exp === "" ? null : Number(exp),
        top_k: 3,
        consent_for_training: consent,
      }),
    });
    if (!ok) {
      const d = body.detail;
      setStatus(
        typeof d === "object" && d?.message ? `${d.message}. Unknown: ${d.unknown_skills.join(", ")}`
          : typeof d === "string" ? d : "Something went wrong.", // e.g. 429 "Too many requests..."
        true);
      return;
    }
    setStatus("");
    $("consent-note").textContent = body.consent_recorded
      ? "Consent recorded: anonymized matched skills & role saved for up to 30 days."
      : "No training data stored (consent unchecked; resumes stay in memory only).";
    renderResults(body);
  } catch {
    setStatus("The server didn't answer. It may be waking up; try again in a minute.", true);
  } finally {
    state.analyzing = false;
    renderChips();
  }
});

function meter(label, value, kind) {
  return el("div", { class: `meter meter-${kind}` },
    el("div", { class: "meter-label" }, el("span", {}, label), el("strong", {}, pct(value))),
    el("div", { class: "bar", role: "img", "aria-label": `${label} ${pct(value)}` },
      el("span", { style: `width:${Math.max(2, value * 100)}%` })),
  );
}

function trend(growth) {
  if (growth >= 1.15) return "growing in demand";
  if (growth <= 0.87) return "less in demand than in 2019";
  return "steady demand";
}

// Course links come from the API's data; only http(s) URLs become links.
function courseLinks(courses = []) {
  const safe = courses.filter((c) => /^https?:\/\//i.test(c.url));
  if (!safe.length) return "";
  return el("ul", { class: "courses" }, safe.map((c) =>
    el("li", {},
      el("a", { href: c.url, target: "_blank", rel: "noopener noreferrer" }, c.title),
      el("span", { class: "provider" }, ` · ${c.provider}`))));
}

function roleCard(r) {
  const exp = r.typical_experience_years;
  return el("article", { class: "card result-card" },
    el("div", { class: "role-head" },
      el("h3", {}, el("span", { class: "role-rank" }, r.rank), r.role),
      r.family ? el("span", { class: "family" }, r.family) : ""),
    el("div", { class: "meters" }, meter("Match confidence", r.confidence, "match"), meter("Readiness", r.readiness, "ready")),
    exp ? el("p", { class: "role-experience" }, `Typical experience: ${exp.p25}–${exp.p75} years`) : "",
    r.have.length ? [el("p", { class: "subhead" }, "Core skills you have"),
      el("ul", { class: "skill-list have" }, r.have.map((s) => el("li", {}, s)))] : "",
    r.missing.length ? [el("p", { class: "subhead" }, "Core skills you're missing"),
      el("ul", { class: "skill-list missing" }, r.missing.map((s) => el("li", {}, s)))] : "",
    r.learning_path.length ? [el("p", { class: "subhead" }, "Learn next, in this order"),
      el("ol", { class: "path" }, r.learning_path.slice(0, 5).map((step) =>
        el("li", {}, el("strong", { class: "path-skill" }, step.skill),
          el("span", { class: "why" }, `asked in ${pct(step.share_of_role_postings)} of these jobs · ${trend(step.market_growth)}`),
          courseLinks(step.courses))))] : "",
  );
}

function renderResults(data) {
  $("low-confidence").hidden = !data.low_confidence;
  $("result-cards").replaceChildren(...data.recommendations.map(roleCard));
  $("results").hidden = false;
  const behavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
  $("results").scrollIntoView({ behavior, block: "start" });
}

function setTab(name) {
  const showPrivacy = name === "privacy";
  $("tab-guidance").classList.toggle("active", !showPrivacy);
  $("tab-privacy").classList.toggle("active", showPrivacy);
  $("tab-guidance").setAttribute("aria-selected", String(!showPrivacy));
  $("tab-privacy").setAttribute("aria-selected", String(showPrivacy));
  $("hero").hidden = showPrivacy;
  $("panel-guidance").hidden = showPrivacy;
  $("panel-privacy").hidden = !showPrivacy;
}

$("tab-guidance").addEventListener("click", () => setTab("guidance"));
$("tab-privacy").addEventListener("click", () => setTab("privacy"));
$("open-privacy-link").addEventListener("click", () => {
  setTab("privacy");
  $("panel-privacy").scrollIntoView({ behavior: "smooth", block: "start" });
});

renderChips();
connect();
