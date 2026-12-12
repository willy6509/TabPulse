// Ganti dengan URL backend deployment saat online, misal: "https://tabpulse-api.onrender.com"
const API_BASE = "http://127.0.0.1:8000";

let latestResult = null;

const elStatusBadge = document.getElementById("backendStatus");
const elDoiForm = document.getElementById("doiForm");
const elDoiInput = document.getElementById("doiInput");
const elBtnAnalyze = document.getElementById("btnAnalyzeDoi");
const elStatusBox = document.getElementById("statusBox");
const elArticleLayout = document.getElementById("articleLayout");

const elOaBadge = document.getElementById("oaBadge");
const elPubDate = document.getElementById("pubDate");
const elSourceTag = document.getElementById("sourceTag");
const elPaperTitle = document.getElementById("paperTitle");
const elPaperAuthors = document.getElementById("paperAuthors");
const elPaperVenue = document.getElementById("paperVenue");
const elPublisherLink = document.getElementById("publisherLink");

const elSummaryList = document.getElementById("summaryList");
const elKeywordsList = document.getElementById("keywordsList");
const elThreeSentenceList = document.getElementById("threeSentenceList");
const elProblemList = document.getElementById("problemList");
const elBaselineList = document.getElementById("baselineList");
const elLimitList = document.getElementById("limitList");
const elThreeLayersBox = document.getElementById("threeLayersBox");
const elScopePromptsList = document.getElementById("scopePromptsList");
const elChecklistList = document.getElementById("checklistList");

const elYearsList = document.getElementById("yearsList");
const elFiguresList = document.getElementById("figuresList");
const elHighlightsList = document.getElementById("highlightsList");
const elMetricsDl = document.getElementById("metricsDl");
const elPubDetailsDl = document.getElementById("pubDetailsDl");

function showNotice(htmlMsg, variant = "info") {
  elStatusBox.innerHTML = htmlMsg;
  elStatusBox.className = `notice-bar notice-${variant}`;
}

function hideNotice() {
  elStatusBox.className = "notice-bar hidden";
}

function renderList(el, items = [], fallback = "No clear cues detected in text.") {
  if (!el) return;
  if (!items || !items.length) {
    el.innerHTML = `<li class="muted-text">${fallback}</li>`;
    return;
  }
  el.innerHTML = items.map((item) => `<li>${item}</li>`).join("");
}

function renderKeyValueList(el, rows = []) {
  if (!el) return;
  el.innerHTML = rows
    .map(
      ([k, v]) => `
      <div class="metrics-row">
        <dt>${k}</dt>
        <dd>${v}</dd>
      </div>`
    )
    .join("");
}

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    elStatusBadge.textContent = "API Online";
    elStatusBadge.className = "pill pill-ok";
  } catch {
    elStatusBadge.textContent = "API Offline";
    elStatusBadge.className = "pill pill-warn";
  }
}

function renderArticle(data) {
  const meta = data.paper_metadata || {};
  const metrics = data.metrics || {};
  const oaStatus = (meta.oa_status || "open").toUpperCase();
  const authors = (meta.authors || []).join(", ") || "Unknown Authors";

  elOaBadge.textContent = `Open Access (${oaStatus})`;
  elPubDate.textContent = meta.year ? `Published ${meta.year}` : "";
  elSourceTag.textContent = (data.extraction_source || "text").replace(/_/g, " ");

  elPaperTitle.textContent = data.title || meta.title || data.doi;
  elPaperAuthors.textContent = authors;
  elPaperVenue.textContent = `${meta.venue || "Journal / Repository"} · DOI: ${data.doi}`;

  if (meta.landing_url) {
    elPublisherLink.href = meta.landing_url;
    elPublisherLink.classList.remove("hidden");
  } else {
    elPublisherLink.classList.add("hidden");
  }

  renderKeyValueList(elMetricsDl, [
    ["Language", (data.language || "-").toUpperCase()],
    ["Words", (metrics.word_count ?? 0).toLocaleString()],
    ["Sentences", (metrics.sentence_count ?? 0).toLocaleString()],
    ["Est. Read", `${metrics.est_read_minutes ?? 1} min`],
  ]);

  renderKeyValueList(elPubDetailsDl, [
    ["OA Status", oaStatus],
    ["Year", meta.year || "-"],
    ["DOI", data.doi || "-"],
  ]);

  const bullets = data.summary_bullets || [];
  const keywords = data.top_keywords || [];
  renderList(elSummaryList, bullets, "No summary points generated.");
  elKeywordsList.innerHTML = keywords.length
    ? keywords
        .map((k) => `<span class="chip-kw">${k.term} (${k.norm_pct ?? k.score})</span>`)
        .join("")
    : `<span class="muted-text">No dominant keywords detected.</span>`;

  const review = data.research_review || {};
  renderList(elThreeSentenceList, review.three_sentence_brief || []);
  renderList(elProblemList, review.problem_and_gap || []);
  renderList(elBaselineList, review.baselines_and_comparisons || []);
  renderList(elLimitList, review.boundaries_and_limitations || []);

  const layers = review.three_layers || {};
  const layerGroups = [
    { label: "Findings (Data / Observation)", items: layers.findings || [] },
    { label: "Interpretation (Author Explanation)", items: layers.interpretation || [] },
    { label: "Extrapolation (Broader / Future Jump)", items: layers.extrapolation || [] },
  ];

  elThreeLayersBox.innerHTML = layerGroups
    .map((grp) => {
      const body = grp.items.length
        ? grp.items.map((x) => `<div class="muted-text">&bull; ${x}</div>`).join("")
        : `<div class="muted-text">No explicit cue matched.</div>`;
      return `
        <div class="layer-row">
          <div class="layer-head">${grp.label}</div>
          ${body}
        </div>`;
    })
    .join("");

  elScopePromptsList.innerHTML = (review.scope_prompts || [])
    .map((p) => `<span class="chip-num">${p}</span>`)
    .join("");
  renderList(elChecklistList, review.critical_checklist || []);

  const years = data.years_detected || [];
  const figures = data.key_figures || [];
  const highlights = data.numeric_highlights || [];

  elYearsList.innerHTML = years.length
    ? years.map((y) => `<span class="chip-num">${y.year} (${y.count}x)</span>`).join("")
    : `<span class="muted-text">No years detected.</span>`;

  elFiguresList.innerHTML = figures.length
    ? figures.map((f) => `<span class="chip-num">${f.value} (${f.count}x)</span>`).join("")
    : `<span class="muted-text">No recurring figures detected.</span>`;

  renderList(
    elHighlightsList,
    highlights.map(
      (h) => `<strong>#${h.sentence_no}</strong> [${h.figures !== "-" ? h.figures : h.years}] — ${h.excerpt}`
    ),
    "No prominent numeric sentences found."
  );

  elArticleLayout.classList.remove("hidden");
}

async function analyzeDoi(doiValue) {
  const cleaned = (doiValue || "").trim();
  if (!cleaned) return;

  hideNotice();
  elArticleLayout.classList.add("hidden");
  elBtnAnalyze.disabled = true;
  showNotice(
    "Checking Open-Access status and extracting public text... Please wait (first request on a free backend instance may take ~30–50s).",
    "info"
  );

  try {
    const res = await fetch(`${API_BASE}/api/analyze-doi`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doi: cleaned }),
    });

    const body = await res.json();
    if (!res.ok) {
      const detail = body.detail || {};
      const code = detail.code || "ERROR";
      const msg = detail.message || `Request failed (HTTP ${res.status}).`;
      const meta = detail.metadata || {};

      if (code === "CLOSED_ACCESS") {
        const paperInfo = meta.title
          ? `<div style="margin-top:6px;"><strong>Detected Paper:</strong> ${meta.title} (${meta.year || "-"})</div>`
          : "";
        showNotice(`<strong>Access Warning — Closed / Private Paper:</strong> ${msg}${paperInfo}`, "warn");
      } else {
        showNotice(`<strong>Notice:</strong> ${msg}`, "error");
      }
      return;
    }

    latestResult = body;
    hideNotice();
    renderArticle(body);
    elStatusBadge.textContent = "API Online";
    elStatusBadge.className = "pill pill-ok";
  } catch (err) {
    showNotice(`<strong>Connection Error:</strong> Unable to reach backend (${err.message}).`, "error");
  } finally {
    elBtnAnalyze.disabled = false;
  }
}

elDoiForm.addEventListener("submit", (e) => {
  e.preventDefault();
  analyzeDoi(elDoiInput.value);
});

function downloadBlob(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

document.getElementById("btnDownloadCsv").addEventListener("click", () => {
  if (!latestResult?.csv_content) return;
  downloadBlob(latestResult.csv_content, "tabpulse_doi_insight.csv", "text/csv;charset=utf-8;");
});

document.getElementById("btnDownloadJson").addEventListener("click", () => {
  if (!latestResult) return;
  const content = latestResult.json_content || JSON.stringify(latestResult, null, 2);
  downloadBlob(content, "tabpulse_doi_insight.json", "application/json;charset=utf-8;");
});

checkHealth();