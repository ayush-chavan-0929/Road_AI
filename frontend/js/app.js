/* RoadGuard AI Dashboard Frontend (Zero-build ES6 SPA) */
const API = "/api/v1";

const SEV_COLORS = {
  high: "#ef4444",
  medium: "#f59e0b",
  low: "#22c55e",
  none: "#64748b",
};

const state = {
  mainMap: null,
  markersLayer: null,
  hotspotsLayer: null,
  pickerMap: null,
  pickerMarker: null,
  hazardChart: null,
  severityChart: null,
  config: null,
  latestSubmittedId: null,
  activeReportId: null,
};

const $ = (id) => document.getElementById(id);
const escapeHtml = (str) =>
  String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

function niceLabel(key) {
  return String(key || "unknown")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function sevBadge(sev) {
  const s = (sev || "none").toLowerCase();
  return `<span class="badge badge-${escapeHtml(s)}">${escapeHtml(s)}</span>`;
}

async function apiFetch(path, options = {}) {
  const res = await fetch(`${API}${path}`, options);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (data.detail) msg = data.detail;
    } catch (_) {}
    throw new Error(msg);
  }
  if (res.status === 204) return null;
  return res.json();
}

/* ---------- Navigation ---------- */
function setupNavigation() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.view;
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      btn.classList.add("active");
      $(`view-${target}`).classList.add("active");

      if (target === "map") {
        setTimeout(() => state.mainMap && state.mainMap.invalidateSize(), 60);
        loadDashboard();
      } else if (target === "submit") {
        setTimeout(() => state.pickerMap && state.pickerMap.invalidateSize(), 60);
      } else if (target === "queue") {
        loadQueue();
      } else if (target === "duplicates") {
        loadDuplicates();
      } else if (target === "settings") {
        loadSettingsView();
      }
    });
  });
}

/* ---------- Maps ---------- */
function initMaps() {
  state.mainMap = L.map("main-map").setView([28.631, 77.218], 15);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(state.mainMap);
  state.hotspotsLayer = L.layerGroup().addTo(state.mainMap);
  state.markersLayer = L.layerGroup().addTo(state.mainMap);

  state.pickerMap = L.map("picker-map").setView([28.6315, 77.2167], 15);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(state.pickerMap);
  state.pickerMarker = L.marker([28.6315, 77.2167], { draggable: true }).addTo(state.pickerMap);

  state.pickerMap.on("click", (e) => {
    const { lat, lng } = e.latlng;
    state.pickerMarker.setLatLng([lat, lng]);
    $("rep-lat").value = lat.toFixed(6);
    $("rep-lon").value = lng.toFixed(6);
  });
  state.pickerMarker.on("dragend", () => {
    const { lat, lng } = state.pickerMarker.getLatLng();
    $("rep-lat").value = lat.toFixed(6);
    $("rep-lon").value = lng.toFixed(6);
  });
}

/* ---------- Health & Config ---------- */
async function loadHealthAndConfig() {
  const [health, cfg] = await Promise.all([apiFetch("/health"), apiFetch("/config")]);
  state.config = cfg;

  const chip = $("engine-status-chip");
  const text = $("engine-status-text");
  if (health.gemini_configured && health.detector_provider !== "baseline") {
    chip.classList.add("live");
    text.textContent = `Gemini Vision (${health.gemini_model})`;
  } else {
    chip.classList.remove("live");
    text.textContent = "Local CV Baseline (no Gemini key)";
  }

  const hazardSelect = $("filter-hazard");
  hazardSelect.innerHTML = `<option value="">All Hazard Types</option>`;
  (cfg.supported_hazard_types || []).forEach((h) => {
    const opt = document.createElement("option");
    opt.value = h;
    opt.textContent = niceLabel(h);
    hazardSelect.appendChild(opt);
  });
}

/* ---------- Dashboard Overview ---------- */
async function loadDashboard() {
  const sev = $("filter-severity").value;
  const status = $("filter-status").value;
  const hazard = $("filter-hazard").value;
  const includeSynth = $("filter-synthetic").checked;

  const params = new URLSearchParams();
  if (sev) params.set("severity", sev);
  if (status) params.set("status", status);
  if (hazard) params.set("hazard_type", hazard);
  params.set("include_synthetic", String(includeSynth));

  const [summary, mapReports, hotspots] = await Promise.all([
    apiFetch("/analytics/summary"),
    apiFetch(`/map/reports?${params.toString()}`),
    apiFetch("/hotspots?refresh=true"),
  ]);

  $("kpi-total").textContent = summary.total_reports;
  $("kpi-total-sub").textContent = `${summary.real_reports} real · ${summary.synthetic_reports} synthetic`;
  $("kpi-high").textContent = summary.high_priority_count;
  $("kpi-hotspots").textContent = summary.active_hotspots;
  $("kpi-dups").textContent = summary.pending_duplicates;
  $("dup-nav-badge").textContent = summary.pending_duplicates;
  $("kpi-avg-priority").textContent = summary.avg_priority_score.toFixed(1);
  $("kpi-detections-sub").textContent = `${summary.total_detections} total hazard detections`;

  renderMapLayers(mapReports, hotspots);
  renderCharts(summary);
  renderHotspotList(hotspots);
}

function renderMapLayers(reports, hotspots) {
  state.markersLayer.clearLayers();
  state.hotspotsLayer.clearLayers();

  hotspots.forEach((hs) => {
    const coords = hs.geometry.coordinates[0].map(([lon, lat]) => [lat, lon]);
    const color = SEV_COLORS[hs.max_severity] || "#f97316";
    L.polygon(coords, {
      color,
      weight: 2,
      dashArray: "6,6",
      fillColor: color,
      fillOpacity: 0.14,
    })
      .bindPopup(
        `<strong>Hotspot Zone</strong><br/>
         Dominant: ${escapeHtml(niceLabel(hs.dominant_hazard_type))}<br/>
         Reports: ${hs.hazard_count} (IDs: ${hs.report_ids.join(", ")})<br/>
         Priority Score: <strong>${hs.priority_score}/100</strong>`
      )
      .addTo(state.hotspotsLayer);
  });

  const bounds = [];
  reports.forEach((r) => {
    const col = SEV_COLORS[r.overall_severity] || SEV_COLORS.none;
    bounds.push([r.latitude, r.longitude]);
    const marker = L.circleMarker([r.latitude, r.longitude], {
      radius: Math.max(7, Math.min(13, 6 + r.priority_score / 18)),
      fillColor: col,
      color: "#0f172a",
      weight: 2,
      fillOpacity: 0.92,
    });
    const synthTag = r.is_synthetic ? `<span class="badge badge-synth">SYNTHETIC</span> ` : "";
    marker.bindPopup(`
      <div style="width:210px">
        <div>${synthTag}<strong>#${r.report_id}</strong> ${sevBadge(r.overall_severity)}</div>
        <div style="font-size:12px;margin-top:3px">${escapeHtml(r.location_label || "Unnamed location")}</div>
        <img src="${escapeHtml(r.annotated_image_url || r.image_url)}" alt="Report ${r.report_id}" />
        <div style="font-size:12px">Hazard: <strong>${escapeHtml(niceLabel(r.dominant_hazard_type || "none"))}</strong></div>
        <div style="font-size:12px">Priority: <strong>${r.priority_score}/100</strong> · Status: ${escapeHtml(niceLabel(r.status))}</div>
        <button class="btn btn-primary btn-sm" style="margin-top:7px;width:100%" onclick="openReportModal(${r.report_id})">Inspect &amp; Review</button>
      </div>
    `);
    marker.addTo(state.markersLayer);
  });

  if (bounds.length > 0) {
    state.mainMap.fitBounds(bounds, { padding: [36, 36], maxZoom: 16 });
  }
}

function renderCharts(summary) {
  const hazLabels = Object.keys(summary.by_hazard_type || {}).map(niceLabel);
  const hazVals = Object.values(summary.by_hazard_type || {});
  if (state.hazardChart) state.hazardChart.destroy();
  state.hazardChart = new Chart($("chart-hazards"), {
    type: "bar",
    data: {
      labels: hazLabels.length ? hazLabels : ["No data"],
      datasets: [
        {
          label: "Detections",
          data: hazVals.length ? hazVals : [0],
          backgroundColor: "#3b82f6",
          borderRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8", font: { size: 10 } }, grid: { display: false } },
        y: { ticks: { color: "#94a3b8", precision: 0 }, grid: { color: "rgba(148,163,184,0.12)" } },
      },
    },
  });

  const sevOrder = ["high", "medium", "low", "none"];
  const sevVals = sevOrder.map((k) => (summary.by_severity || {})[k] || 0);
  if (state.severityChart) state.severityChart.destroy();
  state.severityChart = new Chart($("chart-severity"), {
    type: "doughnut",
    data: {
      labels: ["High", "Medium", "Low", "None"],
      datasets: [
        {
          data: sevVals,
          backgroundColor: [SEV_COLORS.high, SEV_COLORS.medium, SEV_COLORS.low, SEV_COLORS.none],
          borderColor: "#1e293b",
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "right", labels: { color: "#cbd5e1", font: { size: 11 } } },
      },
    },
  });
}

function renderHotspotList(hotspots) {
  const el = $("hotspot-list");
  if (!hotspots.length) {
    el.innerHTML = `<p class="muted">No multi-report hotspots detected yet.</p>`;
    return;
  }
  el.innerHTML = hotspots
    .map(
      (h) => `
      <div class="hotspot-item">
        <div>
          <div style="font-weight:600;font-size:12.5px">${escapeHtml(niceLabel(h.dominant_hazard_type))} cluster</div>
          <div class="muted">${h.hazard_count} reports · r=${h.radius_meters}m · ${sevBadge(h.max_severity)}</div>
        </div>
        <div style="text-align:right">
          <div style="font-weight:700;font-size:15px">${h.priority_score}</div>
          <div class="muted">priority</div>
        </div>
      </div>`
    )
    .join("");
}

/* ---------- Submit Report ---------- */
function setupSubmitForm() {
  const fileInput = $("report-image");
  const preview = $("image-preview");
  const dropzone = $("dropzone");

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    preview.src = url;
    preview.classList.remove("hidden");
  });

  ["dragover", "dragenter"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, () => dropzone.classList.remove("dragover"))
  );

  $("btn-use-gps").addEventListener("click", () => {
    if (!navigator.geolocation) {
      alert("Geolocation is not supported by your browser.");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const { latitude, longitude } = pos.coords;
        $("rep-lat").value = latitude.toFixed(6);
        $("rep-lon").value = longitude.toFixed(6);
        state.pickerMarker.setLatLng([latitude, longitude]);
        state.pickerMap.setView([latitude, longitude], 16);
      },
      (err) => alert(`Could not get GPS location: ${err.message}`)
    );
  });

  $("btn-open-latest").addEventListener("click", () => {
    if (state.latestSubmittedId) openReportModal(state.latestSubmittedId);
  });

  $("report-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      $("submit-feedback").textContent = "Please choose a road image.";
      return;
    }
    const btn = $("btn-submit-report");
    btn.disabled = true;
    btn.textContent = "Analysing image...";
    $("submit-feedback").textContent = "Validating, stripping EXIF, running hazard detection...";

    const fd = new FormData();
    fd.append("image", file);
    fd.append("latitude", $("rep-lat").value);
    fd.append("longitude", $("rep-lon").value);
    fd.append("location_label", $("rep-label").value);
    fd.append("location_context", $("rep-context").value);
    fd.append("user_impact", $("rep-impact").value);
    fd.append("provider", $("rep-provider").value);
    fd.append("description", $("rep-desc").value);
    fd.append("auto_analyse", "true");

    try {
      const report = await apiFetch("/reports", { method: "POST", body: fd });
      state.latestSubmittedId = report.report_id;
      $("submit-feedback").textContent = `Report #${report.report_id} saved and analysed.`;
      $("submit-result-card").classList.remove("hidden");
      $("submit-result-body").innerHTML = `
        <img src="${escapeHtml(report.annotated_image_url || report.image_url)}" style="width:100%;border-radius:8px;border:1px solid var(--border);max-height:220px;object-fit:contain;background:#0b1220" />
        <div class="inline-actions mt-12">
          <strong>#${report.report_id}</strong>
          ${sevBadge(report.overall_severity)}
          <span class="badge badge-info">Priority ${report.priority_score}/100</span>
          <span class="badge badge-none">${escapeHtml(report.model_version || report.analysis_mode)}</span>
        </div>
        <p class="muted mt-12">${escapeHtml(report.ai_summary || "")}</p>
        ${report.data_quality_note ? `<p class="muted mt-12" style="color:#fcd34d">Note: ${escapeHtml(report.data_quality_note)}</p>` : ""}
      `;
      loadDashboard();
    } catch (err) {
      $("submit-feedback").textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Upload & Analyse Hazard";
    }
  });
}

/* ---------- Priority Queue ---------- */
async function loadQueue() {
  const search = $("queue-search").value.trim();
  const sort = $("queue-sort").value;
  const params = new URLSearchParams({ sort });
  if (search) params.set("search", search);

  const reports = await apiFetch(`/reports?${params.toString()}`);
  const tbody = $("queue-tbody");
  if (!reports.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted" style="text-align:center;padding:24px">No matching reports found.</td></tr>`;
    return;
  }

  tbody.innerHTML = reports
    .map((r) => {
      const b = r.priority_breakdown || {};
      const synth = r.is_synthetic ? `<span class="badge badge-synth">SYNTH</span> ` : "";
      const dupChip = r.pending_duplicate_count > 0
        ? `<span class="badge badge-medium">${r.pending_duplicate_count} dup?</span>`
        : "";
      return `
        <tr>
          <td><strong>#${r.report_id}</strong></td>
          <td><img class="thumb" src="${escapeHtml(r.annotated_image_url || r.image_url)}" alt="Report ${r.report_id}" /></td>
          <td>
            <div>${synth}<strong>${escapeHtml(niceLabel(r.dominant_hazard_type || "no hazard"))}</strong> ${dupChip}</div>
            <div class="muted">${escapeHtml(r.location_label || `${r.latitude}, ${r.longitude}`)}</div>
          </td>
          <td>
            ${sevBadge(r.overall_severity)}
            <div class="muted">score ${r.severity_score}</div>
          </td>
          <td class="prio-cell">
            <div class="prio-score-row">
              <span>${r.priority_score}/100</span>
              <span class="muted">${escapeHtml(niceLabel(r.location_context))}</span>
            </div>
            <div class="bar-track" title="Red: Severity | Amber: Repeat | Blue: Recency | Green: Context">
              <div class="bar-seg sev" style="width:${b.severity_contribution || 0}%"></div>
              <div class="bar-seg rep" style="width:${b.repeat_reports_contribution || 0}%"></div>
              <div class="bar-seg rec" style="width:${b.recency_contribution || 0}%"></div>
              <div class="bar-seg ctx" style="width:${b.location_context_contribution || 0}%"></div>
            </div>
            <div class="bar-legend">Sev ${b.severity_contribution || 0} · Rep ${b.repeat_reports_contribution || 0} · Rec ${b.recency_contribution || 0} · Ctx ${b.location_context_contribution || 0}</div>
          </td>
          <td><span class="badge badge-info">${escapeHtml(niceLabel(r.status))}</span></td>
          <td class="muted">${escapeHtml(r.analysis_mode)}</td>
          <td><button class="btn btn-secondary btn-sm" onclick="openReportModal(${r.report_id})">Inspect</button></td>
        </tr>
      `;
    })
    .join("");
}

/* ---------- Duplicates View ---------- */
async function loadDuplicates() {
  const cands = await apiFetch("/duplicates");
  $("dup-nav-badge").textContent = cands.length;
  const el = $("duplicates-list");
  if (!cands.length) {
    el.innerHTML = `<p class="muted">No pending duplicate candidates right now.</p>`;
    return;
  }

  // Fetch report images for left side
  const details = await Promise.all(
    [...new Set(cands.map((c) => c.report_id))].map((id) => apiFetch(`/reports/${id}`))
  );
  const byId = Object.fromEntries(details.map((d) => [d.report_id, d]));

  el.innerHTML = cands
    .map((c) => {
      const left = byId[c.report_id];
      const leftImg = left ? left.annotated_image_url || left.image_url : "";
      return `
        <div class="dup-card">
          <div class="inline-actions" style="justify-content:space-between">
            <strong>Report #${c.report_id} &harr; Report #${c.possible_duplicate_report_id}</strong>
            <span class="badge badge-medium">Match ${Math.round(c.combined_score * 100)}%</span>
          </div>
          <div class="dup-imgs">
            <div>
              <img src="${escapeHtml(leftImg)}" alt="Report ${c.report_id}" />
              <div class="muted mt-12">#${c.report_id}: ${escapeHtml(left?.location_label || "")}</div>
            </div>
            <div>
              <img src="${escapeHtml(c.candidate_image_url || "")}" alt="Report ${c.possible_duplicate_report_id}" />
              <div class="muted mt-12">#${c.possible_duplicate_report_id}: ${escapeHtml(c.candidate_location_label || "")}</div>
            </div>
          </div>
          <div class="metric-row">
            <span class="metric-chip">Distance: <strong>${c.geo_distance}m</strong></span>
            <span class="metric-chip">Image Sim: <strong>${(c.image_similarity * 100).toFixed(0)}%</strong></span>
            <span class="metric-chip">Text Sim: <strong>${(c.text_similarity * 100).toFixed(0)}%</strong></span>
            <span class="metric-chip">Same Class: <strong>${c.same_hazard_type ? "Yes" : "No"}</strong></span>
          </div>
          <div class="inline-actions">
            <button class="btn btn-danger btn-sm" onclick="reviewDuplicate(${c.candidate_id}, 'confirmed_duplicate')">Confirm Duplicate</button>
            <button class="btn btn-secondary btn-sm" onclick="reviewDuplicate(${c.candidate_id}, 'not_duplicate')">Not a Duplicate</button>
            <button class="btn btn-secondary btn-sm" onclick="openReportModal(${c.report_id})">Open #${c.report_id}</button>
          </div>
        </div>
      `;
    })
    .join("");
}

window.reviewDuplicate = async (candidateId, reviewStatus) => {
  await apiFetch(`/duplicates/${candidateId}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ review_status: reviewStatus }),
  });
  await Promise.all([loadDuplicates(), loadDashboard()]);
};

/* ---------- Settings & Evaluation ---------- */
async function loadSettingsView() {
  const [health, cfg, evalData] = await Promise.all([
    apiFetch("/health"),
    apiFetch("/config"),
    apiFetch("/evaluation/report"),
  ]);

  $("gemini-status-box").innerHTML = `
    <div><strong>API Key Configured:</strong> ${health.gemini_configured ? '<span class="badge badge-low">Yes</span>' : '<span class="badge badge-medium">No (using baseline)</span>'}</div>
    <div><strong>Primary Model:</strong> <code>${escapeHtml(health.gemini_model)}</code></div>
    <div><strong>Fallback Chain:</strong> ${health.gemini_model_chain.map((m) => `<code>${escapeHtml(m)}</code>`).join(" &rarr; ")}</div>
    <div><strong>Detector Provider Setting:</strong> <code>${escapeHtml(health.detector_provider)}</code></div>
    <div><strong>Database Backend:</strong> <code>${escapeHtml(health.database_backend)}</code></div>
  `;

  $("config-weights-box").innerHTML = `
    <p class="muted" style="margin-bottom:8px"><strong>Priority Weights</strong> (sum = 1.00)</p>
    <div class="stack-sm" style="margin-bottom:12px">
      ${Object.entries(cfg.priority_weights)
        .map(([k, v]) => `<div>${escapeHtml(niceLabel(k))}: <strong>${Math.round(v * 100)}%</strong></div>`)
        .join("")}
    </div>
    <p class="muted" style="margin-bottom:8px"><strong>Severity Rubric Weights</strong> (independent of detector confidence)</p>
    <div class="stack-sm">
      ${Object.entries(cfg.severity_rubric_weights)
        .map(([k, v]) => `<div>${escapeHtml(niceLabel(k))}: <strong>${Math.round(v * 100)}%</strong></div>`)
        .join("")}
    </div>
  `;

  $("evaluation-report-content").textContent = evalData.markdown;
}

/* ---------- Detail & Review Modal ---------- */
window.openReportModal = async (reportId) => {
  state.activeReportId = reportId;
  const r = await apiFetch(`/reports/${reportId}`);
  const synth = r.is_synthetic ? `<span class="badge badge-synth">SYNTHETIC DEMO</span> ` : "";

  $("modal-title").innerHTML = `${synth}Report #${r.report_id} — ${escapeHtml(niceLabel(r.dominant_hazard_type || "no hazard"))}`;
  $("modal-subtitle").textContent = `${r.location_label || "Unnamed location"} (${r.latitude}, ${r.longitude}) · ${r.model_version || r.analysis_mode}`;

  const detHtml = r.detections.length
    ? r.detections
        .map(
          (d) => `
          <div class="det-card">
            <div class="inline-actions" style="justify-content:space-between">
              <div><strong>${escapeHtml(niceLabel(d.hazard_type))}</strong> ${sevBadge(d.severity)}</div>
              <div class="muted">Severity Score: <strong>${d.severity_score}/100</strong> · Model Confidence (certainty only): <strong>${(d.confidence * 100).toFixed(0)}%</strong></div>
            </div>
            <div class="muted mt-12">${escapeHtml(d.explanation || "")}</div>
            <div class="muted" style="margin-top:4px">
              BBox: <code>[${d.bbox.join(", ")}]</code> · Rel. area: ${(d.severity_factors.relative_bbox_area * 100).toFixed(1)}% · Pos: ${d.severity_factors.position_component} · Impact: ${d.severity_factors.user_impact_component}
            </div>
          </div>`
        )
        .join("")
    : `<p class="muted">No hazards detected in this image.</p>`;

  const reviewLogHtml = r.review_actions.length
    ? r.review_actions
        .map(
          (a) => `<div class="muted">&bull; <strong>${escapeHtml(niceLabel(a.action))}</strong> by ${escapeHtml(a.reviewer_name)} — ${escapeHtml(a.remarks || "(no remarks)")} <span style="opacity:.7">(${new Date(a.created_at).toLocaleString()})</span></div>`
        )
        .join("")
    : `<p class="muted">No human review actions recorded yet.</p>`;

  const b = r.priority_breakdown || {};
  $("modal-body").innerHTML = `
    <div class="compare-imgs">
      <figure>
        <img src="${escapeHtml(r.image_url)}" alt="Sanitized original" />
        <figcaption>Sanitized Original (EXIF stripped · ${r.image_width}&times;${r.image_height})</figcaption>
      </figure>
      <figure>
        <img src="${escapeHtml(r.annotated_image_url || r.image_url)}" alt="Annotated detections" />
        <figcaption>Annotated Detections (Color = Severity, Label shows separate Confidence)</figcaption>
      </figure>
    </div>

    ${r.data_quality_note ? `<div class="code-box" style="border-color:#f59e0b;color:#fde68a"><strong>Quality / Engine Note:</strong> ${escapeHtml(r.data_quality_note)}</div>` : ""}

    <div class="det-card">
      <div class="inline-actions" style="justify-content:space-between">
        <div>
          <strong>Maintenance Priority: ${r.priority_score}/100</strong>
          &nbsp;${sevBadge(r.overall_severity)}
          &nbsp;<span class="badge badge-info">${escapeHtml(niceLabel(r.status))}</span>
        </div>
        <div class="inline-actions">
          <button class="btn btn-secondary btn-sm" id="btn-rerun-auto">Re-run (Auto)</button>
          <button class="btn btn-secondary btn-sm" id="btn-gen-brief">Generate Gemini Brief</button>
        </div>
      </div>
      <div class="muted mt-12">
        Severity (${b.severity_contribution || 0} pts) + Repeat Reports (${b.repeat_reports_contribution || 0} pts, ${b.repeat_report_count || 0} nearby) + Recency (${b.recency_contribution || 0} pts, ${b.age_days || 0}d old) + Context (${b.location_context_contribution || 0} pts, ${escapeHtml(niceLabel(r.location_context))})
      </div>
      <p class="mt-12" id="modal-ai-summary" style="margin-bottom:0">${escapeHtml(r.ai_summary || "No maintenance brief generated yet.")}</p>
    </div>

    <div>
      <h3>Detections (${r.detections.length})</h3>
      ${detHtml}
    </div>

    <div class="review-grid">
      <div class="det-card">
        <h3>Human Review Action</h3>
        <div class="stack-sm">
          <select id="rev-action">
            <option value="accept">Accept Report</option>
            <option value="under_review">Mark Under Review</option>
            <option value="resolve">Mark Resolved</option>
            <option value="reject">Reject Report</option>
            <option value="severity_override">Override Severity Only</option>
          </select>
          <select id="rev-sev-override">
            <option value="">Keep Estimated Severity</option>
            <option value="high">Override: High</option>
            <option value="medium">Override: Medium</option>
            <option value="low">Override: Low</option>
            <option value="none">Override: None</option>
          </select>
          <input type="text" id="rev-name" value="Admin Reviewer" placeholder="Reviewer name" />
          <textarea id="rev-remarks" rows="2" placeholder="Inspection remarks..."></textarea>
          <button class="btn btn-primary btn-sm" id="btn-submit-review">Save Review Decision</button>
        </div>
      </div>
      <div class="det-card">
        <h3>Review Audit History</h3>
        <div class="stack-sm">${reviewLogHtml}</div>
      </div>
    </div>
  `;

  $("btn-rerun-auto").onclick = async () => {
    $("btn-rerun-auto").disabled = true;
    $("btn-rerun-auto").textContent = "Running...";
    await apiFetch(`/reports/${reportId}/analyse`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: "auto" }),
    });
    await openReportModal(reportId);
    loadDashboard();
  };

  $("btn-gen-brief").onclick = async () => {
    $("btn-gen-brief").disabled = true;
    $("btn-gen-brief").textContent = "Generating...";
    const res = await apiFetch(`/reports/${reportId}/summary`, { method: "POST" });
    $("modal-ai-summary").innerHTML = `${escapeHtml(res.summary)} <span class="badge badge-info">${escapeHtml(res.source)}</span>`;
    $("btn-gen-brief").disabled = false;
    $("btn-gen-brief").textContent = "Generate Gemini Brief";
  };

  $("btn-submit-review").onclick = async () => {
    const payload = {
      action: $("rev-action").value,
      reviewer_name: $("rev-name").value || "Admin Reviewer",
      remarks: $("rev-remarks").value || null,
      severity_override: $("rev-sev-override").value || null,
    };
    await apiFetch(`/reports/${reportId}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    await openReportModal(reportId);
    loadDashboard();
    loadQueue();
  };

  $("detail-modal").classList.remove("hidden");
};

function setupModal() {
  $("modal-close").addEventListener("click", () => $("detail-modal").classList.add("hidden"));
  $("detail-modal").addEventListener("click", (e) => {
    if (e.target === $("detail-modal")) $("detail-modal").classList.add("hidden");
  });
}

/* ---------- Init ---------- */
document.addEventListener("DOMContentLoaded", async () => {
  setupNavigation();
  initMaps();
  setupSubmitForm();
  setupModal();

  ["filter-severity", "filter-status", "filter-hazard", "filter-synthetic"].forEach((id) =>
    $(id).addEventListener("change", loadDashboard)
  );
  $("btn-refresh-map").addEventListener("click", loadDashboard);
  $("queue-search").addEventListener("input", loadQueue);
  $("queue-sort").addEventListener("change", loadQueue);

  $("btn-test-gemini").addEventListener("click", async () => {
    $("gemini-test-output").textContent = "Testing Google AI Studio Gemini connection...";
    const res = await apiFetch("/gemini/test");
    if (res.ok) {
      $("gemini-test-output").innerHTML = `<span style="color:#86efac">Connected! Model: <code>${escapeHtml(res.model_used)}</code> · Reply: "${escapeHtml(res.reply)}"</span>`;
    } else {
      $("gemini-test-output").innerHTML = `<span style="color:#fcd34d">${escapeHtml(res.message)}</span>`;
    }
  });

  $("btn-seed-demo").addEventListener("click", async () => {
    const res = await apiFetch("/admin/seed?force=true", { method: "POST" });
    alert(`Added ${res.seeded_reports} clearly labeled synthetic demo reports.`);
    loadDashboard();
  });

  await loadHealthAndConfig();
  await loadDashboard();
});
