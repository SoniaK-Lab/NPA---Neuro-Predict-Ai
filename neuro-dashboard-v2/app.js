"use strict";

const icons = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  users: '<path d="M16 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="10" cy="7" r="4"/><path d="M17 4a4 4 0 0 1 0 8m4 9v-2a4 4 0 0 0-3-3.87"/>',
  chart: '<path d="M3 20h18M5 16l5-6 4 3 6-9"/><circle cx="10" cy="10" r="1.5"/><circle cx="14" cy="13" r="1.5"/>',
  brain: '<path d="M12 5c-2-4-7-2-7 2-4 1-4 6-2 8-1 4 3 7 6 6 2 2 3 0 3-2V5Zm0 0c2-4 7-2 7 2 4 1 4 6 2 8 1 4-3 7-6 6-2 2-3 0-3-2"/><path d="M5 9c3-1 5 1 5 3m-7 3c3-1 5 0 7 2m9-8c-3-1-5 1-5 3m7 3c-3-1-5 0-7 2"/>',
  shield: '<path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z"/><path d="m9 12 2 2 4-5"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  activity: '<path d="M2 12h5l3-8 4 16 3-8h5"/>',
  heart: '<path d="M20.8 8.6c0 4.5-8.8 10.4-8.8 10.4S3.2 13.1 3.2 8.6c0-5.4 6.1-7.3 8.8-2.7 2.7-4.6 8.8-2.7 8.8 2.7Z"/><path d="M7 12h3l1-3 2 6 2-3h3"/>',
  pulse: '<path d="M3 12h4l3-7 4 14 3-7h4"/><circle cx="12" cy="12" r="10"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 17v4h16v-4"/>',
  search: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>'
};

function icon(name) {
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + icons[name] + '</svg>';
}

document.querySelectorAll("[data-icon]").forEach(el => { el.innerHTML = icon(el.dataset.icon); });

const cohorts = {
  Normal: { title: "کنترل سالم", color: "#13898b", tint: "#e5f5f2", accent: "#087477" },
  Alzheimer: { title: "آلزایمر", color: "#5978b9", tint: "#eaf0fc", accent: "#4364a8" },
  Parkinson: { title: "پارکینسون", color: "#e0a74c", tint: "#fff3de", accent: "#996519" }
};
const labels = ["Normal", "Alzheimer", "Parkinson"];
function makeRecord(row, index, source) {
  return {
    id: row[0], birth: row[1], gender: row[2], visit: row[3], diagnosis: row[4],
    mmse: Number(row[5]), moca: Number(row[6]), amyloid: Number(row[7]),
    tau: Number(row[8]), dopamine: Number(row[9]), hippocampus: Number(row[10]),
    thickness: Number(row[11]), index, source
  };
}
const byVisit = (a,b) => b.visit.localeCompare(a.visit) || a.id.localeCompare(b.id);
const records = window.NP_DATA.map((row,index) =>
  makeRecord(row,index,row[0].startsWith("SYN_GEN_") ? "generated" : "base")).sort(byVisit);
let nextIndex = records.length;
const format = value => new Intl.NumberFormat("fa-IR").format(value);
const decimal = value => new Intl.NumberFormat("fa-IR", { maximumFractionDigits: 1 }).format(value);
const viewNames = { overview: "نمای کلی", patients: "بیماران", analytics: "تحلیل داده‌ها", model: "وضعیت مدل", quality: "کیفیت داده", import: "ورود داده محلی", voice: "داده واقعی صوت", telemon: "UPDRS واقعی", mri: "MRI واقعی" };
let view = "overview";
let search = "";
let filter = "all";
let page = 0;
let months = 12;
let cohortGender = "all";
let cohortYear = "all";
let cohortSource = "all";
let sortBy = "visit";
let measure = "mmse";
const measures = {
  mmse: "MMSE", moca: "MoCA", amyloid: "آمیلوئید بتا", tau: "تاو",
  dopamine: "دوپامین", hippocampus: "حجم هیپوکامپ", thickness: "ضخامت قشر"
};
function activeRecords() {
  return records.filter(r => (cohortGender === "all" || r.gender === cohortGender) &&
    (cohortYear === "all" || r.visit.slice(0, 4) === cohortYear) &&
    (cohortSource === "all" || cohortSource === r.source));
}
function currentCounts() {
  const group = activeRecords();
  return Object.fromEntries(labels.map(label => [label, group.filter(r => r.diagnosis === label).length]));
}
function percent(n, total) {
  return total ? decimal(n / total * 100) : format(0);
}
function cohortControls() {
  const years = [...new Set(records.map(r => r.visit.slice(0, 4)))].sort().reverse();
  return '<section class="cohort-controls" aria-label="فیلترهای جمعیت"><strong>فیلتر جمعیت</strong>' +
    '<label>جنسیت <select class="select" id="cohort-gender"><option value="all">همه</option>' +
    [["female","زن"],["male","مرد"]].map(([v,t]) => '<option value="' + v + '"' + (cohortGender === v ? ' selected' : '') + '>' + t + '</option>').join("") +
    '</select></label><label>سال مراجعه <select class="select" id="cohort-year"><option value="all">همه سال‌ها</option>' +
    years.map(y => '<option value="' + y + '"' + (cohortYear === y ? ' selected' : '') + '>' + y + '</option>').join("") +
    '</select></label><label>منبع <select class="select" id="cohort-source">' +
    [["all","همه"],["base","پایه"],["generated","تولیدشده"],["local","فایل محلی"]].map(([v,t]) => '<option value="' + v + '"' +
      (cohortSource === v ? ' selected' : '') + '>' + t + '</option>').join("") +
    '</select></label><button class="secondary" id="reset-cohort">پاک کردن فیلترها</button>' +
    '<span class="sub" role="status">' + format(activeRecords().length) + ' رکورد</span></section>';
}
const content = document.getElementById("content");
const dialog = document.getElementById("detail");

function age(record) {
  const birth = new Date(record.birth + "T00:00:00Z");
  const visit = new Date(record.visit + "Z");
  let years = visit.getUTCFullYear() - birth.getUTCFullYear();
  if (visit.getUTCMonth() < birth.getUTCMonth() ||
      (visit.getUTCMonth() === birth.getUTCMonth() && visit.getUTCDate() < birth.getUTCDate())) years--;
  return years;
}

function heading(title, subtitle, action = "") {
  return '<section class="page-head"><div><div class="eyebrow">NEUROPREDICT / RESEARCH</div><h1>' +
    title + '</h1><p class="sub">' + subtitle + '</p></div>' + action + '</section>';
}

function exportButton() {
  return '<button class="secondary" id="export">' + icon("download") + 'خروجی CSV</button>';
}

function metric(title, value, note, symbol, tint, accent) {
  return '<article class="metric" style="--tint:' + tint + ';--accent:' + accent + '">' +
    '<div class="metric-top"><span class="metric-label">' + title + '</span><span class="icon-box">' +
    icon(symbol) + '</span></div><div class="metric-value">' + format(value) +
    '</div><div class="metric-note">' + note + '</div></article>';
}

function metrics() {
  const total = activeRecords().length;
  const counts = currentCounts();
  return '<section class="metrics" aria-label="آمار بیماران">' +
    metric("کل بیماران", total, "رکورد مصنوعی ثبت‌شده", "users", "#e5f5f2", "#087477") +
    metric("کنترل سالم", counts.Normal, percent(counts.Normal, total) + "% از کل", "heart", cohorts.Normal.tint, cohorts.Normal.accent) +
    metric("آلزایمر", counts.Alzheimer, percent(counts.Alzheimer, total) + "% از کل", "brain", cohorts.Alzheimer.tint, cohorts.Alzheimer.accent) +
    metric("پارکینسون", counts.Parkinson, percent(counts.Parkinson, total) + "% از کل", "pulse", cohorts.Parkinson.tint, cohorts.Parkinson.accent) + '</section>';
}

function trendData() {
  const group = activeRecords();
  if (!group.length) return [];
  const latest = new Date(group[0].visit + "Z");
  const result = [];
  for (let offset = months - 1; offset >= 0; offset--) {
    const date = new Date(Date.UTC(latest.getUTCFullYear(), latest.getUTCMonth() - offset, 1));
    result.push({ key: date.toISOString().slice(0, 7), values: [0, 0, 0] });
  }
  const lookup = new Map(result.map(item => [item.key, item]));
  group.forEach(record => {
    const bucket = lookup.get(record.visit.slice(0, 7));
    if (bucket) bucket.values[labels.indexOf(record.diagnosis)]++;
  });
  return result;
}

function trendPanel() {
  const buckets = trendData();
  if (!buckets.length) return '<article class="panel"><h2>روند مراجعه</h2><p class="sub" role="status">داده‌ای برای فیلتر انتخاب‌شده وجود ندارد.</p></article>';
  const width = 620, height = 220, left = 37, right = 12, top = 14, bottom = 32;
  const max = Math.max(10, Math.ceil(Math.max(...buckets.flatMap(b => b.values)) / 20) * 20);
  const x = i => left + i * (width - left - right) / (buckets.length - 1);
  const y = v => top + (max - v) * (height - top - bottom) / max;
  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const value = max * i / 4;
    grid += '<line x1="' + left + '" x2="' + (width-right) + '" y1="' + y(value) + '" y2="' + y(value) + '" stroke="#dfe7ed" stroke-dasharray="4 4"/>' +
      '<text x="' + (left-7) + '" y="' + (y(value)+4) + '" text-anchor="end" fill="#718597" font-size="11">' + format(Math.round(value)) + '</text>';
  }
  const series = labels.map((label, j) => {
    const points = buckets.map((bucket, i) => [x(i), y(bucket.values[j])]);
    const line = points.map((point, i) => (i ? "L" : "M") + point[0] + " " + point[1]).join(" ");
    const area = j === 0 ? '<path d="' + line + ' L' + x(buckets.length-1) + ' ' + y(0) + ' L' + x(0) + ' ' + y(0) + ' Z" fill="url(#area)"/>' : "";
    const dots = points.map((point, i) => '<circle cx="' + point[0] + '" cy="' + point[1] + '" r="3" fill="' + cohorts[label].color + '"><title>' +
      buckets[i].key + ' · ' + cohorts[label].title + ' · ' + format(buckets[i].values[j]) + '</title></circle>').join("");
    return area + '<path d="' + line + '" stroke="' + cohorts[label].color + '" stroke-width="2.7" stroke-linejoin="round" fill="none"/>' + dots;
  }).join("");
  const tickStep = Math.ceil(buckets.length / 6);
  const ticks = buckets.map((bucket, i) => i % tickStep === 0 || i === buckets.length-1 ?
    '<text x="' + x(i) + '" y="' + (height-8) + '" text-anchor="middle" fill="#718597" font-size="10">' + bucket.key.slice(2).replace("-", "/") + '</text>' : "").join("");
  return '<article class="panel"><div class="panel-head"><div><h2>روند مراجعه</h2><p class="sub">تعداد مراجعات ماهانه به تفکیک گروه</p></div>' +
    '<select id="months" class="select" aria-label="بازه نمودار">' + [6,12,24].map(n => '<option value="' + n + '"' + (n === months ? " selected" : "") + '>' + format(n) + ' ماه</option>').join("") +
    '</select></div><div class="chart-wrap"><svg viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-label="نمودار روند ماهانه">' +
    '<defs><linearGradient id="area" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#13898b" stop-opacity=".19"/><stop offset="1" stop-color="#13898b" stop-opacity=".01"/></linearGradient></defs>' +
    grid + series + ticks + '</svg></div><div class="chart-legend">' + labels.map(label =>
      '<span class="legend-item"><i class="dot" style="--dot:' + cohorts[label].color + '"></i>' + cohorts[label].title + '</span>').join("") + '</div></article>';
}

function cohortPanel() {
  const total = activeRecords().length;
  if (!total) return '<article class="panel"><h2>توزیع گروه‌ها</h2><p class="sub" role="status">داده‌ای برای نمایش وجود ندارد.</p></article>';
  const counts = currentCounts();
  let position = 0;
  const segments = labels.map(label => {
    const start = position;
    position += total ? counts[label] / total * 100 : 0;
    return cohorts[label].color + " " + start + "% " + position + "%";
  }).join(",");
  return '<article class="panel"><div class="panel-head"><div><h2>توزیع گروه‌ها</h2><p class="sub">ترکیب جمعیت داده‌های مصنوعی</p></div></div>' +
    '<div class="donut" style="background:conic-gradient(' + segments + ')" role="img" aria-label="توزیع گروه‌های بیماران"><div class="donut-inner"><b>' +
    format(total) + '</b><small>بیمار</small></div></div><div class="cohort-list">' + labels.map(label =>
      '<div class="cohort-row"><span class="legend-item"><i class="dot" style="--dot:' + cohorts[label].color + '"></i>' + cohorts[label].title +
      '</span><b>' + percent(counts[label], total) + '%</b></div>').join("") + '</div></article>';
}

function filteredRecords() {
  const query = search.trim().toLowerCase();
  const result = activeRecords().filter(record => (filter === "all" || record.diagnosis === filter) &&
    (!query || record.id.toLowerCase().includes(query)));
  if (sortBy === "mmse" || sortBy === "moca") result.sort((a,b) => a[sortBy] - b[sortBy] || b.visit.localeCompare(a.visit));
  else if (sortBy === "oldest") result.sort((a,b) => a.visit.localeCompare(b.visit));
  return result;
}

function tablePanel() {
  return '<section class="panel table-panel"><div class="table-header"><div><h2>' + (view === "overview" ? "آخرین بیماران" : "فهرست بیماران") +
    '</h2><p class="sub">پرونده‌ها و اطلاعات شناختی جمعیت انتخاب‌شده</p></div><div class="table-controls">' +
    '<label class="search">' + icon("search") + '<input id="search" placeholder="جست‌وجوی شناسه" aria-label="جست‌وجوی شناسه بیمار" value=""></label>' +
    '<select id="filter" class="select" aria-label="گروه تشخیصی"><option value="all">همه گروه‌ها</option>' +
    labels.map(label => '<option value="' + label + '">' + cohorts[label].title + '</option>').join("") +
    '</select><select id="sort" class="select" aria-label="مرتب‌سازی">' +
    [["visit","جدیدترین مراجعه"],["oldest","قدیمی‌ترین مراجعه"],["mmse","کمترین MMSE"],["moca","کمترین MoCA"]].map(([v,t]) =>
      '<option value="' + v + '"' + (sortBy === v ? ' selected' : '') + '>' + t + '</option>').join("") +
    '</select></div></div><div id="table-body"></div></section>';
}

function renderTable() {
  const target = document.getElementById("table-body");
  if (!target) return;
  const filtered = filteredRecords();
  const size = view === "overview" ? 6 : 15;
  const pages = Math.max(1, Math.ceil(filtered.length / size));
  page = Math.min(page, pages - 1);
  const rows = filtered.slice(page * size, (page + 1) * size);
  target.innerHTML = rows.length ? '<div class="table-scroll"><table><thead><tr><th>شناسه بیمار</th><th>گروه تشخیصی</th><th>سن</th><th>MMSE</th><th>MoCA</th><th></th></tr></thead><tbody>' +
    rows.map(record => {
      const c = cohorts[record.diagnosis];
      return '<tr><td><div class="patient-cell"><span class="patient-avatar">NP</span><span class="patient-id">' + record.id +
        '</span></div></td><td><span class="badge" style="--tint:' + c.tint + ';--accent:' + c.accent + '">' + c.title +
        '</span></td><td>' + format(age(record)) + '</td><td>' + decimal(record.mmse) + '</td><td>' + decimal(record.moca) +
        '</td><td><button class="detail-btn" data-detail="' + record.index + '">جزئیات</button></td></tr>';
    }).join("") + '</tbody></table></div>' +
    '<div class="table-footer"><span>' + format(page * size + 1) + ' تا ' + format(Math.min((page+1)*size, filtered.length)) +
    ' از ' + format(filtered.length) + '</span><div class="pager"><button data-page="-1"' + (page === 0 ? " disabled" : "") +
    '>قبلی</button><button data-page="1"' + (page >= pages-1 ? " disabled" : "") + '>بعدی</button></div></div>' :
    '<div class="empty">رکوردی با این جست‌وجو پیدا نشد.</div>';
}

function analysisPanel() {
  const measures = [["MMSE", "mmse", 30], ["MoCA", "moca", 30]];
  return '<section class="info-grid">' + measures.map(([title, key, max]) =>
    '<article class="panel"><h2>میانگین ' + title + '</h2><p>مقایسه گروه‌ها در داده‌های مصنوعی</p>' +
    labels.map(label => {
      const group = activeRecords().filter(r => r.diagnosis === label);
      const mean = group.length ? group.reduce((sum, r) => sum + r[key], 0) / group.length : 0;
      return '<div class="cohort-row"><span>' + cohorts[label].title + '</span><b>' + decimal(mean) + ' / ' + format(max) +
        '</b></div><div style="background:#e8eef2;border-radius:8px;height:9px;margin:9px 0 18px;overflow:hidden"><div style="height:100%;width:' +
        (mean/max*100) + '%;background:' + cohorts[label].color + ';border-radius:8px"></div></div>';
    }).join("") + '</article>').join("") + '</section>';
}

// Linear interpolation on sorted observations.
function quantile(values, q) {
  if (!values.length) return null;
  const position = (values.length - 1) * q;
  const lower = Math.floor(position);
  return values[lower] + (values[Math.ceil(position)] - values[lower]) * (position - lower);
}
function distributionPanel() {
  const group = activeRecords().filter(r => Number.isFinite(r[measure]));
  const values = group.map(r => r[measure]).sort((a,b) => a-b);
  const title = '<div class="panel-head"><div><h2>توزیع شاخص</h2><p class="sub">مقایسه توصیفی گروه‌های انتخاب‌شده</p></div>' +
    '<select class="select" id="measure" aria-label="شاخص آماری">' +
    Object.entries(measures).map(([key,label]) => '<option value="' + key + '"' + (key === measure ? ' selected' : '') + '>' + label + '</option>').join("") + '</select></div>';
  if (!values.length) return '<section class="panel distribution">' + title + '<p class="empty">داده‌ای برای این فیلتر وجود ندارد.</p></section>';
  const min = values[0], max = values[values.length-1], binCount = min === max ? 1 : 8;
  const width = (max-min)/binCount;
  const bins = Array.from({length:binCount}, (_,i) => ({
    low:min+i*width, high:min+(i+1)*width, counts:[0,0,0]
  }));
  group.forEach(r => {
    const i = width ? Math.min(binCount-1, Math.floor((r[measure]-min)/width)) : 0;
    const j = labels.indexOf(r.diagnosis);
    if (j >= 0) bins[i].counts[j]++;
  });
  const peak = Math.max(1, ...bins.map(b => b.counts.reduce((a,c) => a+c,0)));
  const bars = bins.map(b => {
    const n = b.counts.reduce((a,c) => a+c,0);
    const range = decimal(b.low) + (width ? ' تا ' + decimal(b.high) : '');
    return '<div class="hist-row"><span class="hist-range">' + range + '</span><div class="hist-track" role="img" aria-label="' +
      range + '، ' + format(n) + ' رکورد">' + b.counts.map((count,j) =>
      '<i style="width:' + count/peak*100 + '%;background:' + cohorts[labels[j]].color + '"></i>').join("") +
      '</div><b>' + format(n) + '</b></div>';
  }).join("");
  const stats = labels.map(label => {
    const v = group.filter(r => r.diagnosis === label).map(r => r[measure]).sort((a,b) => a-b);
    const show = n => n === null ? "—" : decimal(n);
    return '<tr><td>' + cohorts[label].title + '</td><td>' + format(v.length) + '</td><td>' +
      show(v.length ? v.reduce((a,b) => a+b,0)/v.length : null) + '</td><td>' + show(quantile(v,.5)) +
      '</td><td>' + show(quantile(v,.25)) + ' – ' + show(quantile(v,.75)) + '</td></tr>';
  }).join("");
  return '<section class="panel distribution">' + title + '<div class="histogram">' + bars + '</div>' +
    '<div class="chart-legend">' + labels.map(label => '<span class="legend-item"><i class="dot" style="--dot:' +
      cohorts[label].color + '"></i>' + cohorts[label].title + '</span>').join("") + '</div>' +
    '<div class="table-scroll"><table><thead><tr><th>گروه</th><th>تعداد</th><th>میانگین</th><th>میانه</th><th>چارک اول تا سوم</th></tr></thead><tbody>' +
    stats + '</tbody></table></div><p class="sub">بازه‌های نمودار بر اساس کمینه و بیشینه جمعیت انتخاب‌شده ساخته می‌شوند.</p></section>';
}

function mriPanel() {
  const m = window.NP_MRI;
  return heading("MRI واقعی", "نمونه تصویربرداری ساختاری T1 از OpenNeuro") +
    '<div class="notice">این نمونه برچسب آلزایمر یا پارکینسون ندارد و برای نمایش قالب تصویربرداری است.</div>' +
    '<section class="info-grid"><article class="panel"><h2>برش نمایشی</h2>' +
    '<img class="mri-preview" alt="برش خاکستری از MRI واقعی T1" src="' + m.preview + '">' +
    '<p class="sub">برش ' + format(m.slice_index) + ' در فضای وکسل بازجهت‌دهی‌شده. شدت و نسبت پیکسل‌ها برای نمایش تنظیم شده‌اند.</p></article>' +
    '<article class="panel"><h2>مشخصات و منبع</h2><dl><div><dt>مجموعه</dt><dd>' + m.dataset +
    '</dd></div><div><dt>ابعاد حجم</dt><dd dir="ltr">' + m.shape.join(" × ") +
    '</dd></div><div><dt>اندازه وکسل (mm)</dt><dd dir="ltr">' + m.voxel_mm.join(" × ") +
    '</dd></div><div><dt>مجوز</dt><dd>' + m.license + '</dd></div></dl>' +
    '<p class="sub"><a href="https://doi.org/' + m.doi + '" target="_blank" rel="noopener noreferrer">صفحه مجموعه و استناد</a></p>' +
    '<p class="sub"><a href="' + m.source_url + '" target="_blank" rel="noopener noreferrer">دریافت NIfTI از منبع اصلی</a></p>' +
    '<p class="sub">نمونه اصلی با اسکریپت mri/fetch_mri.py در پروژه دریافت می‌شود.</p></article></section>';
}

let voiceStatus = "all";
let voicePage = 0;
const voiceDecimal = n => new Intl.NumberFormat("fa-IR", { maximumFractionDigits: 4 }).format(n);
function exportVoice() {
  const rows = window.NP_VOICE.filter(r => voiceStatus === "all" || r.status === Number(voiceStatus));
  const csv = ["subject,recording,status,fo_hz,jitter_pct,shimmer,hnr_db,rpde,ppe,source",
    ...rows.map(r => [r.subject,r.recording,r.status,r.fo,r.jitter,r.shimmer,r.hnr,r.rpde,r.ppe,
      "UCI Parkinsons Little 2007 DOI 10.24432/C59C74 CC BY 4.0"].join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], {type:"text/csv;charset=utf-8"}));
  const a = document.createElement("a"); a.href = url; a.download = "uci-parkinsons-voice.csv"; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function voicePanel() {
  const all = window.NP_VOICE;
  const filtered = all.filter(r => voiceStatus === "all" || r.status === Number(voiceStatus));
  const size = 15, pages = Math.max(1, Math.ceil(filtered.length / size));
  voicePage = Math.min(voicePage, pages-1);
  const rows = filtered.slice(voicePage*size, (voicePage+1)*size);
  const subjects = new Set(all.map(r => r.subject)).size;
  const groupStats = [0,1].map(status => {
    const group = all.filter(r => r.status === status);
    const mean = key => voiceDecimal(group.reduce((sum,r) => sum+r[key],0)/group.length);
    return '<tr><td>' + (status ? "پارکینسون" : "کنترل") + '</td><td>' + format(group.length) +
      '</td><td>' + mean("jitter") + '</td><td>' + mean("hnr") + '</td></tr>';
  }).join("");
  return heading("داده واقعی صوت", "اندازه‌گیری‌های صوتی مجموعه Parkinsons از مخزن UCI", '<button class="secondary" id="export-voice">' + icon("download") + 'خروجی CSV</button>') +
    '<div class="notice">این مجموعه مستقل از پرونده‌های مصنوعی است. هر ردیف یک ضبط صوت است و هر فرد چند ضبط دارد.</div>' +
    '<section class="metrics">' +
    metric("ضبط‌های صوتی", all.length, "رکورد مشاهده‌شده", "activity", "#e5f5f2", "#087477") +
    metric("کدهای افراد", subjects, "کد یکتای موجود در فایل", "users", "#eaf0fc", "#4364a8") +
    '</section><section class="panel"><h2>خلاصه گروه‌ها</h2><p class="sub">میانگین‌ها بر اساس ضبط محاسبه شده‌اند.</p>' +
    '<div class="table-scroll"><table><thead><tr><th>گروه</th><th>ضبط</th><th>Jitter (%)</th><th>HNR (dB)</th></tr></thead><tbody>' +
    groupStats + '</tbody></table></div></section>' +
    '<section class="panel table-panel voice-table"><div class="table-header"><div><h2>رکوردهای صوتی</h2><p class="sub">شناسه‌ها برای نمایش بازشماری شده‌اند.</p></div>' +
    '<select id="voice-status" class="select" aria-label="گروه صوتی">' +
    [["all","همه"],["0","کنترل"],["1","پارکینسون"]].map(([v,t]) => '<option value="' + v + '"' +
      (voiceStatus === v ? ' selected' : '') + '>' + t + '</option>').join("") + '</select></div>' +
    '<div class="table-scroll"><table><thead><tr><th>ضبط</th><th>فرد</th><th>گروه</th><th>Fo (Hz)</th><th>Jitter (%)</th><th>Shimmer</th><th>HNR (dB)</th><th>PPE</th></tr></thead><tbody>' +
    rows.map(r => '<tr><td>' + r.recording + '</td><td>' + r.subject + '</td><td>' + (r.status ? "پارکینسون" : "کنترل") +
      '</td><td>' + voiceDecimal(r.fo) + '</td><td>' + voiceDecimal(r.jitter) + '</td><td>' + voiceDecimal(r.shimmer) +
      '</td><td>' + voiceDecimal(r.hnr) + '</td><td>' + voiceDecimal(r.ppe) + '</td></tr>').join("") +
    '</tbody></table></div><div class="table-footer"><span>' + format(filtered.length) + ' ضبط</span><div class="pager">' +
    '<button data-voice-page="-1"' + (voicePage === 0 ? ' disabled' : '') + '>قبلی</button>' +
    '<button data-voice-page="1"' + (voicePage === pages-1 ? ' disabled' : '') + '>بعدی</button></div></div></section>' +
    '<section class="panel voice-table"><h2>منبع و مجوز</h2><p dir="ltr">Little, M. (2007). Parkinsons [Dataset]. UCI Machine Learning Repository. ' +
    '<a href="https://doi.org/10.24432/C59C74" target="_blank" rel="noopener noreferrer">doi:10.24432/C59C74</a> · ' +
    '<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a></p>' +
    '<p class="sub">ویژگی‌ها انتخاب و شناسه‌ها بازشماری شده‌اند. صفحه UCI تعداد افراد را ۳۱ اعلام می‌کند؛ فایل شامل ۳۲ کد متمایز است.</p></section>';
}

function exportTelemon() {
  const d = window.NP_TELEMON;
  const csv = ["patient,age,sex,recordings,days,mean_motor_updrs,mean_total_updrs,total_updrs_slope_per_month,mean_jitter_pct,mean_shimmer,mean_hnr_db,source",
    ...d.patients.map(p => [p.id,p.age,p.sex ? "female" : "male",p.n,p.days,p.motor,p.total,p.slope_month,p.jitter,p.shimmer,p.hnr,
      "UCI Parkinsons Telemonitoring Tsanas 2009 CC BY 4.0"].join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], {type:"text/csv;charset=utf-8"}));
  const a = document.createElement("a"); a.href = url; a.download = "uci-telemonitoring-patients.csv"; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function telemonChart(trend) {
  const width = 620, height = 230, left = 37, right = 14, top = 14, bottom = 34;
  const min = 10, max = 40;
  const x = i => left + i * (width - left - right) / (trend.length - 1);
  const y = v => top + (max - v) * (height - top - bottom) / (max - min);
  let grid = "";
  for (let v = min; v <= max; v += 10) grid += '<line x1="' + left + '" x2="' + (width-right) + '" y1="' + y(v) + '" y2="' + y(v) +
    '" stroke="#dfe7ed" stroke-dasharray="4 4"/><text x="' + (left-7) + '" y="' + (y(v)+4) + '" text-anchor="end" fill="#718597" font-size="11">' + format(v) + '</text>';
  const line = (key, color, title) => {
    const pts = trend.map((b, i) => [x(i), y(b[key])]);
    return '<path d="' + pts.map((p, i) => (i ? "L" : "M") + p[0] + " " + p[1]).join(" ") + '" stroke="' + color + '" stroke-width="2.7" stroke-linejoin="round" fill="none"/>' +
      pts.map((p, i) => '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="3.2" fill="' + color + '"><title>' + title + ' · ماه ' + format(trend[i].month) + ' · ' +
        voiceDecimal(trend[i][key]) + ' · ' + format(trend[i].n) + ' ضبط</title></circle>').join("");
  };
  const ticks = trend.map((b, i) => '<text x="' + x(i) + '" y="' + (height-10) + '" text-anchor="middle" fill="#718597" font-size="10">' + format(b.month) + '</text>').join("");
  return '<div class="chart-wrap"><svg viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-label="میانگین نمره UPDRS در ماه‌های پیگیری">' +
    grid + line("total", "#4364a8", "Total UPDRS") + line("motor", "#e0a64a", "Motor UPDRS") + ticks + '</svg></div>' +
    '<div class="chart-legend"><span class="legend-item"><i class="dot" style="--dot:#4364a8"></i>Total UPDRS</span>' +
    '<span class="legend-item"><i class="dot" style="--dot:#e0a64a"></i>Motor UPDRS</span><span class="legend-item">محور افقی: ماه پس از ورود</span></div>';
}
function telemonPanel() {
  const d = window.NP_TELEMON, P = d.patients;
  const avg = key => P.reduce((s, p) => s + p[key], 0) / P.length;
  const trend = d.trend.filter(b => b.n >= 50);
  const females = P.filter(p => p.sex === 1).length;
  return heading("UPDRS واقعی (تلمونیتورینگ)", "۴۲ بیمار پارکینسون زودرس با ضبط‌های صوتی خانگی و نمره UPDRS در یک کارآزمایی شش‌ماهه",
      '<button class="secondary" id="export-telemon">' + icon("download") + 'خروجی CSV</button>') +
    '<div class="notice">داده واقعی و مستقل از پرونده‌های مصنوعی. هر بیمار حدود ۲۰۰ ضبط دارد؛ ضبط‌ها مستقل نیستند و ارزیابی مدل باید بر اساس بیمار تقسیم شود. اینجا فقط خلاصه‌ی هر بیمار نمایش داده می‌شود.</div>' +
    '<section class="metrics">' +
    metric("بیماران", P.length, format(females) + " زن · " + format(P.length - females) + " مرد", "users", "#e5f5f2", "#087477") +
    metric("ضبط‌های صوتی", d.recordings, "مجموع ضبط‌های خانگی", "activity", "#eaf0fc", "#4364a8") +
    metric("میانگین سن", Math.round(avg("age")), "سال", "heart", "#fdf3e1", "#b87a14") +
    metric("میانگین Total UPDRS", Math.round(avg("total")), "میانگین میانگین‌های بیماران", "pulse", "#f5e8f4", "#8a4a8a") + '</section>' +
    '<section class="panel"><h2>روند نمره UPDRS</h2><p class="sub">میانگین هر بازه ۳۰ روزه روی همه‌ی بیماران؛ بازه‌های با کمتر از ۵۰ ضبط حذف شده‌اند.</p>' + telemonChart(trend) + '</section>' +
    '<section class="panel table-panel voice-table"><div class="table-header"><div><h2>خلاصه بیماران</h2><p class="sub">شیب = تغییر ماهانه Total UPDRS (کمترین مربعات)</p></div></div>' +
    '<div class="table-scroll"><table><thead><tr><th>بیمار</th><th>سن</th><th>جنسیت</th><th>ضبط</th><th>روز</th><th>Motor</th><th>Total</th><th>شیب ماهانه</th><th>Jitter (%)</th><th>HNR (dB)</th></tr></thead><tbody>' +
    P.map(p => '<tr><td>' + p.id + '</td><td>' + format(p.age) + '</td><td>' + (p.sex ? "زن" : "مرد") + '</td><td>' + format(p.n) + '</td><td>' + format(p.days) +
      '</td><td>' + voiceDecimal(p.motor) + '</td><td>' + voiceDecimal(p.total) + '</td><td dir="ltr">' + voiceDecimal(p.slope_month) +
      '</td><td>' + voiceDecimal(p.jitter) + '</td><td>' + voiceDecimal(p.hnr) + '</td></tr>').join("") + '</tbody></table></div></section>' +
    '<section class="panel voice-table"><h2>منبع و مجوز</h2><p dir="ltr">Tsanas, A., Little, M., McSharry, P., Ramig, L. (2009). Accurate telemonitoring of Parkinson’s disease progression by non-invasive speech tests. IEEE Trans. Biomed. Eng. · UCI Machine Learning Repository · ' +
    '<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a></p>' +
    '<p class="sub">شناسه‌ها بازشماری شده‌اند. فایل از یک آینه‌ی GitHub گرفته شده و با SHA-256 <span dir="ltr">' + d.sha256.slice(0, 12) + '…</span> ثبت شده؛ با نسخه‌ی رسمی UCI مقایسه نشده است.</p>' +
    '<p class="sub">آزمون پایه: پیش‌بینی Total UPDRS از ویژگی‌های صوتی با تقسیم بر اساس بیمار از پیش‌بینی میانگین بدتر بود (R² منفی)، اما با تقسیم تصادفی ردیفی R² حدود ۰٫۹۲ می‌شود که ناشی از نشت داده است.</p></section>';
}

function importPanel() {
  const localCount = records.filter(r => r.source === "local").length;
  return heading("ورود داده محلی", "فایل CSV فقط در حافظه همین صفحه پردازش می‌شود.") +
    '<section class="panel"><div class="notice">پیش از ورود، نام، شماره پرونده و سایر شناسه‌های شخصی را حذف کنید. از شناسه مستعار استفاده کنید. با بستن یا تازه‌سازی صفحه، داده واردشده حذف می‌شود.</div>' +
    '<p class="sub">قالب CSV باید ستون‌های زیر را داشته باشد. تاریخ‌ها به صورت YYYY-MM-DD و گروه‌ها به صورت Normal، Alzheimer یا Parkinson باشند. جنسیت female یا male باشد.</p>' +
    '<p class="csv-fields" dir="ltr">' + window.NP_IMPORT.fields.join(", ") + '</p>' +
    '<button class="secondary" id="sample-csv">دریافت نمونه CSV</button>' +
    '<label class="file-label">انتخاب فایل CSV <input id="local-file" type="file" accept=".csv,text/csv"></label>' +
    '<p id="import-status" role="status" class="sub"></p><p class="sub">رکوردهای محلی ' + format(localCount) + '</p>' +
    '<button class="secondary" id="clear-local"' + (localCount ? '' : ' disabled') + '>حذف داده‌های محلی از حافظه</button></section>';
}
async function importFile(file) {
  const status = document.getElementById("import-status");
  if (!file || !status) return;
  if (file.size > 2 * 1024 * 1024) { status.textContent = "حداکثر حجم فایل ۲ مگابایت است."; return; }
  try {
    const text = await file.text();
    const rows = window.NP_IMPORT.parse(text, new Set(records.map(r => r.id)));
    rows.forEach(row => records.push(makeRecord(row,nextIndex++,"local")));
    records.sort(byVisit);
    cohortSource = "local"; page = 0;
    render();
    const updated = document.getElementById("import-status");
    if (updated) updated.textContent = format(rows.length) + " رکورد در حافظه مرورگر اضافه شد.";
  } catch (error) {
    status.textContent = error.message || "خواندن فایل ممکن نشد.";
  }
}
function qualityPanel() {
  const group = activeRecords();
  const idCounts = new Map();
  group.forEach(r => idCounts.set(r.id, (idCounts.get(r.id) || 0) + 1));
  const checks = [
    ["شناسه خالی یا تکراری", r => !r.id || idCounts.get(r.id) > 1],
    ["نمره شناختی خارج از بازه ۰ تا ۳۰", r => !Number.isFinite(r.mmse) || !Number.isFinite(r.moca) || r.mmse < 0 || r.mmse > 30 || r.moca < 0 || r.moca > 30],
    ["تاریخ نامعتبر یا مراجعه پیش از تولد", r => !Number.isFinite(Date.parse(r.birth)) || !Number.isFinite(Date.parse(r.visit)) || Date.parse(r.visit) < Date.parse(r.birth)],
    ["گروه تشخیصی ناشناخته", r => !labels.includes(r.diagnosis)],
    ["نشانگر زیستی نامعتبر", r => [r.amyloid,r.tau,r.dopamine,r.hippocampus,r.thickness].some(v => !Number.isFinite(v) || v < 0)]
  ];
  const results = checks.map(([title,test]) => [title, group.filter(test).length]);
  return heading("کیفیت داده", "بررسی ساختاری رکوردهای جمعیت انتخاب‌شده") +
    cohortControls() + '<section class="panel"><h2>نتیجه بررسی‌ها</h2><p class="sub">هر رکورد ممکن است در چند بررسی خطا داشته باشد.</p>' +
    results.map(([title,n]) => '<div class="quality-row"><span>' + title + '</span><b class="' + (n ? 'quality-warn' : 'quality-ok') + '">' + format(n) + ' مورد</b></div>').join("") +
    '<p class="sub">این بررسی‌ها اعتبار بالینی یا صحت تشخیص را تأیید نمی‌کنند.</p></section>';
}
function render() {
  document.getElementById("crumb").textContent = viewNames[view];
  document.querySelectorAll(".nav").forEach(button => {
    button.classList.toggle("active", button.dataset.view === view);
    if (button.dataset.view === view) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  if (view === "overview") {
    content.innerHTML = heading("داشبورد بالینی", "نمایی از جمعیت بیماران و روند مراجعات در مجموعه پژوهشی", exportButton()) +
      '<div class="notice voice-callout">داده‌های واقعی مستقل <button class="secondary" data-view="voice">صوت پارکینسون</button> <button class="secondary" data-view="telemon">UPDRS پارکینسون</button> <button class="secondary" data-view="mri">MRI ساختاری</button></div>' +
      cohortControls() + metrics() + '<section class="charts">' + trendPanel() + cohortPanel() + '</section>' + tablePanel();
  } else if (view === "patients") {
    content.innerHTML = heading("مدیریت بیماران", "جست‌وجو و مشاهده پرونده‌های جمعیت انتخاب‌شده", exportButton()) + cohortControls() + tablePanel();
  } else if (view === "analytics") {
    content.innerHTML = heading("تحلیل داده‌ها", "تحلیل توصیفی گروه‌های پژوهشی", exportButton()) +
      cohortControls() + '<section class="charts">' + trendPanel() + cohortPanel() + '</section>' + analysisPanel() + distributionPanel();
  } else if (view === "mri") {
    content.innerHTML = mriPanel();
  } else if (view === "voice") {
    content.innerHTML = voicePanel();
  } else if (view === "telemon") {
    content.innerHTML = telemonPanel();
  } else if (view === "import") {
    content.innerHTML = importPanel();
  } else if (view === "quality") {
    content.innerHTML = qualityPanel();
  } else {
    content.innerHTML = heading("وضعیت مدل", "اطلاعات مربوط به محیط پژوهشی") +
      '<div class="notice">این داشبورد به مدل بالینی متصل نیست. نتایج نمایش‌داده‌شده از داده‌های جمعیت انتخاب‌شده محاسبه می‌شوند.</div>' +
      '<section class="info-grid"><article class="panel"><h2>وضعیت استنتاج</h2><dl><div><dt>مدل فعال</dt><dd>ثبت نشده</dd></div>' +
      '<div><dt>استنتاج بالینی</dt><dd>غیرفعال</dd></div><div><dt>اعتبارسنجی بالینی</dt><dd>انجام نشده</dd></div></dl></article>' +
      '<article class="panel"><h2>منبع داده</h2><dl><div><dt>نوع داده</dt><dd>مصنوعی و فایل محلی</dd></div><div><dt>تعداد رکورد</dt><dd>' +
      format(records.length) + '</dd></div><div><dt>داده پایه</dt><dd>' +
      format(window.NP_BASE_COUNT) + '</dd></div><div><dt>داده تولیدشده</dt><dd>' +
      format(records.filter(r => r.source === "generated").length) + '</dd></div><div><dt>فایل محلی</dt><dd>' +
      format(records.filter(r => r.source === "local").length) + '</dd></div><div><dt>گروه‌ها</dt><dd>۳</dd></div></dl></article></section>';
  }
  const filterEl = document.getElementById("filter");
  if (filterEl) {
    filterEl.value = filter;
    document.getElementById("search").value = search;
    renderTable();
  }
}

function showDetail(index) {
  const record = records.find(r => r.index === index);
  if (!record) return;
  const details = [["گروه", cohorts[record.diagnosis].title], ["سن", format(age(record))],
    ["جنسیت", record.gender === "female" ? "زن" : "مرد"], ["تاریخ مراجعه", record.visit.slice(0,10)],
    ["MMSE", decimal(record.mmse)], ["MoCA", decimal(record.moca)],
    ["آمیلوئید بتا", decimal(record.amyloid)], ["تاو", decimal(record.tau)],
    ["دوپامین", decimal(record.dopamine)], ["حجم هیپوکامپ", decimal(record.hippocampus)],
    ["ضخامت قشر", decimal(record.thickness)]];
  document.getElementById("detail-content").innerHTML = '<div class="dialog-head"><h2>جزئیات پرونده</h2><button class="secondary" id="close-detail" aria-label="بستن">' +
    icon("close") + '</button></div><p class="patient-id">' + record.id + '</p><div class="detail-list">' +
    details.map(([label, value]) => '<div><small>' + label + '</small><b>' + value + '</b></div>').join("") + '</div>';
  dialog.showModal();
}

function exportCSV() {
  const list = view === "patients" || view === "overview" ? filteredRecords() : activeRecords();
  const rows = [["patient_id","date_of_birth","gender","visit_date","diagnosis","mmse_score","moca_score","amyloid_beta","tau_protein","dopamine_level","hippocampal_volume","cortical_thickness","data_source"]];
  list.forEach(r => rows.push([r.id,r.birth,r.gender,r.visit,r.diagnosis,r.mmse,r.moca,r.amyloid,r.tau,r.dopamine,r.hippocampus,r.thickness,r.source === "local" ? "Local file" : r.source === "generated" ? "Synthetic generated v1" : "Synthetic base"]));
  const csv = rows.map(row => row.map(value => '"' + String(value).replaceAll('"','""') + '"').join(",")).join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "neuropredict-selection.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  const toast = document.getElementById("toast");
  toast.textContent = "فایل CSV آماده شد";
  toast.style.display = "block";
  setTimeout(() => { toast.style.display = "none"; }, 2500);
}

document.addEventListener("click", event => {
  if (event.target.closest(".skip-link")) {
    event.preventDefault(); content.focus(); content.scrollIntoView?.(); return;
  }
  const nav = event.target.closest("[data-view]");
  if (nav) { location.hash = nav.dataset.view; return; }
  const detail = event.target.closest("[data-detail]");
  if (detail) { showDetail(Number(detail.dataset.detail)); return; }
  const voicePager = event.target.closest("[data-voice-page]");
  if (voicePager) { voicePage += Number(voicePager.dataset.voicePage); render(); return; }
  const pager = event.target.closest("[data-page]");
  if (pager) { page += Number(pager.dataset.page); renderTable(); return; }
  if (event.target.closest("#reset-cohort")) { cohortGender = "all"; cohortYear = "all"; cohortSource = "all"; page = 0; render(); return; }
  if (event.target.closest("#export-voice")) { exportVoice(); return; }
  if (event.target.closest("#export-telemon")) { exportTelemon(); return; }
  if (event.target.closest("#sample-csv")) {
    const sample = window.NP_IMPORT.fields.join(",") + "\nEXAMPLE_001,1960-05-10,female,2024-06-10,Normal,28,27,680,165,100,4000,2.55\n";
    const url = URL.createObjectURL(new Blob([sample], {type:"text/csv;charset=utf-8"}));
    const a = document.createElement("a"); a.href = url; a.download = "neuropredict-template.csv"; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000); return;
  }
  if (event.target.closest("#clear-local")) {
    for (let i = records.length-1; i >= 0; i--) if (records[i].source === "local") records.splice(i,1);
    cohortSource = "all"; page = 0; render(); return;
  }
  if (event.target.closest("#close-detail")) dialog.close();
  if (event.target.closest("#export")) exportCSV();
});
document.addEventListener("input", event => {
  if (event.target.id === "search") { search = event.target.value; page = 0; renderTable(); }
});
document.addEventListener("change", event => {
  if (event.target.id === "voice-status") { voiceStatus = event.target.value; voicePage = 0; render(); }
  if (event.target.id === "local-file" && event.target.files[0]) { importFile(event.target.files[0]); return; }
  if (event.target.id === "cohort-gender") { cohortGender = event.target.value; page = 0; render(); }
  if (event.target.id === "cohort-source") { cohortSource = event.target.value; page = 0; render(); }
  if (event.target.id === "cohort-year") { cohortYear = event.target.value; page = 0; render(); }
  if (event.target.id === "measure" && Object.hasOwn(measures, event.target.value)) {
    measure = event.target.value; render(); document.getElementById("measure").focus();
  }
  if (event.target.id === "sort") { sortBy = event.target.value; page = 0; renderTable(); }
  if (event.target.id === "filter") { filter = event.target.value; page = 0; renderTable(); }
  if (event.target.id === "months") { months = Number(event.target.value); render(); }
});
function navigate() {
  const requested = location.hash.slice(1);
  view = Object.hasOwn(viewNames, requested) ? requested : "overview";
  search = ""; filter = "all"; page = 0;
  render();
}
window.addEventListener("hashchange", navigate);
navigate();
