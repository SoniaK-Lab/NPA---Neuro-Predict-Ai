"use strict";

// Parse locally. Only the documented columns are retained.
window.NP_IMPORT = (() => {
  const fields = ["patient_id","date_of_birth","gender","visit_date","diagnosis","mmse_score","moca_score",
    "amyloid_beta","tau_protein","dopamine_level","hippocampal_volume","cortical_thickness"];
  function parseCSV(text) {
    const rows = [];
    let row = [], cell = "", quoted = false, closed = false;
    text = text.replace(/^\uFEFF/, "");
    const finishCell = () => { row.push(cell); cell = ""; closed = false; };
    const finishRow = () => { finishCell(); if (row.some(v => v !== "")) rows.push(row); row = []; };
    for (let i=0; i<text.length; i++) {
      const c = text[i];
      if (quoted) {
        if (c === '"') {
          if (text[i+1] === '"') { cell += '"'; i++; }
          else { quoted = false; closed = true; }
        } else cell += c;
      } else if (c === '"' && !cell && !closed) quoted = true;
      else if (c === ',') finishCell();
      else if (c === '\n' || c === '\r') {
        if (c === '\r' && text[i+1] === '\n') i++;
        finishRow();
      } else {
        if (closed || c === '"') throw new Error("ساختار نقل‌قول CSV نامعتبر است.");
        cell += c;
      }
    }
    if (quoted) throw new Error("نقل‌قول CSV بسته نشده است.");
    if (cell || row.length || closed) finishRow();
    return rows;
  }
  function validDate(value) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
    const d = new Date(value + "T00:00:00Z");
    return Number.isFinite(d.getTime()) && d.toISOString().slice(0,10) === value;
  }
  function parse(text, existingIds = new Set()) {
    const rows = parseCSV(text);
    if (rows.length < 2 || rows.length > 10001) throw new Error("فایل باید بین ۱ تا ۱۰٬۰۰۰ رکورد داشته باشد.");
    const header = rows[0].map(v => v.trim());
    if (new Set(header).size !== header.length || fields.some(f => !header.includes(f)))
      throw new Error("ستون‌های الزامی CSV کامل یا یکتا نیستند.");
    const positions = fields.map(f => header.indexOf(f));
    const ids = new Set(existingIds);
    return rows.slice(1).map((row, i) => {
      const fail = () => { throw new Error("رکورد " + (i+1) + " نامعتبر یا دارای شناسه تکراری است."); };
      if (row.length !== header.length) fail();
      const v = positions.map(p => row[p].trim());
      const [id,birth,gender,visit,diagnosis] = v;
      const date = visit.slice(0,10);
      if (!/^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$/.test(id) || ids.has(id) || !validDate(birth) || !validDate(date) ||
          !(visit === date || /^\d{4}-\d{2}-\d{2}T(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d$/.test(visit)) ||
          date < birth || !["female","male"].includes(gender) || !["Normal","Alzheimer","Parkinson"].includes(diagnosis)) fail();
      // Accept decimal notation only, including an optional decimal exponent.
      const decimalNumber = /^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
      const numbers = v.slice(5).map(x => decimalNumber.test(x) ? Number(x) : NaN);
      if (numbers.some(x => !Number.isFinite(x) || x < 0 || x > 1e9) || numbers[0] > 30 || numbers[1] > 30) fail();
      ids.add(id);
      return [id,birth,gender,visit === date ? date + "T00:00:00" : visit,diagnosis,...numbers];
    });
  }
  return { parse, fields };
})();
