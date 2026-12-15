"use strict";

// Deterministic research fixtures. Values are illustrative and carry no clinical validity.
window.NP_GENERATE = function generateSynthetic(count = 10000, seed = 4202025) {
  let state = seed >>> 0;
  function random() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  }
  const integer = (low, high) => low + Math.floor(random() * (high - low + 1));
  const normal = (mean, spread, low, high, digits = 1) => {
    const z = (random() + random() + random() + random() + random() + random() - 3) * Math.SQRT2;
    return Number(Math.max(low, Math.min(high, mean + spread * z)).toFixed(digits));
  };
  const profiles = {
    Normal:     [28, 27, 680, 165, 100, 4000, 2.55],
    Alzheimer:  [19, 18, 380, 330,  86, 2600, 2.12],
    Parkinson:  [25, 24, 610, 205,  48, 3500, 2.38]
  };
  const pad = n => String(n).padStart(2, "0");
  const rows = [];
  for (let i = 1; i <= count; i++) {
    const draw = random();
    const diagnosis = draw < .50 ? "Normal" : draw < .80 ? "Alzheimer" : "Parkinson";
    const p = profiles[diagnosis];
    const year = integer(2021, 2025), month = integer(1, 12), day = integer(1, 28);
    const age = integer(45, 84);
    const birthDate = new Date(Date.UTC(year - age, month - 1, day));
    birthDate.setUTCDate(birthDate.getUTCDate() - integer(0, 364));
    const birth = birthDate.toISOString().slice(0, 10);
    const visit = year + "-" + pad(month) + "-" + pad(day) + "T10:00:00";
    rows.push([
      "SYN_GEN_42_" + String(i).padStart(6, "0"), birth, random() < .5 ? "female" : "male",
      visit, diagnosis, normal(p[0], 3.1, 0, 30), normal(p[1], 3.5, 0, 30),
      normal(p[2], 110, 0, 1200), normal(p[3], 65, 0, 800),
      normal(p[4], 24, 0, 200), normal(p[5], 480, 500, 6500),
      normal(p[6], .22, .5, 4, 2)
    ]);
  }
  return rows;
};
window.NP_BASE_COUNT = window.NP_DATA.length;
window.NP_DATA = window.NP_DATA.concat(window.NP_GENERATE());
