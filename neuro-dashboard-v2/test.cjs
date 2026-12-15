const { JSDOM, VirtualConsole } = require("jsdom");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const errors = [];
const consoleProxy = new VirtualConsole();
consoleProxy.on("jsdomError", error => errors.push(error.message));
const dom = new JSDOM(fs.readFileSync(path.join(__dirname, "neuropredict-dashboard.html"), "utf8"), {
  runScripts: "dangerously", url: "https://example.test/", virtualConsole: consoleProxy
});
const { document, Event } = dom.window;
const change = (id, value) => {
  const el = document.getElementById(id);
  assert.ok(el, id);
  el.value = value;
  el.dispatchEvent(new Event("change", { bubbles: true }));
};
assert.equal(document.querySelectorAll(".metric").length, 4);
assert.equal(dom.window.NP_DATA.length, 5000);
change("cohort-gender", "female");
assert.equal(document.getElementById("cohort-gender").value, "female");
assert.ok(Number(dom.window.eval("activeRecords().length")) < 5000);
assert.ok(dom.window.eval("activeRecords().every(r => r.gender === 'female')"));
change("cohort-year", "2024");
assert.ok(dom.window.eval("activeRecords().every(r => r.visit.startsWith('2024'))"));
change("sort", "mmse");
assert.ok(dom.window.eval("filteredRecords().every((r,i,a) => !i || a[i-1].mmse <= r.mmse)"));
document.getElementById("reset-cohort").click();
assert.equal(dom.window.eval("activeRecords().length"), 5000);
dom.window.eval('view = "quality"; render()');
assert.equal(document.querySelectorAll(".quality-row").length, 5);
assert.ok(document.body.textContent.includes("کیفیت داده"));
dom.window.eval('view = "analytics"; render()');
assert.equal(document.querySelectorAll(".info-grid .panel").length, 2);
assert.deepEqual(errors, []);
dom.window.close();
console.log("Dashboard smoke tests passed");
