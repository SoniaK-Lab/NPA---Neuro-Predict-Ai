# NeuroPredict dashboard

A Persian, responsive research dashboard using 15,000 synthetic records (5,000 base records and 10,000 generated records). Cohort filters apply to summaries, charts, patient lists and CSV exports. The analytics view compares distributions, means, medians and quartiles by group. The quality view checks record structure. The NeuroPredict icon is in `brand.svg` and is embedded in the portable build. No clinical prediction model or clinical validation is included.

## Local development

Install Python 3 and Node.js, then run:

```sh
npm install
npm run build
npm test
npx wrangler dev
```

Open `neuropredict-dashboard.html` directly for offline use. The additional records are generated deterministically by `synthetic.js` using a fixed seed. They are illustrative only. Edit `app.js`, `style.css`, `index.html` or `data.js` and rebuild to regenerate the standalone page and Worker.

## Cloudflare deployment

Authenticate with `npx wrangler login`, then run `npm run build` and `npm run deploy` from this directory. The configured Worker name is `neuropredict-dashboard`. Deploying updates that Worker in the authenticated account.

The dashboard contains synthetic data only. Do not embed identifiable patient information in the public bundle.

## Local CSV import

Use the local import page to load up to 10,000 pseudonymized records (2 MB maximum) per file. The browser validates required columns, dates, numeric values and unique identifiers. Download a sample from the same page. Imported data stays in page memory, is cleared on refresh, and is never sent to the Worker. CSV export can contain local records, so store exported files securely. Do not use direct patient identifiers.

## Real voice dataset

The separate voice view uses the UCI Parkinsons dataset, Little (2007), DOI
https://doi.org/10.24432/C59C74, licensed CC BY 4.0.
The official archive is https://archive.ics.uci.edu/static/public/174/parkinsons.zip .
The dashboard selects acoustic features and replaces source names with sequential
subject and recording codes. Run `python3 build_voice.py parkinsons.zip` to
recreate voice.js from the checksum-verified archive. UCI describes 31 people;
the downloaded file contains 32 distinct subject codes across 195 recordings.
These data are separate from synthetic clinical records. Repeated recordings
must not be treated as independent participants for model evaluation.

## Real Parkinson's telemonitoring view (UPDRS)

The "UPDRS واقعی" view shows per-patient summaries and a 30-day trend from the UCI Parkinsons
Telemonitoring data (42 early-stage patients, 5,875 recordings; Tsanas et al. 2009; CC BY 4.0).
`telemon.js` holds aggregates only, no row-level recordings. Recreate it with
`python3 build_telemon.py` (reads `../data/real_public/parkinsons_telemonitoring/parkinsons_updrs.csv`).
The CSV came from a GitHub mirror and has not been compared with the official UCI archive.
Recordings are repeated measures: evaluate any model with patient-level splits.
