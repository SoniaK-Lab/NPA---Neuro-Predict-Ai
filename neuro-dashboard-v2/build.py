"""Build the portable, self-contained dashboard from its source files."""
from pathlib import Path
p = Path(__file__).resolve().parent
html = (p / "index.html").read_text()
html = html.replace('<link rel="stylesheet" href="./style.css">', '<style>\n' + (p / "style.css").read_text() + '\n</style>')
# Embed the icon so the standalone file and Worker have no asset dependencies.
from urllib.parse import quote
brand = (p / "brand.svg").read_text().strip()
icon_url = "data:image/svg+xml," + quote(brand, safe="")
html = html.replace('href="./brand.svg"', 'href="' + icon_url + '"')
for size in (44, 40):
    html = html.replace(f'<img src="./brand.svg" alt="" width="{size}" height="{size}">', brand)
scripts = []
for name in ("data.js", "synthetic.js", "voice.js", "telemon.js", "mri-preview.js", "import.js", "app.js"):
    html = html.replace(f'  <script defer src="./{name}"></script>\n', '')
    source = (p / name).read_text().replace("</script", "<\\/script")
    scripts.append("<script>\n" + source + "\n</script>")
html = html.replace("</body>", "\n".join(scripts) + "\n</body>")
(p / "neuropredict-dashboard.html").write_text(html)

# Embed the portable page for a self-contained Cloudflare Worker.
import base64
import gzip
packed = base64.b64encode(gzip.compress(html.encode("utf-8"), mtime=0)).decode("ascii")
template = (p / "worker.template.js").read_text()
(p / "worker.js").write_text(template.replace("__PACKED_HTML__", packed))
