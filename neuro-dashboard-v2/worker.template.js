const packed = "__PACKED_HTML__";
let page;
async function html() {
  if (!page) {
    const bytes = Uint8Array.from(atob(packed), c => c.charCodeAt(0));
    page = new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
      .catch(error => { page = undefined; throw error; });
  }
  return page;
}
export default { async fetch(request) {
  const path = new URL(request.url).pathname;
  if (path !== "/" && path !== "/index.html") return new Response("Not found", {status:404});
  if (request.method !== "GET" && request.method !== "HEAD") return new Response("Method not allowed", {status:405, headers:{Allow:"GET, HEAD"}});
  return new Response(request.method === "HEAD" ? null : await html(), {headers:{
    "Content-Type":"text/html; charset=utf-8", "X-Content-Type-Options":"nosniff", "Cache-Control":"public, max-age=300"
  }});
} };
