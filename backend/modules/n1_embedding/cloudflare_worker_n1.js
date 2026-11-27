/**
 * Cloudflare Worker cho Module N1 Embedding (@cf/baai/bge-m3)
 * 
 * Cách dùng trên Cloudflare Dashboard (nếu bạn chọn Cách 2 - Deploy Worker):
 * 1. Vào Workers & Pages -> Create Worker -> Đặt tên (vd: travel-n1-embed) -> Deploy
 * 2. Vào Settings -> Bindings -> Add -> Workers AI -> Đặt Variable name là: AI -> Save
 * 3. Nhấn Edit Code, dán toàn bộ code này vào worker.js -> Deploy
 */
export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, {
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "POST, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Internal-Key",
        },
      });
    }

    if (request.method !== "POST") {
      return Response.json({ status: "ok", model: "@cf/baai/bge-m3" });
    }

    try {
      const body = await request.json();
      const texts = Array.isArray(body.text) ? body.text : [body.text];
      const response = await env.AI.run("@cf/baai/bge-m3", { text: texts });
      return Response.json({ success: true, result: response });
    } catch (err) {
      return Response.json(
        { success: false, error: err instanceof Error ? err.message : String(err) },
        { status: 500 }
      );
    }
  },
};
