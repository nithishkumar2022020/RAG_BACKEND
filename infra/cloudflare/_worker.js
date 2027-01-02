const DEFAULT_UPSTREAM_ORIGIN = "https://synqra-scholar-970686464344.us-central1.run.app";

export default {
  async fetch(request, env, ctx) {
    const upstreamOrigin = (env && env.UPSTREAM_ORIGIN
      ? String(env.UPSTREAM_ORIGIN)
      : DEFAULT_UPSTREAM_ORIGIN
    ).replace(/\/$/, "");
    const incomingUrl = new URL(request.url);
    const targetUrl = new URL(incomingUrl.pathname + incomingUrl.search, upstreamOrigin);

    const isStaticAsset =
      incomingUrl.pathname.startsWith("/assets/") &&
      (request.method === "GET" || request.method === "HEAD");
    const cache = caches.default;
    if (isStaticAsset) {
      const cached = await cache.match(request);
      if (cached) return cached;
    }

    const fwdHeaders = new Headers(request.headers);
    fwdHeaders.delete("host");
    fwdHeaders.set("X-Forwarded-Host", incomingUrl.host);
    fwdHeaders.set("X-Forwarded-Proto", incomingUrl.protocol.replace(":", ""));

    const hasBody = request.method !== "GET" && request.method !== "HEAD";
    const upstreamResp = await fetch(targetUrl.toString(), {
      method: request.method,
      headers: fwdHeaders,
      body: hasBody ? request.body : undefined,
      redirect: "manual",
    });

    const respHeaders = new Headers(upstreamResp.headers);
    const loc = respHeaders.get("Location");
    if (loc && loc.startsWith(upstreamOrigin)) {
      respHeaders.set("Location", incomingUrl.origin + loc.slice(upstreamOrigin.length));
    }

    if (isStaticAsset && upstreamResp.status === 200) {
      respHeaders.set("Cache-Control", "public, max-age=31536000, immutable");
      const cacheable = new Response(upstreamResp.body, {
        status: upstreamResp.status,
        statusText: upstreamResp.statusText,
        headers: respHeaders,
      });
      ctx.waitUntil(cache.put(request, cacheable.clone()));
      return cacheable;
    }

    const contentType = respHeaders.get("Content-Type") || "";
    if (contentType.includes("text/html")) {
      respHeaders.set("X-Content-Type-Options", "nosniff");
      respHeaders.set("Referrer-Policy", "strict-origin-when-cross-origin");
      respHeaders.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
    }

    return new Response(upstreamResp.body, {
      status: upstreamResp.status,
      statusText: upstreamResp.statusText,
      headers: respHeaders,
    });
  },
};
