/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  // harfbuzzjs imports Node's "module" on a code path that only runs in Node.
  turbopack: { resolveAlias: { module: { browser: "./src/lib/empty.js" } } },
};
export default nextConfig;
