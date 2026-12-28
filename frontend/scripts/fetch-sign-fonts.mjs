// Downloads the sign font library into public/sign-fonts and writes src/lib/signs/font-catalog.json.
//   node scripts/fetch-sign-fonts.mjs
// Only openly licensed fonts (OFL / Apache) are kept; notices go to public/sign-fonts/LICENSES.txt. Files already there are reused.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "public", "sign-fonts");
const INDIAN = ["devanagari", "gujarati", "bengali", "gurmukhi", "tamil", "telugu", "kannada", "malayalam"];

// style -> [preferred weight, fontsource ids]
const PICKS = {
  bold: [800, `montserrat poppins anton bebas-neue archivo-black league-spartan raleway rubik kanit exo-2 titillium-web barlow
    barlow-condensed big-shoulders-display black-ops-one bowlby-one passion-one russo-one staatliches squada-one teko
    changa-one fjalla-one francois-one paytone-one racing-sans-one sigmar-one ultra alfa-slab-one bungee bowlby-one-sc
    dela-gothic-one lilita-one luckiest-guy patua-one saira saira-condensed sofia-sans-extra-condensed syne unbounded
    outfit urbanist lexend red-hat-display archivo oswald pathway-gothic-one six-caps league-gothic antonio gabarito
    rammetto-one carter-one titan-one chango coda mitr prompt`],
  clean: [600, `inter roboto open-sans lato nunito quicksand work-sans dm-sans manrope plus-jakarta-sans josefin-sans jost
    comfortaa varela-round cabin karla mulish figtree sora space-grotesk public-sans source-sans-3 pt-sans ubuntu
    oxygen dosis maven-pro questrial didact-gothic signika asap overpass tenor-sans julius-sans-one poiret-one
    gruppo michroma syncopate orbitron audiowide electrolize quantico rajdhani chakra-petch aldrich nova-square
    m-plus-rounded-1c fredoka baloo-2 abel archivo-narrow`],
  serif: [700, `playfair-display merriweather lora cinzel cinzel-decorative cormorant-garamond eb-garamond libre-baskerville
    bodoni-moda abril-fatface dm-serif-display yeseva-one prata marcellus marcellus-sc forum italiana gilda-display
    cormorant-sc crimson-text spectral bitter arvo rokkitt zilla-slab roboto-slab josefin-slab holtwood-one-sc
    limelight vidaloka oranienbaum rufina old-standard-tt playfair-display-sc noto-serif-display fraunces gloock
    young-serif chonburi trirong bree-serif`],
  script: [700, `pacifico lobster lobster-two dancing-script great-vibes sacramento satisfy kaushan-script cookie courgette
    allura alex-brush parisienne tangerine yellowtail playball leckerli-one oleo-script oleo-script-swash-caps
    berkshire-swash damion norican niconne pinyon-script italianno marck-script mr-dafoe rochester sofia
    arizonia grand-hotel molle fondamento caveat permanent-marker rock-salt shadows-into-light amatic-sc kalam merienda
    seaweed-script lily-script-one sansita-swashed galada`],
  display: [400, `righteous monoton faster-one fascinate bangers creepster special-elite rye sancreek ewert
    ribeye ribeye-marrow vast-shadow bungee-shade bungee-inline fredericka-the-great love-ya-like-a-sister press-start-2p
    vt323 tilt-neon tilt-warp rubik-mono-one megrim iceland metal-mania pirata-one uncial-antiqua almendra
    medievalsharp caesar-dressing emblema-one kenia knewave lemon modak shrikhand chewy concert-one baloo
    spicy-rice galindo boogaloo fugaz-one contrail-one oi rampart-one stalinist-one wallpoet stardos-stencil
    saira-stencil-one black-han-sans allerta-stencil sirin-stencil`],
  indian: [700, `hind mukta noto-sans-devanagari noto-serif-devanagari tiro-devanagari-hindi rozha-one yatra-one khand
    laila sarpanch karma halant kurale amita arya asar eczar biryani martel martel-sans palanquin palanquin-dark pragati-narrow
    ranga rhodium-libre sahitya sarala sumana sura vesper-libre yantramanav gotu jaini akshar
    hind-vadodara baloo-bhai-2 rasa mogra farsan noto-sans-gujarati hind-siliguri baloo-da-2 noto-sans-bengali atma
    baloo-paaji-2 mukta-mahee noto-sans-gurmukhi hind-madurai baloo-thambi-2 catamaran noto-sans-tamil arima hind-guntur
    baloo-tammudu-2 ramabhadra noto-sans-telugu baloo-tamma-2 noto-sans-kannada baloo-chettan-2 manjari noto-sans-malayalam
    dhurjati anek-devanagari`],
};

const get = async (url, as = "json") => {
  for (let attempt = 0; ; attempt++) {
    try {
      const r = await fetch(url, { signal: AbortSignal.timeout(20000) });
      if (r.status === 404) return null;
      if (!r.ok) throw new Error(`${r.status} ${url}`);
      return as === "json" ? await r.json() : as === "text" ? await r.text() : Buffer.from(await r.arrayBuffer());
    } catch (e) {
      if (attempt >= 3) throw e;
      await new Promise((r) => setTimeout(r, 500 * 2 ** attempt));
    }
  }
};
const pool = async (items, n, fn) => {
  const queue = [...items.entries()], out = [];
  await Promise.all(Array.from({ length: n }, async () => { for (let j; (j = queue.shift()); ) out[j[0]] = await fn(j[1]); }));
  return out;
};

fs.mkdirSync(OUT, { recursive: true });
const wanted = [], seen = new Set();
for (const [style, [weight, ids]] of Object.entries(PICKS)) for (const id of ids.trim().split(/\s+/)) if (!seen.has(id)) { seen.add(id); wanted.push({ id, style, weight }); }

const ranges = {}, skipped = [];
const rows = await pool(wanted, 12, async ({ id, style, weight }) => {
  const meta = await get(`https://api.fontsource.org/v1/fonts/${id}`);
  if (!meta || !/^(OFL|Apache)/i.test(meta.license ?? "")) { skipped.push(`${id} (${meta ? meta.license : "not found"})`); return null; }
  const w = meta.weights.reduce((a, b) => (Math.abs(b - weight) < Math.abs(a - weight) ? b : a));
  const subsets = [];
  for (const s of ["latin", ...INDIAN]) {
    const src = meta.variants?.[w]?.normal?.[s]?.url?.woff2;
    if (!src || !meta.unicodeRange?.[s]) continue;
    const file = path.join(OUT, `${id}-${s}.woff2`);
    if (!fs.existsSync(file)) {
      const data = await get(src, "bin");
      if (!data || data.subarray(0, 4).toString() !== "wOF2") continue;
      fs.writeFileSync(file, data);
    }
    ranges[s] ??= meta.unicodeRange[s];
    subsets.push(s);
  }
  if (!subsets.includes("latin")) { skipped.push(`${id} (no Latin file)`); return null; }
  const apache = /^Apache/i.test(meta.license);
  const notice = apache ? null : await get(`https://raw.githubusercontent.com/google/fonts/main/ofl/${id.replace(/-/g, "")}/OFL.txt`, "text");
  return { font: { id, name: meta.family, style, weight: w, subsets }, license: meta.license, notice };
});
const kept = rows.filter(Boolean);
fs.writeFileSync(path.join(ROOT, "src", "lib", "signs", "font-catalog.json"),
  JSON.stringify({ ranges, fonts: kept.map((k) => k.font) }).replace(/\{"id"/g, '\n{"id"') + "\n");
const ofl = kept.find((k) => k.notice)?.notice.replace(/^Copyright.*\r?\n/gim, "").trim() ?? "";
const apacheText = kept.some((k) => /^Apache/i.test(k.license)) ? await get("https://www.apache.org/licenses/LICENSE-2.0.txt", "text") : "";
fs.writeFileSync(path.join(OUT, "LICENSES.txt"), [
  "Fonts in this folder, from Google Fonts via Fontsource, unmodified. Each stays under its own licence:", "",
  ...kept.map((k) => `${k.font.name} | ${k.license} | ${k.notice?.match(/^Copyright.*$/im)?.[0].trim() ?? `see https://fonts.google.com/specimen/${k.font.name.replace(/ /g, "+")}`}`),
  "", "=".repeat(80), ofl, "", "=".repeat(80), apacheText,
].join("\n"));
console.log(`${kept.length} fonts kept; skipped: ${skipped.join(", ") || "none"}; without a copyright line: ${kept.filter((k) => !k.notice).map((k) => k.font.id).join(", ") || "none"}`);
