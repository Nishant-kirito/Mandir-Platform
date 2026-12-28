// Downloads the text reading models (PaddleOCR PP-OCRv5 mobile, Apache-2.0) into public/sign-reader. Files already there are reused.
//   node scripts/fetch-sign-reader.mjs
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "public", "sign-reader");
const MODELS = { find: "PP-OCRv5_mobile_det_onnx", latin: "en_PP-OCRv5_mobile_rec_onnx", devanagari: "devanagari_PP-OCRv5_mobile_rec_onnx" };
const get = async (repo, file) => {
  for (let attempt = 1; ; attempt++) {
    try {
      const r = await fetch(`https://huggingface.co/PaddlePaddle/${repo}/resolve/main/${file}`);
      if (!r.ok) throw new Error(`${r.status} for ${repo}/${file}`);
      return Buffer.from(await r.arrayBuffer());
    } catch (e) {
      if (attempt === 5) throw e;
      await new Promise((done) => setTimeout(done, 1000 * attempt));
    }
  }
};
/** The character list from the model's settings file: one "  - x" line each, some of them quoted. */
const characters = (yml) => yml.split("character_dict:")[1].split("\n").slice(1).map((l) => /^\s*- (.*?)\r?$/.exec(l)?.[1]).filter((c) => c !== undefined)
  .map((c) => (/^'.*'$/.test(c) ? c.slice(1, -1).replaceAll("''", "'") : /^".*"$/.test(c) ? JSON.parse(c) : c));

fs.mkdirSync(OUT, { recursive: true });
for (const [name, repo] of Object.entries(MODELS)) {
  const model = path.join(OUT, `${name}.onnx`), list = path.join(OUT, `${name}.json`);
  if (!fs.existsSync(model)) fs.writeFileSync(model, await get(repo, "inference.onnx"));
  if (name !== "find" && !fs.existsSync(list)) fs.writeFileSync(list, JSON.stringify(characters((await get(repo, "inference.yml")).toString("utf8"))));
  console.log(name, fs.statSync(model).size);
}
fs.writeFileSync(path.join(OUT, "LICENSE.txt"), `Text detection and recognition models from PaddleOCR (PP-OCRv5 mobile), Copyright PaddlePaddle Authors.
Licensed under the Apache License, Version 2.0: https://www.apache.org/licenses/LICENSE-2.0
Source: ${Object.values(MODELS).map((m) => `https://huggingface.co/PaddlePaddle/${m}`).join("\n        ")}
`);
