import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { build } from "vite";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

async function builtText(adsEnabled) {
  const outDir = await mkdtemp(path.join(tmpdir(), "meowsformer-ads-"));
  const previous = process.env.VITE_ADS_ENABLED;
  process.env.VITE_ADS_ENABLED = adsEnabled;
  try {
    await build({ root, logLevel: "silent", build: { outDir, emptyOutDir: true } });
    const files = await readdir(outDir, { recursive: true });
    const texts = await Promise.all(
      files
        .filter((f) => f.endsWith(".js") || f.endsWith(".html"))
        .map((f) => readFile(path.join(outDir, f), "utf8")),
    );
    return texts.join("\n");
  } finally {
    if (previous === undefined) delete process.env.VITE_ADS_ENABLED;
    else process.env.VITE_ADS_ENABLED = previous;
    await rm(outDir, { recursive: true, force: true });
  }
}

test("VITE_ADS_ENABLED decides whether the build has the AdSense script and ad slots", async () => {
  const off = await builtText("false");
  assert.doesNotMatch(off, /googlesyndication\.com/);
  assert.doesNotMatch(off, /adsbygoogle/);
  assert.doesNotMatch(off, /data-ad-slot/);

  const on = await builtText("true");
  assert.match(on, /pagead2\.googlesyndication\.com\/pagead\/js\/adsbygoogle\.js/);
  assert.match(on, /adsbygoogle/);
  assert.match(on, /data-ad-slot/);
});
