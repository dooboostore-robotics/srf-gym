// src and assets → artifacts/board-web: the page that srf_gym.board serves (committed, so looking at a run needs no Node).
//   src/index.html  → index.html, with the line that loads app.js
//   src/index.ts    → app.js, with everything the page uses, SWC too
//   assets/*        → as they are
import * as esbuild from 'esbuild';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url)), src = join(here, 'src'), assets = join(here, 'assets');
const out = resolve(process.argv[2] ?? join(here, '../../artifacts/board-web'));
// a language = one file of configs/lang. The rules of srf-engine: "key": "text" lines, all of them quoted; what a language lacks comes from default.yaml
const lang = join(here, '../../configs/lang');
const texts = (file) => Object.fromEntries([...readFileSync(join(lang, file), 'utf8').matchAll(/^  ("(?:[^"\\]|\\.)*"): ("(?:[^"\\]|\\.)*")$/gm)].map(([, key, text]) => [JSON.parse(key), JSON.parse(text)]));
const packages = resolve(here, '../../../dooboostore-develop/packages');

const resolver = {
  name: 'srf-gym-board',
  setup(build) {
    // SWC is compiled from the sources of the packages checkout next to srf-gym: nothing is built or installed in it
    build.onResolve({ filter: /^@dooboostore\// }, ({ path }) => {
      const [, name, ...rest] = path.split('/');
      const base = join(packages, '@dooboostore', name, 'src', ...rest);
      const file = [`${base}.ts`, join(base, 'index.ts')].find(existsSync);
      return file ? { path: file } : { errors: [{ text: `no source for ${path} in ${packages}` }] };
    });
    // the packages checkout has no node_modules: its only outside import comes from ours
    build.onResolve({ filter: /^reflect-metadata$/ }, () => ({ path: join(here, 'node_modules/reflect-metadata/Reflect.js') }));
  },
};

const files = (folder) => readdirSync(folder, { recursive: true, withFileTypes: true }).filter((f) => f.isFile() && f.name !== '.DS_Store')
  .map((f) => relative(folder, join(f.parentPath, f.name)).replaceAll('\\', '/')).sort();

const tables = Object.fromEntries(files(lang).filter((name) => name !== 'default.yaml').map((name) => [name.replace('.yaml', ''), { ...texts('default.yaml'), ...texts(name) }]));

const { outputFiles } = await esbuild.build({
  absWorkingDir: here,
  entryPoints: [{ in: join(src, 'index.ts'), out: 'app' }],
  outdir: out,
  bundle: true, format: 'esm', target: 'es2022', charset: 'utf8', legalComments: 'none', minify: true,
  tsconfigRaw: { compilerOptions: { experimentalDecorators: true, useDefineForClassFields: false } },
  define: { LANG_TABLES: JSON.stringify(tables) },
  plugins: [resolver],
  logLevel: 'error',
  write: false,
}).catch(() => process.exit(1));  // esbuild has said why, and what was built stays as it was

rmSync(out, { recursive: true, force: true });
cpSync(assets, out, { recursive: true, filter: (from) => !from.endsWith('.DS_Store') });
for (const page of files(src).filter((name) => name.endsWith('.html'))) writeFileSync(join(out, page), readFileSync(join(src, page), 'utf8').replace('</head>', '    <script type="module" src="/app.js"></script>\n</head>'));
for (const { path, contents } of outputFiles) {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, contents);
}

// app.js carries their code, so their licences go with it
writeFileSync(join(out, 'app.js.LICENSE.txt'), [
  ['@dooboostore/core, core-web, simple-web-component, simple-web-component-library', join(packages, 'LICENSE.md')], ['reflect-metadata', join(here, 'node_modules/reflect-metadata/LICENSE')], ['@ungap/custom-elements', join(here, 'node_modules/@ungap/custom-elements/LICENSE')],
].map(([name, file]) => `${name}\n\n${readFileSync(file, 'utf8').trim()}\n`).join('\n---\n\n'));

// tests/test_srf_gym.py works these out again without Node
const sha = (folder, names) => names.reduce((hash, name) => hash.update(name + '\n').update(readFileSync(join(folder, name))), createHash('sha256')).digest('hex');
const git = (...args) => execFileSync('git', ['-C', packages, ...args], { encoding: 'utf8' }).trim();
writeFileSync(join(out, 'build.json'), JSON.stringify({
  packages: git('rev-parse', 'HEAD') + (git('status', '--porcelain') ? '+changes' : ''),
  build: sha(here, ['build.mjs']), src: sha(src, files(src)), lang: sha(lang, files(lang)), assets: sha(assets, files(assets)), built: sha(out, files(out)),
}, null, 2) + '\n');
