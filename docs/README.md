# HexEngine documentation

This standalone Blood 0.0.19 package builds six static pages. The generator needs the two PNGs from the repository’s `assets/` directory. It never loads an inference backend or opens a DSP session.

## Build and preview

Install [Blood 0.0.19](https://github.com/anomalyco/blood/releases/tag/v0.0.19) with its matching `std-store` and Clang 16 or later. From the repository root, run the following commands in one shell.

```sh
cd docs
export PATH="$HOME/.blood/bin:$PATH"
export XDG_CACHE_HOME="$PWD/.blood/cache"
blood pkg fetch
blood run hexengine_docs.main
```

Open `dist/index.html` in a browser. All links and asset paths are relative, so the pages also work under a GitHub Pages project path. For an optional HTTP preview at [127.0.0.1:8000](http://127.0.0.1:8000/), run this command inside `docs/`.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

The pages work without JavaScript, external fonts or a CDN. The browser’s native disclosure control handles the mobile menu. [motion.js](static/motion.js) adds reading progress, section highlighting, copy buttons and motion. With reduced motion enabled, section highlighting and copying still work. If the browser blocks clipboard access, the button selects the code for manual copying.

## Edit a page

| Markdown source | Output |
| --- | --- |
| [Overview](content/index.md) | `index.html` |
| [Quick start and API](content/guide.md) | `guide.html` |
| [Silicon map](content/silicon.md) | `silicon.html` |
| [Architecture](content/architecture.md) | `architecture.html` |
| [Life of a token](content/token-journey.md) | `token-journey.html` |
| [Safety, benchmarks and credits](content/safety-and-credits.md) | `safety-and-credits.html` |

- Keep navigation labels, order, icons and descriptions in [src/pages.blood](src/pages.blood). The generator fills the overview’s `<!-- directory -->` marker and builds the page outline from level-two headings. Check fragment links after renaming headings.
- [src/render.blood](src/render.blood) uses official `pkg/md` in document mode for tables, lists, fenced code and unique heading IDs. The dependency lock also pins `pkg/ansi`. Document mode keeps SVG titles that the strict GFM tag filter escapes. Raw HTML is enabled for trusted repository content only.
- Keep each SVG inside its Markdown figure with a `viewBox`, accessible title and description. [static/style.css](static/style.css) repositions the labeled groups for narrow containers. Inspect both sizes when changing a diagram.
- Check measurements against the [project README](../README.md) and CLI examples against the [server source](../experiments/blood-host/packages/hexnpu_serve/src/). Keep per-stream results separate from totals and host RSS separate from device allocations.

## Verify

```sh
blood check
blood lint
blood lint --dead --entry hexengine_docs.main src/
blood test
blood run hexengine_docs.main
```

Tests cover escaping, Markdown, navigation, SVG labels, asset copies and local links including fragments. The integration test builds a complete site in a temporary directory and releases it on exit.

Blood 0.0.19 also lints third-party source. Its `large_copy_struct` rule flags the official renderer’s static `md.Entities` table. [blood-lint.json](blood-lint.json) allows that single rule for the package. CI separately checks `src/` with the configuration removed, so the rule still applies to every generator and test definition in CI.

## Publish

Select **GitHub Actions** as the Pages source under **Settings → Pages**. On pushes to `main`, [the workflow](../.github/workflows/pages.yml) verifies the pinned Linux release archive, checks the package, runs the tests and uploads only `dist/`, including `.nojekyll`. Cache and output directories stay out of version control.
