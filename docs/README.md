# HexEngine documentation

This standalone Blood 0.0.30 package builds six static pages. The generator needs the two PNGs from the repository’s `assets/` directory. It never loads an inference backend or opens a DSP session.

## Build and preview

Install [Blood 0.0.30](https://github.com/anomalyco/blood/releases/tag/v0.0.30) with its matching `std-store` and Clang 18 or later on Linux ARM64 (16 or later on x86-64). From the repository root, run the following commands in one shell.

```sh
cd docs
export PATH="$HOME/.blood/bin:$PATH"
blood pkg fetch
blood run --release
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
- [src/render.blood](src/render.blood) uses official `pkg/md` in document mode for tables, lists, fenced code and unique heading IDs. The dependency lock also pins `pkg/ansi` and `pkg/html`. Document mode keeps SVG titles that the strict GFM tag filter escapes. Raw HTML is enabled for trusted repository content only.
- Keep each SVG inside its Markdown figure with a `viewBox`, accessible title and description. [static/style.css](static/style.css) repositions the labeled groups for narrow containers. Inspect both sizes when changing a diagram.
- Check measurements against the [project README](../README.md) and CLI examples against the [server source](../packages/hexnpu_serve/src/). Keep per-stream results separate from totals and host RSS separate from device allocations.

## Verify

```sh
blood check
blood lint
blood lint --dead --entry docs.main src/*.blood
blood test
blood run --release
```

Tests cover escaping, Markdown, navigation, SVG labels, asset copies and local links including fragments. The integration test builds a complete site in a temporary directory and releases it on exit.

CI requires zero lint findings across the package and checks `src/` for dead and test-only definitions. Blood 0.0.30 delegates named Markdown entities to `pkg/html`, so the generator needs no lint exceptions.

## Publish

Select **GitHub Actions** as the Pages source under **Settings → Pages**. On pushes to `main`, [the workflow](../.github/workflows/pages.yml) verifies the pinned Linux release archive, checks the package, runs the tests and uploads only `dist/`, including `.nojekyll`. Cache and output directories stay out of version control.
