# Worker closing reports

Each section holds one worker's final message, copied verbatim. Line references
point into the pinned snapshot for that worksheet. All five workers ran on
GPT-6.2 Astra (`github-copilot/gpt-6.2-astra`) through the `ultrabrain` category.

| Worksheet | Task id | Wall time | Tool calls |
|---|---|---|---|
| react | `st_01a252fd` | 10m 19s | 36 |
| django | `st_01a252fe` | 7m 27s | 43 |
| kubernetes | `st_01a252ff` | 7m 39s | 36 |
| githubdocs | `st_01a252fc` | 10m 40s | 44 |
| hugodocs | `st_01a252fb` | 12m 22s | 145 |

## react

> **24/24 rows written** to the [completed React worksheet](./labels-ultrabrain-20261207/react-multitarget-queries.csv). The Git path check passed: all 87 selections matched `git ls-tree -r --name-only HEAD` at `ad78e251e2f6`. The header, IDs, queries, row order, and four-column layout are unchanged.
>
> **Flagged rows:**
> - **mt-03:** `createRoot` allocates the FiberRoot; `.render()` schedules an update on it (`ReactDOMRoot.js:135,239`).
> - **mt-09:** The runtime is unspecified. The selected webpack Node entry implements both pipeable and readable streams (`ReactFlightDOMServerNode.js:164,331`).
> - **mt-15:** `H` holds the Hooks dispatcher. Development builds obtain the current owner through `A.getOwner()` (`ReactJSXElement.js:50–58`).
> - **mt-16:** The default client disables `cache()` memoization, so the Fiber-backed path is conditional (`ReactFeatureFlags.js:186`).
> - **mt-20:** The Node and browser `renderToString` wrappers both pass `generateStaticMarkup=false`; the Node wrapper represents both.
>
> **Incomplete rows:** none.

## django

> **24/24 rows written** to the [completed worksheet](./labels-ultrabrain-20261207/django-multitarget-queries.csv). **Path check passed:** all 75 path selections matched `git ls-tree` exactly, and all 66 distinct files matched their contents at commit `879e5d587b84e6fc961829611999431778eb9f6a`. CSV validation confirmed the original header, IDs, queries, row order, and four columns, with UTF-8 encoding, LF endings, and no BOM.
>
> **Flagged judgments:**
> - `mt-dj-01` — Selected the framework WSGI entry point. The project template only binds `application` at startup (`wsgi.py-tpl:16`).
> - `mt-dj-02` — Selected configured-handler lookup and invocation. `django/views/defaults.py` implements the fallback views (`django/urls/resolvers.py:728–736`).
> - `mt-dj-13` — View names use `reverse()`; models supply their own `get_absolute_url()` (`django/shortcuts.py:130–145`).
> - `mt-dj-17` — Selected forward generic-target resolution. The ordinary foreign-key descriptor handles the backing content-type field (`django/contrib/contenttypes/fields.py:226–268`).
>
> **Incomplete rows:** none.
>
> Elapsed: 6m 38s. Tokens: 15,720.

## kubernetes

> Completed **24/24 rows** in the [Kubernetes worksheet](./labels-ultrabrain-20261207/kubernetes-multitarget-queries.csv). The path check passed: all 88 path references matched `git ls-tree` exactly and resolved to 85 distinct regular files at the requested commit. The CSV also passed checks for header, IDs, query text, row order, column count, and UTF-8/LF encoding without a BOM.
>
> **Rows flagged in `notes`:**
> - `mt-k8s-12` — The token controller fills an existing service-account-token Secret; TokenRequest issuance is a separate API-server path (`tokens_controller.go:362`, `storage/token.go:78`).
> - `mt-k8s-18` — The query names no verb. I used CREATE to trace both mutating and validating admission (`handlers/create.go:181–203`).
> - `mt-k8s-19` — The query names no kind. I used Pod creation to show that semantic validation receives the converted internal object (`pod/strategy.go:114–119`).
> - `mt-k8s-24` — I selected the server’s `legacyscheme.Scheme`, which registers both internal and external core types; client-go has a separate scheme (`core/install/install.go:29–37`).
>
> **Incomplete rows:** none.

## githubdocs

> Wrote the [completed worksheet](labels-ultrabrain-20261207/githubdocs-multitarget-queries.csv): **24/24 rows completed; none unfinished.**
>
> **Path check passed: 109/109 selected paths** matched `git ls-tree` at commit `6bbac12f692331057f64881bba6232c15e1e1fe8`. The CSV round-trip preserved the header, IDs, query text, row order, and four columns. The file is UTF-8 with LF endings and no BOM.
>
> **Rows flagged for scope or near-ties:**
>
> - `gdm-02` — The runner-choice guide already demonstrates self-hosted labels and groups; `add-runners.md:46–51` supplies registration.
> - `gdm-03` — The quickstart’s Dependabot steps open personal settings; `configure-dependabot-alerts.md:68–73` gives the single-repository procedure.
> - `gdm-05` — Interpreted “setup” as installing the VS Code extension and preparing its query workspace. The extension includes a CLI (`install-codeql-for-vs-code.md:68–70`).
> - `gdm-06` — `cli-getting-started.md:18–69` introduces the CLI, gives install commands, and walks through a first session, so I omitted the separate overview and installation pages.
> - `gdm-07` — Selected organization-level enablement because the runner controls apply at that scope (`configure-runner-for-coding-agent.md:28–35`).
> - `gdm-16` — Interpreted “forks” as opening a pull request across forks; `creating-a-pull-request-from-a-fork.md:29–39` shows the head fork and upstream base.
> - `gdm-21` — Selected repository and organization secrets because prebuilds can use them. Personal secrets become available only afterward (`configuring-prebuilds.md:111–115`).
> - `gdm-23` — Selected interactive code search. `searching-code.md:18–23` identifies its syntax as legacy REST API syntax where current code search is available.
>
> Elapsed: 9m 43s · 22,243 tokens.

## hugodocs

> **24/24 rows are written** to the [completed worksheet](labels-ultrabrain-20261207/hugodocs-multitarget-queries.csv). **Path check passed:** all 65 path selections matched `git ls-tree -r --name-only HEAD` at `edc02f64025ced707dd49b9d33567bb8acb1045b`. The header, IDs, queries, row order, and four-column structure are unchanged. UTF-8, LF line endings, and absence of a BOM were verified.
>
> **Flagged rows** (source paths relative to `content/en/`):
>
> - `mt-hd-01` — Selected `.Translations` for other language versions. `.AllTranslations` also includes the current page (`methods/page/AllTranslations.md:3`).
> - `mt-hd-02` — Interpreted “term page collection” as the terms assigned to a page (`methods/page/GetTerms.md:22`). `Taxonomy.Get` performs the inverse lookup.
> - `mt-hd-04` — Omitted the standalone minify and fingerprint references: the PostCSS example shows both operations in sequence (`functions/css/PostCSS.md:59`).
> - `mt-hd-06` — Interpreted “import theme components” as `module.imports`. The theme-components guide demonstrates the separate top-level `theme` list (`hugo-modules/theme-components.md:13`).
> - `mt-hd-18` — Used the example that exposes the current pager number, total, and navigation links together (`methods/pager/TotalPages.md:23`).
> - `mt-hd-23` — The archetypes guide covers the command, template lookup, and resulting content path in one file (`content-management/archetypes.md:13`).
> - `mt-hd-24` — Selected GitHub Pages and Netlify. The Cloudflare guide deploys a Worker (`host-and-deploy/host-on-cloudflare/index.md:195`); the only Cloudflare Pages reference concerns 404 handling (`templates/404.md:44`).
>
> **Unjudged rows:** none. The Cloudflare Pages portion of `mt-hd-24` is the only coverage gap.
