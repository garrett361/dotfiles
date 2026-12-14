# Publishing a report as a Hugging Face Space

The team reads shared reports as private static Spaces under the PrimeIntellect organization, for example https://huggingface.co/spaces/<org>/<space>. Use this when the user asks for a Space or the report is for the team; the content and checks in SKILL.md apply unchanged.

## What a Space holds

- A private static Space: `README.md` with front matter, an `index.html` that is a complete document (doctype, `<html>`, `<head>` with charset and viewport, `<body>`), and any local CSS, JS or JSON files it references by relative path. Nothing runs server side.
- `README.md` front matter: `title`, `emoji`, `colorFrom`, `colorTo`, `sdk: static`, `pinned: false`, `short_description` (at most 60 characters). Below it, one short paragraph on what the report shows.
- Name the Space by project, model and topic in lowercase with hyphens, plus the issue or PR number when there is one (`proj-8b-mfu-123`, `proj-8b-topic`).

## From an artifact page

- An artifact page is a fragment the artifact host wraps; for a Space, wrap it in a full document and drop host-only bits (`claude:` meta tags, `window.claude` runtime calls, artifact capabilities).
- Links to claude.ai artifacts are private to their owner; replace them with the Space of that report or say the report is not shared yet.
- No local filesystem paths: say where data and code live in shareable terms (a pushed branch, a commit, a W&B run) or that they are not published yet.

## Commands

- Auth comes from `HF_TOKEN` in the environment. Use the `hf` CLI (checked with version 2.4.0); read `hf repos create --help` and `hf upload --help` if the version differs.
- Create, then upload the folder holding `README.md` and `index.html`:
  - `hf repos create PrimeIntellect/<name> --type space --sdk static --private`
  - `hf upload PrimeIntellect/<name> <dir> . --type space --commit-message "<what changed>"`
- Creating a static Space adds a template `style.css`; delete it if the page does not use it (`--delete "style.css"` on the upload).
- Reports are visible inside PrimeIntellect only: create every Space private under the PrimeIntellect organization (private org Spaces are readable by org members), never public and never under another owner. When someone asks to "make it visible to the team", confirm it is private under the org rather than changing visibility.

## Check and update

- Check the upload landed: `https://huggingface.co/api/spaces/PrimeIntellect/<name>` with the token lists the files and `runtime.stage` RUNNING, and `index.html` fetched from `.../resolve/main/index.html` matches the local file.
- Update by uploading the changed folder to the same Space with a commit message saying what changed; the URL stays the same.
- Give the user the Space URL (https://huggingface.co/spaces/PrimeIntellect/<name>).
