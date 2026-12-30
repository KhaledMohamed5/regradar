# Pushing this project to GitHub

Everything is committed locally (9 commits, in order). It is not on GitHub yet.

## Steps (about two minutes)

1. Open github.com/KhaledMohamed5 and click **New repository**.
2. Name it `unece-rag`, choose **Public**, and do **not** tick "Add a README file",
   ".gitignore" or "licence" (the repo already has them).
3. In the project folder run:

```bash
cd unece-rag
git remote add origin https://github.com/KhaledMohamed5/unece-rag.git
git branch -M main
git push -u origin main
```

When GitHub asks for a password, paste a personal access token instead:
Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens ->
repository access: `unece-rag`, permission: Contents (read and write).

## What is in the repo

- `app/`, `scripts/`, `eval/`, `data/` (page text and chunk index), `docs/`, README, Dockerfile.
- `data/pdfs/` is not committed (about 30 MB). `python scripts/download_docs.py` fetches it.
