# RESTORE.md — rebuild Revibe on Azure from this repo (~1 hour)

Everything needed is in this repo: source docs (`data/`), index schemas + exported docs
(`backups/search/`), app state (`backups/appdata/`), and the resource spec
(`backups/azure-inventory.md`). Secrets are NOT stored anywhere — you regenerate them.

Prereqs: `az login` (Azure for Students, sub `0997c84b-eaa2-42d3-b5f1-2f28b522df7b`),
this repo + the two frontend repos checked out.

## 1. Resource group + core resources

```bash
RG=rg-a25ariu0073-9365          # or a new name — then update it everywhere below
az group create -n $RG -l koreacentral

# Azure OpenAI (koreacentral worked before; model availability can vary by region)
az cognitiveservices account create -g $RG -n revibee-resource -l koreacentral \
  --kind OpenAI --sku S0 --yes
az cognitiveservices account deployment create -g $RG -n revibee-resource \
  --deployment-name gpt-4.1-mini --model-name gpt-4.1-mini --model-version 2025-04-14 \
  --model-format OpenAI --sku-name GlobalStandard --sku-capacity 15
az cognitiveservices account deployment create -g $RG -n revibee-resource \
  --deployment-name text-embedding-3-small --model-name text-embedding-3-small \
  --model-version 1 --model-format OpenAI --sku-name GlobalStandard --sku-capacity 20

# AI Search (Basic — this is the main monthly cost, ~$75/mo)
az search service create -g $RG -n revibe-search --sku basic -l koreacentral

# Storage (only needed if you want the blob copies back; the repo data/ is the source
# of truth — ingestion reads local files, so this step is OPTIONAL)
az storage account create -g $RG -n revibestore0073 -l koreacentral --sku Standard_LRS
```

## 2. Local .env (backend repo root — gitignored)

```
AZURE_OPENAI_ENDPOINT=https://revibee-resource.openai.azure.com
AZURE_OPENAI_KEY=<az cognitiveservices account keys list -g $RG -n revibee-resource>
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4.1-mini
AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-small
AZURE_SEARCH_ENDPOINT=https://revibe-search.search.windows.net
AZURE_SEARCH_ADMIN_KEY=<az search admin-key show -g $RG --service-name revibe-search>
```

## 3. Rebuild the search indexes (re-embeds locally — vectors weren't exportable)

Schemas are in `backups/search/<index>-schema.json`; the ingest scripts rebuild
index + docs + embeddings from the repo's `data/` (same pipeline that built them):

```bash
source .venv/bin/activate        # or pip install -r requirements.txt
python build_index.py            # admission/careers/academics (see script's flags)
python ingest_ecell.py           # ecell-index (47 chunks)
```

Expected doc counts (verify against these): academics-index 714, admission-index 561,
careers-index 97, ecell-index 47. Embedding cost ≈ a few ₹ total.

If a script's exact invocation has drifted, the raw exported docs in
`backups/search/*-docs.json` + each `*-schema.json` can be PUT/POSTed directly to the
service instead (create index from schema, then batch-upload docs, then re-embed the
`content_vector` field — the ingest path is simpler).

## 4. Backend App Service

```bash
az appservice plan create -g $RG -n revibe-api-plan --is-linux --sku B1 -l koreacentral
az webapp create -g $RG -p revibe-api-plan -n revibe-api-9365 --runtime "PYTHON:3.11"
az webapp config set -g $RG -n revibe-api-9365 \
  --startup-file "python -m uvicorn api:app --host 0.0.0.0 --port 8000"

az webapp config appsettings set -g $RG -n revibe-api-9365 --settings \
  SCM_DO_BUILD_DURING_DEPLOYMENT=true \
  WEBSITES_ENABLE_APP_SERVICE_STORAGE=true \
  FEEDBACK_STORE=/home/data/feedback/feedback.jsonl \
  AZURE_OPENAI_ENDPOINT=... AZURE_OPENAI_KEY=... \
  AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4.1-mini AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-small \
  AZURE_SEARCH_ENDPOINT=... AZURE_SEARCH_ADMIN_KEY=... \
  AUTH_JWT_SECRET=$(openssl rand -hex 32) \
  ADMIN_USER=<choose> ADMIN_PASS=<choose> \
  ALLOWED_ORIGINS=<chat SWA url>,<dashboard SWA url>      # set after step 6

# Deploy
git archive HEAD -o /tmp/revibe.zip
az webapp deploy -g $RG -n revibe-api-9365 --type zip --src-path /tmp/revibe.zip
az webapp restart -g $RG -n revibe-api-9365
```

## 5. Restore app state to /home/data (Kudu VFS, after the app exists)

```bash
TOK=$(az account get-access-token --resource https://management.azure.com --query accessToken -o tsv)
SCM=https://revibe-api-9365.scm.azurewebsites.net/api/vfs/data
curl -X PUT "$SCM/feedback/feedback.jsonl" -H "Authorization: Bearer $TOK" \
  -H "If-Match: *" --data-binary @backups/appdata/feedback.jsonl
for f in escalations.jsonl domain_state.json custom_domains.json removed_builtins.json; do
  curl -X PUT "$SCM/$f" -H "Authorization: Bearer $TOK" -H "If-Match: *" \
    --data-binary @backups/appdata/$f
done
# users.json (password hashes) is in backups/local-only/ (NOT in git) — restore it the
# same way, or just let ADMIN_USER/ADMIN_PASS re-seed the admin and have students
# re-register.
az webapp restart -g $RG -n revibe-api-9365   # reload in-memory feedback examples
```

## 6. Frontends (two Static Web Apps; region policy needed --location eastasia)

```bash
az staticwebapp create -g $RG -n revibe-web --location eastasia
az staticwebapp create -g $RG -n revibe-dashboard --location eastasia
# note each defaultHostname, put BOTH into ALLOWED_ORIGINS (step 4), then:

# chat (repo: ~/Desktop/ReVibe/revibe-your-campus-compass)
VITE_API_URL=https://revibe-api-9365.azurewebsites.net npm run build
npx @azure/static-web-apps-cli deploy dist --env production --deployment-token \
  "$(az staticwebapp secrets list --name revibe-web -g $RG --query properties.apiKey -o tsv)"

# admin console (repo: ~/Desktop/revibe-dashboard-app) — same, token from revibe-dashboard
```

## 7. Smoke test

/health → 200 · admin /auth/login → role admin · /admin/domains → 4 built-ins ·
/ask "What is the B.Tech CSE fee?" → Admissions & Fees with citations · thumbs-up while
logged in → 200 · console Domains tab → toggles + Add domain work.

Optional: re-upload blobs to revibestore0073 from `data/` (containers: admission,
careers, ecell, academics — academics also holds `data/leadership/` under a
`leadership/` prefix). Nothing at runtime reads blob storage; it's only the ingest
source archive, so this is purely for parity.
