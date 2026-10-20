# Azure Inventory — Revibe (snapshot before teardown, 2026-10-20)

Resource group: `rg-a25ariu0073-9365` · Subscription: Azure for Students
(`0997c84b-eaa2-42d3-b5f1-2f28b522df7b`) · tenant `2c5bdaf4-8ff2-4bd9-bd54-7c50ab219590`

## Resources (name / type / SKU / region)

| Name | Type | SKU | Region |
|---|---|---|---|
| revibe-api-plan | App Service plan (Linux) | B1 Basic, 1 worker | Korea Central |
| revibe-api-9365 | Web app, Python 3.11 (`python -m uvicorn api:app`) | on revibe-api-plan | Korea Central |
| revibe-web | Static Web App (student chat) | Free | East Asia |
| revibe-dashboard | Static Web App (admin console) | Free | East Asia |
| revibe-search | Azure AI Search | Basic | Korea Central |
| a25ariu0073-4949-resource (project: revibe) | Azure OpenAI / AI Foundry | S0 | Central India |
| revibee-resource (project: revibee) | Cognitive Services (AI Foundry, secondary) | S0 | Korea Central |
| revibe-docintel | Document Intelligence | S0 | Korea Central |
| revibestore0073 | Storage account | Standard_LRS | Korea Central |

## Azure OpenAI deployments — on revibee-resource (THE account the app uses:
AZURE_OPENAI_ENDPOINT=https://revibee-resource.openai.azure.com). The Central India
account a25ariu0073-4949-resource has NO deployments (unused by the app).

| Deployment | Model | Version | SKU | Capacity |
|---|---|---|---|---|
| gpt-4.1-mini | gpt-4.1-mini | 2025-04-14 | GlobalStandard | 15 |
| text-embedding-3-small | text-embedding-3-small | 1 | GlobalStandard | 20 |

## App Service app-setting NAMES (values NOT recorded — set fresh on recreate)

```
ADMIN_PASS
ADMIN_USER
ALLOWED_ORIGINS
AUTH_JWT_SECRET
AZURE_OPENAI_CHAT_DEPLOYMENT
AZURE_OPENAI_EMBED_DEPLOYMENT
AZURE_OPENAI_ENDPOINT
AZURE_OPENAI_KEY
AZURE_SEARCH_ADMIN_KEY
AZURE_SEARCH_ENDPOINT
FEEDBACK_STORE
SCM_DO_BUILD_DURING_DEPLOYMENT
WEBSITES_ENABLE_APP_SERVICE_STORAGE
```

Secret values to regenerate/re-set on restore: AZURE_OPENAI_KEY, AZURE_SEARCH_ADMIN_KEY
(from the new resources), AUTH_JWT_SECRET (`openssl rand -hex 32`), ADMIN_USER/ADMIN_PASS.
Non-secret values: ALLOWED_ORIGINS = both SWA URLs (comma-separated),
FEEDBACK_STORE=/home/data/feedback/feedback.jsonl, SCM_DO_BUILD_DURING_DEPLOYMENT=true,
WEBSITES_ENABLE_APP_SERVICE_STORAGE=true.

## Search indexes (schemas + docs in backups/search/)

| Index | Docs exported | Note |
|---|---|---|
| academics-index | 714 | vectors not retrievable — re-embed on restore |
| admission-index | 561 | " |
| careers-index | 97 | " |
| ecell-index | 47 | " |

## Blob containers (revibestore0073) — ALL byte-identical to repo data/, not duplicated in git

| Container | Blobs | Repo equivalent |
|---|---|---|
| academics | 47 | data/academics/ + data/leadership/ (under leadership/ prefix) |
| admission | 17 | data/admission/ |
| careers | 8 | data/careers/ |
| ecell | 4 | data/ecell/ |

## App state (/home/data) — in backups/appdata/ (users.json local-only: password hashes)

feedback.jsonl (6 records, with embeddings) · escalations.jsonl (3) · domain_state.json ·
custom_domains.json · removed_builtins.json · users.json (NOT committed)

## SWA hostnames (for ALLOWED_ORIGINS reference)
```
revibe-web  -> thankful-ocean-010c48800.4.azurestaticapps.net
revibe-dashboard -> kind-hill-0bfae6d00.5.azurestaticapps.net
```
