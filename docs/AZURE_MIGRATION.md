# Azure migration and operations

## Status and scope

The application has Azure adapters for Azure OpenAI, AI Search, Blob Storage, Entra ID,
Azure Monitor, and PostgreSQL. The repository also contains an Azure Bicep foundation and a
**manual-only** GitHub Actions deployment workflow.

This is not evidence that an Azure subscription has been provisioned or that production data
has been moved. No Azure deployment, live authentication cutover, or data copy has been run.
The existing `main` workflow still deploys to EC2. The Azure workflow is deliberately
`workflow_dispatch` only; do not disable the current route until the Azure environment passes
the acceptance checks below.

## Target architecture

| Concern | Azure target | Current transition path |
|---|---|---|
| User identity | Microsoft Entra ID access tokens | Cognito verification remains available |
| Generation and embeddings | Azure OpenAI deployments | Gemini remains usable for local/rollback work |
| Dense vector search | Azure AI Search | Milvus/Zilliz remains the migration source |
| Original PDFs | Azure Blob Storage with managed identity | Local disk and Cloudflare R2 remain available |
| Research metadata, jobs, and drafts | Azure Database for PostgreSQL Flexible Server | Local SQLite remains for development |
| API and research worker | Azure Container Apps | Existing EC2/Compose deployment remains unchanged |
| Secrets | Azure Key Vault references | Inject secrets through the runtime identity; do not commit them |
| Logs and metrics | Azure Monitor / Application Insights | Local structured logs remain available |
| Image registry | Azure Container Registry | GHCR remains used by the existing EC2 path |

The Bicep template creates a VNet-integrated Container Apps environment and a private
PostgreSQL server. Blob, Search, OpenAI, and Key Vault use authenticated service endpoints;
the template does not configure private endpoints for those services. Before production,
confirm region/model quota, PostgreSQL sizing and backup policy, network policy, retention,
cost budgets, and service availability for the chosen subscription.

The template grants the runtime identity Azure AI Search **Search Service Contributor** so
the application can create its indexes on first use. This is broader than normal query/write
access. After both indexes exist, review the service permissions, grant only the required
index data roles, and set `AZURE_AI_SEARCH_CREATE_INDEXES=false`.

## Required deployment inputs

Provisioning requires an Azure subscription and an operator with resource deployment and
role-assignment permissions. The Bicep parameters include:

- `environmentName`: lowercase, DNS-safe prefix.
- `entraTenantId` and `entraApiAudience`: the tenant and API audience configured in Entra.
- `postgresAdminUsername`/`postgresAdminPassword`, `postgresAppPassword`, and
  `postgresMigratorPassword`: the API/worker use `rag_app`, while the one-shot deployment
  job uses `rag_migrator` for Alembic. The administrator provisions both roles but is never
  used by the API or worker. Keep the passwords in a secure parameter file outside the repo.
- `corsAllowedOrigins`: exact browser frontend origins; leave empty when there is no browser
  client.
- `openAiLocation`, model deployment names, Search SKU, and PostgreSQL SKU: choose only after
  checking regional availability, quota, and cost.

Review the full deployment before applying it:

```sh
az login
az account set --subscription "$AZURE_SUBSCRIPTION_ID"
az group create --name "$AZURE_RESOURCE_GROUP" --location "$AZURE_LOCATION"
az deployment group what-if \
  --resource-group "$AZURE_RESOURCE_GROUP" \
  --template-file infra/azure/main.bicep \
  --parameters @/secure/path/azure.parameters.json
```

Only after reviewing the `what-if` output should an authorized operator run
`az deployment group create` with the same arguments. Keep the secure parameter file outside
Git, restrict its permissions, and do not put credentials in shell history or workflow logs.
The deployment identity also needs Key Vault secret-write rights because the template creates
the database connection and Monitor connection-string secrets. A separate Key Vault contains
the administrator, migration, and application URLs. It is readable only by the one-shot
database bootstrap job; the API and worker receive only the application-role URL. The
application role receives data access while schema changes run under the migration role.
Role assignment propagation can delay the first container startup.

The template uses a public sample container image as a bootstrap placeholder. The first
application release must replace it with the project image; the API ingress starts internal
and the manual deployment workflow enables external ingress only after publishing the project
image. Do not route users to the placeholder applications.

After provisioning, inspect deployment outputs with
`az deployment group show --resource-group "$AZURE_RESOURCE_GROUP" --name <deployment-name>
--query properties.outputs`. Use the returned names for the GitHub environment variables.

## Manual GitHub Actions deployment

The `Deploy to Azure` workflow builds the current commit, pushes its SHA-tagged image to ACR,
bootstraps the separate application and migration database roles, runs Alembic migrations as
the migration role, updates the API and worker, and checks `/health`. It does **not**
provision Azure resources or move data. It does not run on `push`.

Configure a protected GitHub environment named `azure-production`, with required reviewer
approval, and add these environment **variables**:

- `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`
- `AZURE_RESOURCE_GROUP`, `AZURE_ACR_NAME`
- `AZURE_API_CONTAINER_APP`, `AZURE_WORKER_CONTAINER_APP`, `AZURE_MIGRATION_JOB`

Configure an Entra federated credential for the GitHub deployment identity with issuer
`https://token.actions.githubusercontent.com`, audience `api://AzureADTokenExchange`, and
subject `repo:nithishkumar2022020/RAG_BACKEND:environment:azure-production`. Grant only the
deployment permissions it needs, including ACR push and Container Apps update/job execution.
Do not add a client secret to GitHub.

Run the workflow manually only after infrastructure, role assignments, application settings,
index definitions, database migrations, and the initial data pilot are ready. A successful
workflow run is not by itself a production cutover approval.

## Data migration

All copy commands are **dry-run by default**. They never delete source data. Keep the source
services online and take provider-native backups/snapshots before the production copy.
Execute the pilot with a small `--max-*` limit, verify results and application access, then
run the full copy during an approved migration window.

### R2 originals to Blob

Configure the existing `R2_*` source variables and Azure Blob destination settings. Boto3
remains a runtime dependency while the R2 adapter is still supported. For local testing, use
an Azure identity with Blob Data Contributor; the deployed Container Apps use their managed
identities.

```sh
uv run python -m app.operations.migrate_r2_to_azure_blob --max-objects 10
uv run python -m app.operations.migrate_r2_to_azure_blob --max-objects 10 --execute
```

After verifying the pilot, run without `--max-objects` and with `--execute`. The migration
preserves the object path relative to `R2_PREFIX`, placing it under `AZURE_STORAGE_PREFIX`.
Existing destination blobs are skipped, making retries safe. Source R2 objects are retained.

### Research SQL data to PostgreSQL

Create the destination schema and roles first by setting
`POSTGRES_ADMIN_URL`, `MIGRATION_DATABASE_URL`, and `RESEARCH_DATABASE_URL` through a secure
local environment or secret store, then run
`uv run python -m app.operations.bootstrap_postgres`. Alembic uses the migration role; the
API/worker connection remains the restricted application role. Set
`SOURCE_RESEARCH_DATABASE_URL` and `TARGET_RESEARCH_DATABASE_URL` for the data copy the same
way; do not pass database URLs on the command line.

```sh
uv run python -m app.operations.migrate_research_database
uv run python -m app.operations.migrate_research_database --batch-size 500 --execute
```

This copies the research tables in foreign-key order, uses bounded batches, and skips
conflicting rows so a partial migration can be retried. It does not drop or truncate data.
For an Entra cutover, also pass `--owner-mapping /secure/path/owner-map.csv`. The CSV must have
exactly the headers `source_sub,target_sub`. Generate this mapping from a verified account
linking process; do not guess matches from email addresses. In Entra mode, an unmapped owner
stops the copy rather than silently changing access.

### Milvus vectors to Azure AI Search

This migration **re-embeds text with the configured Azure OpenAI embedding deployment**. Do
not copy Milvus vectors directly: vectors from different embedding models are not
interchangeable even when their dimensions happen to match. Set `MODEL_PROVIDER=azure_openai`,
`VECTOR_STORE_BACKEND=azure_ai_search`, the Azure model/search settings, the source Milvus
connection, and the same `EMBEDDING_DIMENSION` expected by the target indexes.

```sh
uv run python -m app.operations.migrate_vector_indexes \
  --collection both --max-chunks 20
uv run python -m app.operations.migrate_vector_indexes \
  --collection both --max-chunks 20 --execute
```

For Entra mode, include `--owner-mapping /secure/path/owner-map.csv`. The mapping is applied to
PDF chunk ownership before indexing; research evidence retains its workspace IDs, while the
SQL migration maps workspace ownership. Index writes preserve source IDs and can be retried.
The source Milvus collections are never deleted. Re-run a dry-run after the pilot and before
the full copy.

### Identity and access cutover

Cognito and Entra subject identifiers are not equivalent. Switching `IDENTITY_PROVIDER` without
an audited mapping can make previously owned documents inaccessible or, worse, associate them
with the wrong account. The API trusts only the verified token subject; migration must map
`research_workspaces.owner_sub` and PDF `owner_id` values before Entra traffic is enabled.
The mapping CSV contains sensitive account-linkage data: store it securely, restrict access,
and remove it from the migration host after verification.

Entra does not import Cognito passwords. Plan account invitation, verified identity linking,
or password reset separately. Keep Cognito authentication and the old deployment available
until users can sign in and their document/workspace access is verified.

## Cutover acceptance and rollback

Before sending production traffic to Azure:

1. Confirm the infrastructure what-if, Azure roles, managed-identity access, and Key Vault
   references. Verify network access to the private PostgreSQL server from each Container App.
2. Run unit tests, Ruff, the full test suite, strict documentation build, and the Bicep compile.
3. Run Alembic migrations and verify all research tables in PostgreSQL.
4. Pilot R2 object copy, SQL copy, and **re-embedding** into Search. Check object counts and
   representative document ownership, filters, citations, research evidence, and exports.
5. Test Entra tokens for expected tenant/audience and verify unauthorized users cannot retrieve
   other users' documents or workspaces.
6. Test ingestion, retrieval, research worker leases/retries, database recovery, telemetry,
   resource health, backup restore, and API health through HTTPS.
7. Obtain an explicit cutover approval. Retain old services and backups until the rollback
   window expires.

Rollback should route requests to the still-running previous deployment and restore its
original provider configuration. Do not reverse-copy Azure Search vectors into Milvus as if
they were Gemini vectors: re-embed with the original model or restore a source snapshot.
Database rollback requires a deliberate write-reconciliation plan; switching traffic alone
does not copy writes made after cutover back to the old database.

## Local validation

```sh
uv run python -m pytest
uv run ruff check app tests
uv run mkdocs build --strict
az bicep build --file infra/azure/main.bicep --outfile /tmp/main.json
```

These checks validate code and template shape only. Live identity, quota, network,
managed-identity role propagation, data integrity, and recovery require a provisioned Azure
test environment.
