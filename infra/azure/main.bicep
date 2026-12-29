targetScope = 'resourceGroup'

// ============================================================================
// SYNQRA Scholar — Forever-$0 Azure Resource Group Template
// ============================================================================
// Default region: southeastasia (paired with Neon Singapore ap-southeast-1).
//
// ZERO PAID TRAPS BY DESIGN:
// - NO Azure AI Search, NO Azure OpenAI, NO Azure Container Registry (ACR),
//   NO Azure Database for PostgreSQL, NO Azure Blob Storage, NO VNet / Private
//   DNS Zones, and NO Azure Key Vault. Every one of those incurs recurring
//   charges immediately or after 30-day / 12-month promotional windows expire.
// - Compute runs exclusively on Azure Container Apps Consumption (Always-Free
//   monthly grant: 180,000 vCPU-seconds + 360,000 GiB-seconds + 2M requests)
//   with minReplicas: 0 on the API and Manual on-demand Jobs (--drain-and-exit)
//   for background research and schema migrations ($0.00 idle cost).
// - Logs route to a PerGB2018 Log Analytics Workspace hard-capped at
//   0.15 GB/day (~4.5 GB / 30 days), strictly under the 5 GB/mo Always-Free tier.
// ============================================================================

@description('Lowercase letters, numbers, and hyphens used as the resource name prefix.')
@minLength(3)
@maxLength(16)
param environmentName string = 'synqra'

@description('Azure region for all resources. Defaults to southeastasia near Neon Singapore (ap-southeast-1).')
param location string = 'southeastasia'

@description('Container image pulled from GitHub Container Registry (GHCR) instead of paid ACR.')
param containerImage string = 'ghcr.io/nithishkumar2022020/rag_backend:latest'

@description('Optional GHCR username when pulling from a private GHCR package. Leave empty for public GHCR images.')
param ghcrUsername string = ''

@description('Optional GHCR read-only personal access token (read:packages) when pulling from a private GHCR package.')
@secure()
param ghcrReadToken string = ''

@description('Microsoft Entra ID tenant GUID (Always-Free up to 50,000 MAUs).')
@minLength(1)
param entraTenantId string

@description('Microsoft Entra ID API audience / Application ID URI (for example, api://<client-id>).')
@minLength(1)
param entraApiAudience string

@description('Microsoft Entra ID SPA public client ID used by the Cloudflare Pages frontend (PKCE).')
param entraSpaClientId string = ''

@description('Explicit browser origins allowed by CORS (for example, ["https://synqra-scholar.pages.dev"]). Never "*".')
param corsAllowedOrigins array = []

@description('Neon Serverless PostgreSQL connection URL in Singapore (postgresql+psycopg://...?sslmode=require).')
@secure()
@minLength(1)
param researchDatabaseUrl string

@description('Master key (>=32 random characters) for HKDF + AES-256-GCM server-side BYOK vault encryption.')
@secure()
@minLength(32)
param byokMasterKey string

@description('Comma-separated Google AI Studio Gemini API keys for embeddings and primary generation.')
@secure()
@minLength(1)
param geminiApiKeys string

@description('Optional comma-separated Groq API keys for zero-downtime free-tier failover and sub-agent fanout.')
@secure()
param groqApiKeys string = ''

@description('Optional comma-separated Cerebras API keys for zero-downtime free-tier failover.')
@secure()
param cerebrasApiKeys string = ''

@description('Optional comma-separated OpenRouter API keys for free-model fallback.')
@secure()
param openrouterApiKeys string = ''

@description('Cloudflare Account ID owning the Forever-Free 10 GB R2 bucket.')
@minLength(1)
param r2AccountId string

@description('Cloudflare R2 bucket name used for raw PDF/DOCX/TXT storage ($0 egress).')
@minLength(1)
param r2Bucket string = 'synqra-documents'

@description('Object key prefix inside the Cloudflare R2 bucket.')
param r2Prefix string = 'documents'

@description('Cloudflare R2 S3-compatible Access Key ID.')
@secure()
@minLength(1)
param r2AccessKeyId string

@description('Cloudflare R2 S3-compatible Secret Access Key.')
@secure()
@minLength(1)
param r2SecretAccessKey string

@description('Optional contact email sent in User-Agent headers to polite scholarly APIs (Crossref, OpenAlex, Semantic Scholar).')
param researchContactEmail string = ''

@description('Optional email address to deploy a $1.00/mo Azure Consumption Budget with a $0.01 (1%) zero-spend early warning.')
param budgetAlertEmail string = ''

@description('ISO-8601 start of the current billing month for the optional Azure Consumption Budget (must be YYYY-MM-01T00:00:00Z).')
param budgetStartDate string = '${utcNow('yyyy-MM')}-01T00:00:00Z'

var suffix = take(uniqueString(resourceGroup().id, environmentName), 6)
var logWorkspaceName = take('${environmentName}-logs-${suffix}', 63)
var appInsightsName = take('${environmentName}-insights-${suffix}', 63)
var containerAppsEnvironmentName = take('${environmentName}-aca-env', 60)
var apiAppName = take('${environmentName}-api', 32)
var workerJobResourceName = take('${environmentName}-worker-job', 32)
var migrationJobResourceName = take('${environmentName}-migration-job', 32)

// Built-in Azure role "Container Apps Jobs Operator" (Microsoft.App/jobs/read + Microsoft.App/jobs/*/action).
// Scoped strictly to `workerJob` below so `api` can trigger `Microsoft.App/jobs/start/action` on `workerJob`
// and has zero permissions on `migrationJob`, `api`, `appsEnvironment`, or any other resource in the group,
// without requiring subscription-level custom role definition write privileges.
var containerAppsJobsOperatorRoleId = 'b9a307c4-5aa3-4b52-ba60-2b17c136cd7b'

var useGhcrAuth = !empty(ghcrUsername) && !empty(ghcrReadToken)
var ghcrRegistries = useGhcrAuth
  ? [
      {
        server: 'ghcr.io'
        username: ghcrUsername
        passwordSecretRef: 'ghcr-read-token'
      }
    ]
  : []

// Native ACA encrypted secrets eliminate Azure Key Vault per-operation billing while keeping credentials encrypted at rest.
// Optional provider keys are added only when non-empty because ACA rejects empty-string secret values.
var runtimeSecrets = concat(
  [
    {
      name: 'research-database-url'
      value: researchDatabaseUrl
    }
    {
      name: 'byok-master-key'
      value: byokMasterKey
    }
    {
      name: 'gemini-api-keys'
      value: geminiApiKeys
    }
    {
      name: 'r2-access-key-id'
      value: r2AccessKeyId
    }
    {
      name: 'r2-secret-access-key'
      value: r2SecretAccessKey
    }
    {
      name: 'azure-monitor-connection-string'
      value: appInsights.properties.ConnectionString
    }
  ],
  !empty(groqApiKeys)
    ? [
        {
          name: 'groq-api-keys'
          value: groqApiKeys
        }
      ]
    : [],
  !empty(cerebrasApiKeys)
    ? [
        {
          name: 'cerebras-api-keys'
          value: cerebrasApiKeys
        }
      ]
    : [],
  !empty(openrouterApiKeys)
    ? [
        {
          name: 'openrouter-api-keys'
          value: openrouterApiKeys
        }
      ]
    : [],
  useGhcrAuth
    ? [
        {
          name: 'ghcr-read-token'
          value: ghcrReadToken
        }
      ]
    : []
)

var sharedRuntimeEnv = [
  {
    name: 'APP_ENV'
    value: 'production'
  }
  {
    name: 'PORT'
    value: '8000'
  }
  {
    name: 'IDENTITY_PROVIDER'
    value: 'entra_id'
  }
  {
    name: 'ENTRA_TENANT_ID'
    value: entraTenantId
  }
  {
    name: 'ENTRA_API_AUDIENCE'
    value: entraApiAudience
  }
  {
    name: 'ENTRA_SPA_CLIENT_ID'
    value: entraSpaClientId
  }
  {
    name: 'CORS_ALLOWED_ORIGINS'
    value: join(corsAllowedOrigins, ',')
  }
  {
    name: 'AZURE_SUBSCRIPTION_ID'
    value: subscription().subscriptionId
  }
  {
    name: 'AZURE_RESOURCE_GROUP'
    value: resourceGroup().name
  }
  {
    name: 'AZURE_WORKER_JOB_NAME'
    value: workerJobResourceName
  }
  {
    name: 'DOCUMENT_STORAGE_BACKEND'
    value: 'r2'
  }
  {
    name: 'R2_ACCOUNT_ID'
    value: r2AccountId
  }
  {
    name: 'R2_BUCKET'
    value: r2Bucket
  }
  {
    name: 'R2_PREFIX'
    value: r2Prefix
  }
  {
    name: 'R2_ACCESS_KEY_ID'
    secretRef: 'r2-access-key-id'
  }
  {
    name: 'R2_SECRET_ACCESS_KEY'
    secretRef: 'r2-secret-access-key'
  }
  {
    name: 'RESEARCH_DATABASE_URL'
    secretRef: 'research-database-url'
  }
  {
    name: 'BYOK_MASTER_KEY'
    secretRef: 'byok-master-key'
  }
  {
    name: 'GEMINI_API_KEYS'
    secretRef: 'gemini-api-keys'
  }
  !empty(groqApiKeys)
    ? {
        name: 'GROQ_API_KEYS'
        secretRef: 'groq-api-keys'
      }
    : {
        name: 'GROQ_API_KEYS'
        value: ''
      }
  !empty(cerebrasApiKeys)
    ? {
        name: 'CEREBRAS_API_KEYS'
        secretRef: 'cerebras-api-keys'
      }
    : {
        name: 'CEREBRAS_API_KEYS'
        value: ''
      }
  !empty(openrouterApiKeys)
    ? {
        name: 'OPENROUTER_API_KEYS'
        secretRef: 'openrouter-api-keys'
      }
    : {
        name: 'OPENROUTER_API_KEYS'
        value: ''
      }
  {
    name: 'AZURE_MONITOR_CONNECTION_STRING'
    secretRef: 'azure-monitor-connection-string'
  }
  {
    name: 'RESEARCH_CONTACT_EMAIL'
    value: researchContactEmail
  }
]

// 1. Hard-Capped Log Analytics Workspace (0.15 GB/day * 31d = 4.65 GB/mo < 5.0 GB/mo Always-Free grant)
resource logWorkspace 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: logWorkspaceName
  location: location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
    workspaceCapping: {
      dailyQuotaGb: json('0.15')
    }
  }
}

// 2. Workspace-Backed Application Insights for OpenTelemetry Traces & Metrics
resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: appInsightsName
  location: location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    IngestionMode: 'LogAnalytics'
    WorkspaceResourceId: logWorkspace.id
  }
}

// 3. Serverless Consumption Container Apps Environment (No VNet / Private DNS charges)
resource appsEnvironment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: containerAppsEnvironmentName
  location: location
  properties: {
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logWorkspace.properties.customerId
        sharedKey: logWorkspace.listKeys().primarySharedKey
      }
    }
  }
}

// 4. Scale-to-Zero FastAPI Container App (0.5 vCPU / 1.0 GiB, minReplicas: 0, maxReplicas: 2)
resource api 'Microsoft.App/containerApps@2024-03-01' = {
  name: apiAppName
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    managedEnvironmentId: appsEnvironment.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
        corsPolicy: !empty(corsAllowedOrigins)
          ? {
              allowedOrigins: corsAllowedOrigins
              allowedMethods: [
                'GET'
                'POST'
                'PUT'
                'PATCH'
                'DELETE'
                'OPTIONS'
              ]
              allowedHeaders: [
                'Authorization'
                'Content-Type'
                'Accept'
                'Idempotency-Key'
                'X-SYNQRA-BYOK'
                'traceparent'
                'tracestate'
              ]
              exposeHeaders: [
                'X-Request-ID'
                'Retry-After'
                'traceparent'
                'tracestate'
              ]
              allowCredentials: false
              maxAge: 600
            }
          : null
      }
      registries: ghcrRegistries
      secrets: runtimeSecrets
    }
    template: {
      containers: [
        {
          name: 'api'
          image: containerImage
          resources: {
            cpu: json('0.5')
            memory: '1.0Gi'
          }
          env: concat(sharedRuntimeEnv, [
            {
              name: 'WORKER_DISPATCH_MODE'
              value: 'aca_job'
            }
            {
              name: 'AZURE_MONITOR_ENABLED'
              value: 'true'
            }
          ])
          probes: [
            {
              type: 'Liveness'
              httpGet: {
                path: '/health'
                port: 8000
                scheme: 'HTTP'
              }
              initialDelaySeconds: 10
              periodSeconds: 30
              timeoutSeconds: 5
              failureThreshold: 3
            }
            {
              type: 'Readiness'
              httpGet: {
                path: '/health'
                port: 8000
                scheme: 'HTTP'
              }
              initialDelaySeconds: 5
              periodSeconds: 10
              timeoutSeconds: 5
              failureThreshold: 3
            }
          ]
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: 2
        rules: [
          {
            name: 'http-concurrency'
            http: {
              metadata: {
                concurrentRequests: '20'
              }
            }
          }
        ]
      }
    }
  }
}

// 5. On-Demand Research Worker Job (--drain-and-exit -> 0 idle replicas / $0 idle spend)
resource workerJob 'Microsoft.App/jobs@2024-03-01' = {
  name: workerJobResourceName
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    environmentId: appsEnvironment.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Manual'
      replicaTimeout: 1800
      replicaRetryLimit: 1
      manualTriggerConfig: {
        parallelism: 1
        replicaCompletionCount: 1
      }
      registries: ghcrRegistries
      secrets: runtimeSecrets
    }
    template: {
      containers: [
        {
          name: 'research-worker'
          image: containerImage
          command: [
            'python'
            '-m'
            'app.research.worker'
            '--drain-and-exit'
          ]
          resources: {
            cpu: json('0.5')
            memory: '1.0Gi'
          }
          env: concat(sharedRuntimeEnv, [
            {
              name: 'WORKER_DISPATCH_MODE'
              value: 'manual_only'
            }
            {
              name: 'AZURE_MONITOR_ENABLED'
              value: 'true'
            }
          ])
        }
      ]
    }
  }
}

// 6. On-Demand Alembic Schema Migration Job
resource migrationJob 'Microsoft.App/jobs@2024-03-01' = {
  name: migrationJobResourceName
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    environmentId: appsEnvironment.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Manual'
      replicaTimeout: 900
      replicaRetryLimit: 0
      manualTriggerConfig: {
        parallelism: 1
        replicaCompletionCount: 1
      }
      registries: ghcrRegistries
      secrets: runtimeSecrets
    }
    template: {
      containers: [
        {
          name: 'migration'
          image: containerImage
          command: [
            'alembic'
            'upgrade'
            'head'
          ]
          resources: {
            cpu: json('0.5')
            memory: '1.0Gi'
          }
          env: concat(sharedRuntimeEnv, [
            {
              name: 'WORKER_DISPATCH_MODE'
              value: 'manual_only'
            }
            {
              name: 'AZURE_MONITOR_ENABLED'
              value: 'false'
            }
          ])
        }
      ]
    }
  }
}

// 7. Least-Privilege Role Assignment:
// Scoping built-in `Container Apps Jobs Operator` (b9a307c4-5aa3-4b52-ba60-2b17c136cd7b) strictly to
// `scope: workerJob` lets `api` call `Microsoft.App/jobs/start/action` ONLY on `workerJob` (never on
// `migrationJob` or any other resource) while deploying cleanly at `resourceGroup` targetScope without
// needing subscription-scoped custom role write permissions.
resource apiStartWorkerJobAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(workerJob.id, api.id, containerAppsJobsOperatorRoleId)
  scope: workerJob
  properties: {
    principalId: api.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      containerAppsJobsOperatorRoleId
    )
  }
}

// 8. Optional $1.00 Monthly Budget with $0.01 (1%) Zero-Spend Early Warning
resource zeroSpendBudget 'Microsoft.Consumption/budgets@2023-11-01' = if (!empty(budgetAlertEmail)) {
  name: '${environmentName}-zero-spend-budget'
  properties: {
    category: 'Cost'
    amount: 1
    timeGrain: 'Monthly'
    timePeriod: {
      startDate: budgetStartDate
      endDate: '2036-01-01T00:00:00Z'
    }
    notifications: {
      Actual_1_Percent_ZeroSpendEarlyWarning: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 1
        thresholdType: 'Actual'
        contactEmails: [
          budgetAlertEmail
        ]
      }
      Actual_50_Percent_Warning: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 50
        thresholdType: 'Actual'
        contactEmails: [
          budgetAlertEmail
        ]
      }
      Actual_100_Percent_CapAlert: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100
        thresholdType: 'Actual'
        contactEmails: [
          budgetAlertEmail
        ]
      }
    }
  }
}

output apiUrl string = 'https://${api.properties.configuration.ingress.fqdn}'
output apiName string = api.name
output workerJobName string = workerJob.name
output migrationJobName string = migrationJob.name
