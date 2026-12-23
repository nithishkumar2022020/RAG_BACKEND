targetScope = 'resourceGroup'

@description('Lowercase letters, numbers, and hyphens; used as the resource-name prefix.')
@minLength(3)
@maxLength(16)
param environmentName string

@description('Entra tenant ID used by the API to validate user access tokens.')
param entraTenantId string

@description('Audience/application ID URI for the API registration in Entra.')
param entraApiAudience string

@description('Exact browser origins allowed to call the API.')
param corsAllowedOrigins array = []

@description('PostgreSQL administrator login. Use a dedicated deployment account.')
param postgresAdminUsername string

@secure()
param postgresAdminPassword string

@description('Least-privilege PostgreSQL role used by the API and research worker.')
param postgresAppUsername string = 'rag_app'

@secure()
param postgresAppPassword string

@description('Separate role used only by the migration job to apply Alembic changes.')
param postgresMigratorUsername string = 'rag_migrator'

@secure()
param postgresMigratorPassword string

@description('Container image used for initial resource creation. The manual deployment workflow replaces it.')
param containerImage string = 'mcr.microsoft.com/azuredocs/containerapps-helloworld:latest'

@description('Azure OpenAI chat deployment name.')
param generationDeployment string = 'gpt-4o-mini'

@description('Azure OpenAI embedding deployment name.')
param embeddingDeployment string = 'text-embedding-3-small'

@description('Azure OpenAI model region. Availability and quota are subscription-specific.')
param openAiLocation string = resourceGroup().location

@description('Azure AI Search SKU; confirm quota and regional availability before deployment.')
@allowed([
  'basic'
  'standard'
])
param searchSku string = 'basic'

@description('PostgreSQL compute SKU; tune for the expected workload before production.')
param postgresSkuName string = 'Standard_B1ms'

var suffix = uniqueString(resourceGroup().id, environmentName)
var baseName = toLower(replace('${environmentName}${suffix}', '-', ''))
var registryName = take(baseName, 50)
var storageName = take(baseName, 24)
var searchName = take('${environmentName}-search-${suffix}', 60)
var openAiName = take('${environmentName}-openai-${suffix}', 64)
var vaultName = take('${environmentName}-kv-${suffix}', 24)
var adminVaultName = take('${environmentName}-admin-${suffix}', 24)
var postgresName = take('${environmentName}-pg-${suffix}', 63)
var containerAppsEnvironmentName = take('${environmentName}-aca', 60)
var apiName = take('${environmentName}-api', 32)
var workerName = take('${environmentName}-worker', 32)
var migrationJobName = take('${environmentName}-migration', 32)
var blobContributorRole = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
var acrPullRole = '7f951dda-4ed3-4680-a7ca-43fe172d538d'
var keyVaultSecretsUserRole = '4633458b-17de-408a-b874-0445c86b69e6'
var cognitiveOpenAiUserRole = '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd'
var searchDataContributorRole = '8ebe5a00-799e-43f5-93ac-243d3dce84a7'
var searchServiceContributorRole = '7ca78c08-252a-4471-8644-bb5ff32d4ba0'
var runtimePrincipals = [
  api.identity.principalId
  worker.identity.principalId
  migrationJob.identity.principalId
]
var applicationPrincipals = [
  api.identity.principalId
  worker.identity.principalId
]
var runtimeEnvironment = [
  {
    name: 'APP_ENV'
    value: 'production'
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
    name: 'CORS_ALLOWED_ORIGINS'
    value: string(corsAllowedOrigins)
  }
  {
    name: 'MODEL_PROVIDER'
    value: 'azure_openai'
  }
  {
    name: 'AZURE_OPENAI_ENDPOINT'
    value: openAi.properties.endpoint
  }
  {
    name: 'AZURE_OPENAI_GENERATION_DEPLOYMENT'
    value: generationDeployment
  }
  {
    name: 'AZURE_OPENAI_EMBEDDING_DEPLOYMENT'
    value: embeddingDeployment
  }
  {
    name: 'AZURE_OPENAI_USE_MANAGED_IDENTITY'
    value: 'true'
  }
  {
    name: 'EMBEDDING_DIMENSION'
    value: '768'
  }
  {
    name: 'VECTOR_STORE_BACKEND'
    value: 'azure_ai_search'
  }
  {
    name: 'AZURE_AI_SEARCH_ENDPOINT'
    value: 'https://${searchName}.search.windows.net'
  }
  {
    name: 'AZURE_AI_SEARCH_USE_MANAGED_IDENTITY'
    value: 'true'
  }
  {
    name: 'AZURE_AI_SEARCH_CREATE_INDEXES'
    value: 'true'
  }
  {
    name: 'DOCUMENT_STORAGE_BACKEND'
    value: 'azure_blob'
  }
  {
    name: 'AZURE_STORAGE_ACCOUNT_URL'
    value: 'https://${storageName}.blob.core.windows.net'
  }
  {
    name: 'AZURE_STORAGE_CONTAINER'
    value: 'documents'
  }
  {
    name: 'AZURE_STORAGE_PREFIX'
    value: 'documents'
  }
  {
    name: 'AZURE_STORAGE_USE_MANAGED_IDENTITY'
    value: 'true'
  }
]

resource network 'Microsoft.Network/virtualNetworks@2023-11-01' = {
  name: '${environmentName}-vnet'
  location: resourceGroup().location
  properties: {
    addressSpace: {
      addressPrefixes: [
        '10.42.0.0/16'
      ]
    }
  }
}

resource acaSubnet 'Microsoft.Network/virtualNetworks/subnets@2023-11-01' = {
  parent: network
  name: 'aca-infrastructure'
  properties: {
    addressPrefix: '10.42.0.0/23'
    delegations: [
      {
        name: 'container-apps'
        properties: {
          serviceName: 'Microsoft.App/environments'
        }
      }
    ]
  }
}

resource postgresSubnet 'Microsoft.Network/virtualNetworks/subnets@2023-11-01' = {
  parent: network
  name: 'postgres'
  properties: {
    addressPrefix: '10.42.2.0/28'
    delegations: [
      {
        name: 'postgres-flexible-server'
        properties: {
          serviceName: 'Microsoft.DBforPostgreSQL/flexibleServers'
        }
      }
    ]
  }
}

resource postgresDns 'Microsoft.Network/privateDnsZones@2020-06-01' = {
  name: 'private.postgres.database.azure.com'
  location: 'global'
}

resource postgresDnsLink 'Microsoft.Network/privateDnsZones/virtualNetworkLinks@2020-06-01' = {
  parent: postgresDns
  name: '${environmentName}-vnet-link'
  location: 'global'
  properties: {
    registrationEnabled: false
    virtualNetwork: {
      id: network.id
    }
  }
}

resource postgres 'Microsoft.DBforPostgreSQL/flexibleServers@2023-12-01-preview' = {
  name: postgresName
  location: resourceGroup().location
  sku: {
    name: postgresSkuName
    tier: 'Burstable'
  }
  properties: {
    administratorLogin: postgresAdminUsername
    administratorLoginPassword: postgresAdminPassword
    version: '16'
    storage: {
      storageSizeGB: 32
      autoGrow: 'Enabled'
    }
    backup: {
      backupRetentionDays: 7
      geoRedundantBackup: 'Disabled'
    }
    network: {
      delegatedSubnetResourceId: postgresSubnet.id
      privateDnsZoneArmResourceId: postgresDns.id
      publicNetworkAccess: 'Disabled'
    }
    highAvailability: {
      mode: 'Disabled'
    }
  }
  dependsOn: [
    postgresDnsLink
  ]
}

resource researchDatabase 'Microsoft.DBforPostgreSQL/flexibleServers/databases@2022-12-01' = {
  parent: postgres
  name: 'research'
  properties: {
    charset: 'UTF8'
    collation: 'en_US.utf8'
  }
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: storageName
  location: resourceGroup().location
  sku: {
    name: 'Standard_GRS'
  }
  kind: 'StorageV2'
  properties: {
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }
}

resource documentsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: 'documents'
  properties: {
    publicAccess: 'None'
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: searchName
  location: resourceGroup().location
  sku: {
    name: searchSku
  }
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    replicaCount: 1
    partitionCount: 1
    hostingMode: 'default'
    publicNetworkAccess: 'Enabled'
    disableLocalAuth: true
  }
}

resource openAi 'Microsoft.CognitiveServices/accounts@2023-05-01' = {
  name: openAiName
  location: openAiLocation
  kind: 'OpenAI'
  sku: {
    name: 'S0'
  }
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    customSubDomainName: openAiName
    publicNetworkAccess: 'Enabled'
    disableLocalAuth: true
  }
}

resource chatDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-05-01' = {
  parent: openAi
  name: generationDeployment
  sku: {
    name: 'GlobalStandard'
    capacity: 10
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: 'gpt-4o-mini'
      version: '2024-07-18'
    }
    versionUpgradeOption: 'OnceNewDefaultVersionAvailable'
  }
}

resource embeddingModelDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-05-01' = {
  parent: openAi
  name: embeddingDeployment
  sku: {
    name: 'Standard'
    capacity: 10
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: 'text-embedding-3-small'
      version: '1'
    }
    versionUpgradeOption: 'OnceNewDefaultVersionAvailable'
  }
}

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: registryName
  location: resourceGroup().location
  sku: {
    name: 'Basic'
  }
  properties: {
    adminUserEnabled: false
  }
}

resource logWorkspace 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: '${environmentName}-logs'
  location: resourceGroup().location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
  }
}

resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: '${environmentName}-insights'
  location: resourceGroup().location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    IngestionMode: 'LogAnalytics'
    WorkspaceResourceId: logWorkspace.id
  }
}

resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: vaultName
  location: resourceGroup().location
  properties: {
    tenantId: subscription().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 90
    publicNetworkAccess: 'Enabled'
  }
}

resource adminKeyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: adminVaultName
  location: resourceGroup().location
  properties: {
    tenantId: subscription().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 90
    publicNetworkAccess: 'Enabled'
  }
}

resource researchDatabaseSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'research-database-url'
  properties: {
    value: 'postgresql+psycopg://${postgresAppUsername}:${uriComponent(postgresAppPassword)}@${postgres.properties.fullyQualifiedDomainName}:5432/research?sslmode=require'
  }
  dependsOn: [
    researchDatabase
  ]
}

resource researchDatabaseBootstrapSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: adminKeyVault
  name: 'research-database-url'
  properties: {
    value: 'postgresql+psycopg://${postgresAppUsername}:${uriComponent(postgresAppPassword)}@${postgres.properties.fullyQualifiedDomainName}:5432/research?sslmode=require'
  }
  dependsOn: [
    researchDatabase
  ]
}

resource migrationDatabaseSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: adminKeyVault
  name: 'migration-database-url'
  properties: {
    value: 'postgresql+psycopg://${postgresMigratorUsername}:${uriComponent(postgresMigratorPassword)}@${postgres.properties.fullyQualifiedDomainName}:5432/research?sslmode=require'
  }
  dependsOn: [
    researchDatabase
  ]
}

resource postgresAdminSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: adminKeyVault
  name: 'postgres-admin-url'
  properties: {
    value: 'postgresql://${postgresAdminUsername}:${uriComponent(postgresAdminPassword)}@${postgres.properties.fullyQualifiedDomainName}:5432/research?sslmode=require'
  }
  dependsOn: [
    researchDatabase
  ]
}

resource monitorConnectionSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'azure-monitor-connection-string'
  properties: {
    value: appInsights.properties.ConnectionString
  }
}

resource appsEnvironment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: containerAppsEnvironmentName
  location: resourceGroup().location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logWorkspace.properties.customerId
        sharedKey: logWorkspace.listKeys().primarySharedKey
      }
    }
    vnetConfiguration: {
      infrastructureSubnetId: acaSubnet.id
    }
  }
}

resource api 'Microsoft.App/containerApps@2024-03-01' = {
  name: apiName
  location: resourceGroup().location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    managedEnvironmentId: appsEnvironment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: false
        targetPort: 8000
        transport: 'http'
      }
      registries: [
        {
          server: registry.properties.loginServer
          identity: 'system'
        }
      ]
      secrets: [
        {
          name: 'research-database-url'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/research-database-url'
          identity: 'system'
        }
        {
          name: 'azure-monitor-connection-string'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/azure-monitor-connection-string'
          identity: 'system'
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'api'
          image: containerImage
          resources: {
            cpu: 1
            memory: '2Gi'
          }
          env: concat(runtimeEnvironment, [
            {
              name: 'AZURE_MONITOR_ENABLED'
              value: 'true'
            }
            {
              name: 'RESEARCH_DATABASE_URL'
              secretRef: 'research-database-url'
            }
            {
              name: 'AZURE_MONITOR_CONNECTION_STRING'
              secretRef: 'azure-monitor-connection-string'
            }
          ])
        }
      ]
      scale: {
        minReplicas: 1
        maxReplicas: 3
      }
    }
  }
}

resource worker 'Microsoft.App/containerApps@2024-03-01' = {
  name: workerName
  location: resourceGroup().location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    managedEnvironmentId: appsEnvironment.id
    configuration: {
      activeRevisionsMode: 'Single'
      registries: [
        {
          server: registry.properties.loginServer
          identity: 'system'
        }
      ]
      secrets: [
        {
          name: 'research-database-url'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/research-database-url'
          identity: 'system'
        }
        {
          name: 'azure-monitor-connection-string'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/azure-monitor-connection-string'
          identity: 'system'
        }
      ]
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
          ]
          resources: {
            cpu: 1
            memory: '2Gi'
          }
          env: concat(runtimeEnvironment, [
            {
              name: 'AZURE_MONITOR_ENABLED'
              value: 'true'
            }
            {
              name: 'RESEARCH_DATABASE_URL'
              secretRef: 'research-database-url'
            }
            {
              name: 'AZURE_MONITOR_CONNECTION_STRING'
              secretRef: 'azure-monitor-connection-string'
            }
          ])
        }
      ]
      scale: {
        minReplicas: 1
        maxReplicas: 1
      }
    }
  }
}

resource migrationJob 'Microsoft.App/jobs@2024-03-01' = {
  name: migrationJobName
  location: resourceGroup().location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    environmentId: appsEnvironment.id
    configuration: {
      triggerType: 'Manual'
      replicaTimeout: 1800
      replicaRetryLimit: 0
      manualTriggerConfig: {
        parallelism: 1
        replicaCompletionCount: 1
      }
      registries: [
        {
          server: registry.properties.loginServer
          identity: 'system'
        }
      ]
      secrets: [
        {
          name: 'research-database-url'
          keyVaultUrl: '${adminKeyVault.properties.vaultUri}secrets/research-database-url'
          identity: 'system'
        }
        {
          name: 'postgres-admin-url'
          keyVaultUrl: '${adminKeyVault.properties.vaultUri}secrets/postgres-admin-url'
          identity: 'system'
        }
        {
          name: 'migration-database-url'
          keyVaultUrl: '${adminKeyVault.properties.vaultUri}secrets/migration-database-url'
          identity: 'system'
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'migration'
          image: containerImage
          command: [
            'python'
            '-m'
            'app.operations.bootstrap_postgres'
          ]
          resources: {
            cpu: 0.5
            memory: '1Gi'
          }
          env: concat(runtimeEnvironment, [
            {
              name: 'AZURE_MONITOR_ENABLED'
              value: 'false'
            }
            {
              name: 'RESEARCH_DATABASE_URL'
              secretRef: 'research-database-url'
            }
            {
              name: 'POSTGRES_ADMIN_URL'
              secretRef: 'postgres-admin-url'
            }
            {
              name: 'MIGRATION_DATABASE_URL'
              secretRef: 'migration-database-url'
            }
          ])
        }
      ]
    }
  }
}

resource acrPullAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for principalId in runtimePrincipals: {
  name: guid(registry.id, principalId, acrPullRole)
  scope: registry
  properties: {
    principalId: principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPullRole)
  }
}]

resource blobAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for principalId in applicationPrincipals: {
  name: guid(storage.id, principalId, blobContributorRole)
  scope: storage
  properties: {
    principalId: principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', blobContributorRole)
  }
}]

resource keyVaultAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for principalId in applicationPrincipals: {
  name: guid(keyVault.id, principalId, keyVaultSecretsUserRole)
  scope: keyVault
  properties: {
    principalId: principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', keyVaultSecretsUserRole)
  }
}]

resource adminKeyVaultAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(adminKeyVault.id, migrationJob.identity.principalId, keyVaultSecretsUserRole)
  scope: adminKeyVault
  properties: {
    principalId: migrationJob.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', keyVaultSecretsUserRole)
  }
}

resource openAiAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for principalId in applicationPrincipals: {
  name: guid(openAi.id, principalId, cognitiveOpenAiUserRole)
  scope: openAi
  properties: {
    principalId: principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', cognitiveOpenAiUserRole)
  }
}]

resource searchDataAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for principalId in applicationPrincipals: {
  name: guid(search.id, principalId, searchDataContributorRole)
  scope: search
  properties: {
    principalId: principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', searchDataContributorRole)
  }
}]

resource searchServiceAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for principalId in applicationPrincipals: {
  name: guid(search.id, principalId, searchServiceContributorRole)
  scope: search
  properties: {
    principalId: principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', searchServiceContributorRole)
  }
}]

output acrName string = registry.name
output apiName string = api.name
output workerName string = worker.name
output migrationJobName string = migrationJob.name
output keyVaultName string = keyVault.name
output adminKeyVaultName string = adminKeyVault.name
output postgresServerName string = postgres.name
output searchServiceName string = search.name
output openAiResourceName string = openAi.name
