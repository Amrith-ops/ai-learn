[CmdletBinding()]
param(
    [ValidateRange(1, 600)]
    [int]$StartupTimeoutSeconds = 60
)

$ErrorActionPreference = "Stop"
$repositoryRoot = $PSScriptRoot
$pythonPath = Join-Path $repositoryRoot ".venv\Scripts\python.exe"
$ollamaEmbeddingModel = "nomic-embed-text"
$startedProcesses = New-Object "System.Collections.Generic.List[System.Diagnostics.Process]"
$locationPushed = $false

if (-not (Test-Path $pythonPath)) {
    throw "Project Python was not found at '$pythonPath'. Create the .venv first."
}

function Test-TcpPort {
    param([Parameter(Mandatory = $true)][int]$Port)

    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $connect = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        $waitHandle = $connect.AsyncWaitHandle
        try {
            if (-not $waitHandle.WaitOne(500)) {
                return $false
            }
        }
        finally {
            $waitHandle.Close()
        }
        $client.EndConnect($connect)
        return $true
    }
    catch [System.Net.Sockets.SocketException] {
        return $false
    }
    finally {
        $client.Close()
    }
}

function Wait-ForTcpPort {
    param(
        [Parameter(Mandatory = $true)][int]$Port,
        [Parameter(Mandatory = $true)][string]$ServiceName
    )

    $deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-TcpPort -Port $Port) {
            return
        }
        Start-Sleep -Milliseconds 300
    }
    throw "Timed out waiting for $ServiceName on 127.0.0.1:$Port."
}

function Start-McpServer {
    param(
        [Parameter(Mandatory = $true)][string]$Module,
        [Parameter(Mandatory = $true)][string]$ServiceName,
        [Parameter(Mandatory = $true)][int]$Port
    )

    if (Test-TcpPort -Port $Port) {
        Write-Host "$ServiceName is already listening on port $Port."
        return
    }

    Write-Host "Starting $ServiceName..."
    $process = Start-Process `
        -FilePath $pythonPath `
        -ArgumentList @("-m", $Module) `
        -WorkingDirectory $repositoryRoot `
        -PassThru
    $startedProcesses.Add($process)
    Wait-ForTcpPort -Port $Port -ServiceName $ServiceName
}

function Get-OllamaTags {
    try {
        return Invoke-RestMethod `
            -Uri "http://localhost:11434/api/tags" `
            -TimeoutSec 5
    }
    catch {
        $exception = $_.Exception
        while ($null -ne $exception) {
            $exceptionType = $exception.GetType().FullName
            if (
                $exceptionType -eq "System.Net.WebException" -or
                $exceptionType -eq "System.Net.Http.HttpRequestException"
            ) {
                return $null
            }
            $exception = $exception.InnerException
        }
        throw
    }
}

function Wait-ForOllama {
    param([System.Diagnostics.Process]$Process)

    $deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        $tags = Get-OllamaTags
        if ($null -ne $tags) {
            return $tags
        }
        if ($null -ne $Process -and $Process.HasExited) {
            throw "Ollama exited before its API became ready (exit code $($Process.ExitCode))."
        }
        Start-Sleep -Milliseconds 500
    }
    throw "Timed out waiting for the Ollama API at http://localhost:11434."
}

function Test-OllamaModel {
    param(
        [Parameter(Mandatory = $true)]$Tags,
        [Parameter(Mandatory = $true)][string]$Model
    )

    $latestTag = "{0}:latest" -f $Model
    foreach ($installedModel in $Tags.models) {
        if ($installedModel.name -eq $Model -or $installedModel.name -eq $latestTag) {
            return $true
        }
    }
    return $false
}

$ollamaCommand = Get-Command ollama -CommandType Application -ErrorAction SilentlyContinue
$ollamaPath = $null
if ($null -ne $ollamaCommand) {
    $ollamaPath = $ollamaCommand.Source
}
else {
    $defaultOllamaPath = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $defaultOllamaPath) {
        $ollamaPath = $defaultOllamaPath
    }
}

$applicationExitCode = 0
try {
    $ollamaTags = Get-OllamaTags
    if ($null -eq $ollamaTags -and (Test-TcpPort -Port 11434)) {
        Write-Host "Ollama is listening; waiting for its API..."
        $ollamaTags = Wait-ForOllama
    }

    if ($null -eq $ollamaTags) {
        if ($null -eq $ollamaPath) {
            throw "Ollama is not running and its CLI was not found. Install Ollama or add ollama.exe to PATH."
        }

        Write-Host "Starting Ollama..."
        $ollamaProcess = Start-Process `
            -FilePath $ollamaPath `
            -ArgumentList @("serve") `
            -WorkingDirectory $repositoryRoot `
            -PassThru
        $startedProcesses.Add($ollamaProcess)
        $ollamaTags = Wait-ForOllama -Process $ollamaProcess
    }
    else {
        Write-Host "Ollama is already running."
    }

    if (-not (Test-OllamaModel -Tags $ollamaTags -Model $ollamaEmbeddingModel)) {
        if ($null -eq $ollamaPath) {
            throw "Ollama is running, but '$ollamaEmbeddingModel' is not installed and ollama.exe was not found to pull it."
        }

        Write-Host "Pulling Ollama embedding model '$ollamaEmbeddingModel'..."
        & $ollamaPath pull $ollamaEmbeddingModel
        if ($LASTEXITCODE -ne 0) {
            throw "Ollama failed to pull '$ollamaEmbeddingModel' (exit code $LASTEXITCODE)."
        }
        $ollamaTags = Wait-ForOllama
        if (-not (Test-OllamaModel -Tags $ollamaTags -Model $ollamaEmbeddingModel)) {
            throw "Ollama pull completed, but '$ollamaEmbeddingModel' is not listed by the Ollama API."
        }
    }

    Start-McpServer `
        -Module "udemy_learn.mcp_server.server" `
        -ServiceName "Learning-tools MCP server" `
        -Port 8000
    Start-McpServer `
        -Module "udemy_learn.mcp_server.text_server" `
        -ServiceName "Text-utilities MCP server" `
        -Port 8001

    Push-Location -LiteralPath $repositoryRoot
    $locationPushed = $true
    Write-Host "Starting the assistant. Type 'quit' to exit."
    & $pythonPath -m udemy_learn
    $applicationExitCode = $LASTEXITCODE
}
finally {
    foreach ($process in $startedProcesses) {
        if (-not $process.HasExited) {
            Stop-Process -Id $process.Id -ErrorAction SilentlyContinue
        }
    }
    if ($locationPushed) {
        Pop-Location
    }
}

exit $applicationExitCode
