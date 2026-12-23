# Local demo using the existing model. All listeners bind to loopback only.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force .local | Out-Null
function Test-SurfacePort([int]$Port) {
    $client = [Net.Sockets.TcpClient]::new()
    try { $client.Connect('127.0.0.1',$Port); return $true }
    catch { return $false }
    finally { $client.Dispose() }
}
if (!(Test-Path ml/artifacts/model.joblib)) { throw 'Train and evaluate the model first. See README.md.' }
if (!(Test-Path frontend/dist/index.html)) {
    Push-Location frontend
    try {
        npm run build
        if ($LASTEXITCODE) { throw 'Frontend build failed' }
    } finally { Pop-Location }
}
if (!(Test-SurfacePort 8000)) {
    Start-Process -FilePath "$PWD/.venv/Scripts/python.exe" -ArgumentList '-m uvicorn backend.main:app --host 127.0.0.1 --port 8000' -WindowStyle Hidden -WorkingDirectory $PWD -RedirectStandardError "$PWD/.local/start-api.log"
}
if (!(Test-SurfacePort 5173)) {
    Start-Process -FilePath (Get-Command node).Source -ArgumentList 'node_modules/vite/bin/vite.js preview --configLoader native --host 127.0.0.1 --port 5173 --strictPort' -WindowStyle Hidden -WorkingDirectory "$PWD/frontend" -RedirectStandardError "$PWD/.local/start-web.log"
}
for ($i=0; $i -lt 30; $i++) {
    try {
        $check = Invoke-RestMethod 'http://127.0.0.1:5173/api/health' -TimeoutSec 2
        if ($check.model_loaded) {
            Write-Output 'SurfaceCheck AI is ready at http://127.0.0.1:5173/'
            return
        }
    } catch {}
    Start-Sleep -Seconds 1
}
throw 'Check ports 8000 and 5173 and the logs in .local.'
