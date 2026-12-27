# Set up three isolated Python environments for GAR on Windows PowerShell.
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

function Test-AgentCuda($pyArgs) {
    & @pyArgs -c "import torch; assert torch.cuda.is_available() and torch.version.cuda is not None; v=tuple(map(int, torch.version.cuda.split('.')[:2])); assert v >= (12,8); x=torch.randn(64,64,device='cuda') @ torch.randn(64,64,device='cuda'); assert torch.isfinite(x).all()" 2>$null
    return ($LASTEXITCODE -eq 0)
}

$AgentCmd = $null
$candidates = @(@("python"), @("py", "-3.12"), @("py", "-3.11"))
foreach ($c in $candidates) {
    $testArgs = $c + @("-c", "1")
    try { & @testArgs | Out-Null } catch { continue }
    if ($LASTEXITCODE -eq 0 -and (Test-AgentCuda $c)) { $AgentCmd = $c; break }
}
if ($null -eq $AgentCmd) {
    if (-not (Test-Path ".venv\Scripts\python.exe")) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { py -3.11 -m venv .venv }
        & .venv\Scripts\python.exe -m pip install --upgrade pip
        & .venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
        & .venv\Scripts\python.exe -m pip install -r requirements-agent.txt
    }
    $AgentPy = Join-Path $Root ".venv\Scripts\python.exe"
} else {
    $AgentPy = (& @($AgentCmd + @("-c", "import sys; print(sys.executable)"))).Trim()
}

$GymPy = Join-Path $Root ".venv-gym\Scripts\python.exe"
if (-not (Test-Path $GymPy)) {
    py -3.12 -m venv .venv-gym
    if ($LASTEXITCODE -ne 0) { py -3.11 -m venv .venv-gym }
    & $GymPy -m pip install --upgrade pip
    & $GymPy -m pip install "gymnasium>=1.0" "ale-py>=0.9" minigrid numpy pillow
}
& $GymPy -c "import gymnasium as gym, ale_py, minigrid; gym.register_envs(ale_py); e=gym.make('ALE/Pong-v5', frameskip=1, repeat_action_probability=0.0, render_mode='rgb_array'); o,_=e.reset(seed=0); e.step(0); assert e.render().ndim==3; e.close(); m=gym.make('MiniGrid-FourRooms-v0', render_mode='rgb_array'); m.reset(seed=12345); m.step(0); assert m.render().ndim==3; m.close(); print('Pong+Maze OK')"

$MarioPyPath = $null
$MarioStatus = "PENDING_PYTHON313"
try { $py313 = (& py -3.13 -c "import sys; print(sys.executable)" 2>$null).Trim() } catch { $py313 = "" }
if ($py313 -and (Test-Path $py313)) {
    $mp = Join-Path $Root ".venv-mario\Scripts\python.exe"
    if (-not (Test-Path $mp)) {
        & $py313 -m venv .venv-mario
        & $mp -m pip install --only-binary :all: "gym-super-mario-bros==9.1.0" "nes-py==9.0.1" numpy pillow
    }
    & $mp -c "import gymnasium as gym, gym_super_mario_bros, nes_py; from nes_py.wrappers import JoypadSpace; b=gym.make('SuperMarioBros-1-1-v0', render_mode='rgb_array'); e=JoypadSpace(b, [[], ['right']]); o,_=e.reset(); e.step(1); f=e.render(); assert o.ndim==3 and f.ndim==3; e.close(); print('Mario smoke OK', o.shape, f.shape)"
    if ($LASTEXITCODE -eq 0) { $MarioPyPath = $mp; $MarioStatus = "READY" } else { $MarioPyPath = $mp; $MarioStatus = "RENDER_OR_INSTALL_FAILED" }
}

$marionJson = if ($MarioPyPath) { '"' + ($MarioPyPath -replace '\\', '\\') + '"' } else { "null" }
$json = @"
{
  "agent_python": "$($AgentPy -replace '\\', '\\')",
  "gym_python": "$($GymPy -replace '\\', '\\')",
  "mario_python": $marionJson,
  "mario_status": "$MarioStatus"
}
"@
Set-Content -Path "env_paths.json" -Value $json -Encoding UTF8

& $AgentPy -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available()); print('capability', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None); x=torch.randn(256,256,device='cuda'); y=x@x; torch.cuda.synchronize(); print('matmul ok', float(y.sum()))"
Get-Content env_paths.json
