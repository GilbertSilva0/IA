# Etapa 23 - manutencao no Windows enquanto a campanha roda no WSL.
# 1) mantem uma sessao wsl.exe anexada (a instancia WSL nao e encerrada por ociosidade);
# 2) pede ao Windows para nao suspender por ociosidade (SetThreadExecutionState).
# Nao impede: fechar a tampa, botao de energia, reinicio do Windows Update, falta de luz.
param(
  [Parameter(Mandatory = $true)][string]$Distro,
  [Parameter(Mandatory = $true)][string]$LinuxRoot,
  [Parameter(Mandatory = $true)][string]$StateDir
)
$Host.UI.RawUI.WindowTitle = "stage23 keepalive - nao feche durante a campanha"
Add-Type -Namespace Stage23 -Name Power -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
"@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[Stage23.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
try {
  Write-Host "Campanha da Etapa 23 em andamento. Esta janela termina sozinha quando a campanha acabar."
  & wsl.exe -d $Distro --cd $LinuxRoot -- bash scripts/stage23_campaign.sh _wait-supervisor --state-dir $StateDir
} finally {
  [Stage23.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
}
