<#
Start an experiment pipeline as a Windows scheduled task, independent of any terminal or Claude session,
and make sure the watchdog task (every 10 minutes) is registered.

    powershell -ExecutionPolicy Bypass -File experiments\launch.ps1 -Plan experiments/plans/stage2_baselines.py -Parallel 3

Check progress:   .venv\Scripts\python -m experiments.status
Resume after a stop or crash: run the same command again (completed runs are skipped).
Stop:             Stop-ScheduledTask -TaskName COMP64501-<plan>   (then kill leftover run processes if any)
Remove tasks:     Unregister-ScheduledTask -TaskName COMP64501-<plan> -Confirm:$false
                  Unregister-ScheduledTask -TaskName COMP64501-watchdog -Confirm:$false
#>
param(
    [Parameter(Mandatory = $true)][string]$Plan,
    [int]$Parallel = 3,
    [switch]$NoWatchdog
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path $repo '.venv\Scripts\pythonw.exe'
$planName = [IO.Path]::GetFileNameWithoutExtension($Plan)
$taskName = "COMP64501-$planName"
$user = "$env:USERDOMAIN\$env:USERNAME"

if (-not (Test-Path (Join-Path $repo $Plan))) { throw "Plan file not found: $Plan" }
$battery = Get-CimInstance -ClassName Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -ne 2) {
    Write-Warning "The laptop is on battery (BatteryStatus=$($battery.BatteryStatus)). Plug it in for long runs."
}

# The orchestrator task: no trigger, started on demand (by this script, or by the watchdog to resume)
$action = New-ScheduledTaskAction -Execute $pythonw -WorkingDirectory $repo `
    -Argument "-m experiments.orchestrate --plan $Plan --parallel $Parallel --task-name $taskName"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Days 7) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $action -Settings $settings -Principal $principal -Force | Out-Null

if (-not $NoWatchdog) {
    $wdAction = New-ScheduledTaskAction -Execute $pythonw -WorkingDirectory $repo -Argument '-m experiments.watchdog'
    $wdTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
        -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Days 30)
    $wdSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName 'COMP64501-watchdog' -Action $wdAction -Trigger $wdTrigger `
        -Settings $wdSettings -Principal $principal -Force | Out-Null
}

Start-ScheduledTask -TaskName $taskName
Write-Output "Started scheduled task $taskName (plan $Plan, parallel $Parallel)."
Write-Output "Status file: logs\pipelines\$planName\status.json"
