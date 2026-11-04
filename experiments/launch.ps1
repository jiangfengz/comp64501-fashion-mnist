<#
Start an experiment pipeline as a Windows scheduled task, independent of any terminal or Claude session,
and make sure the watchdog task (every 10 minutes) is registered.

    powershell -ExecutionPolicy Bypass -File experiments\launch.ps1 -Plan experiments/plans/stage2_baselines.py -Parallel 3

Check progress:   .venv\Scripts\python -m experiments.status
Resume after a stop or crash: run the same command again (completed runs are skipped).
Stop:             .venv\Scripts\python -m experiments.stop --plan <plan>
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
$python = Join-Path $repo '.venv\Scripts\python.exe'
$planName = [IO.Path]::GetFileNameWithoutExtension($Plan)
$taskName = "COMP64501-$planName"
$user = "$env:USERDOMAIN\$env:USERNAME"

if (-not (Test-Path (Join-Path $repo $Plan))) { throw "Plan file not found: $Plan" }
$battery = Get-CimInstance -ClassName Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -ne 2) {
    Write-Warning "The laptop is on battery (BatteryStatus=$($battery.BatteryStatus)). Plug it in for long runs."
}

Push-Location $repo
try {
    & $python -m experiments.resume --plan $planName
    if ($LASTEXITCODE -ne 0) { throw "Resume preparation failed (exit $LASTEXITCODE). Task not started." }
} finally {
    Pop-Location
}

# The orchestrator task: no trigger, started on demand (by this script, or by the watchdog to resume)
$action = New-ScheduledTaskAction -Execute $pythonw -WorkingDirectory $repo `
    -Argument "-m experiments.orchestrate --plan `"$Plan`" --parallel $Parallel --task-name $taskName"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5) `
    -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $action -Settings $settings -Principal $principal -Force | Out-Null

if (-not $NoWatchdog) {
    $wdAction = New-ScheduledTaskAction -Execute $pythonw -WorkingDirectory $repo -Argument '-m experiments.watchdog'
    $wdTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
        -RepetitionInterval (New-TimeSpan -Minutes 10)
    if (-not [string]::IsNullOrEmpty([string]$wdTrigger.Repetition.Duration)) {
        $wdTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
            -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Days 3650)
    }
    $logonTrigger = New-ScheduledTaskTrigger -AtLogOn -User $user
    $wdSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -RestartCount 3 `
        -RestartInterval (New-TimeSpan -Minutes 5) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName 'COMP64501-watchdog' -Action $wdAction -Trigger @($wdTrigger, $logonTrigger) `
        -Settings $wdSettings -Principal $principal -Force | Out-Null
    $registered = Get-ScheduledTask -TaskName 'COMP64501-watchdog'
    $repeat = $registered.Triggers | Where-Object { $_.Repetition.Interval }
    if (-not $repeat) { throw 'Registered watchdog has no repetition trigger.' }
    if (-not [string]::IsNullOrEmpty([string]$repeat.Repetition.Duration)) {
        # Some Windows builds materialise a finite default; explicitly make it ten years in that case.
        $wdTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
            -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Days 3650)
        Set-ScheduledTask -TaskName 'COMP64501-watchdog' -Trigger @($wdTrigger, $logonTrigger) | Out-Null
    }
}

foreach ($name in @($taskName, 'COMP64501-watchdog')) {
    $registered = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    if (-not $registered) {
        Write-Output "$name not registered (-NoWatchdog)."
        continue
    }
    Write-Output ("Task {0}: state={1}; RestartCount={2}; ExecutionTimeLimit={3}; user={4}; LogonType={5}" -f `
        $name, $registered.State, $registered.Settings.RestartCount, $registered.Settings.ExecutionTimeLimit, `
        $registered.Principal.UserId, $registered.Principal.LogonType)
    foreach ($trigger in $registered.Triggers) {
        Write-Output ("  Trigger {0}: repetition interval={1}; duration={2}" -f `
            $trigger.CimClass.CimClassName, $trigger.Repetition.Interval, $trigger.Repetition.Duration)
    }
}

Start-ScheduledTask -TaskName $taskName
Write-Output "Started scheduled task $taskName (plan $Plan, parallel $Parallel)."
Write-Output "Status file: logs\pipelines\$planName\status.json"
Write-Output 'Cannot guard against lid-close or manual sleep, or Windows Update restart or shutdown.'
Write-Output 'Tasks use LogonType Interactive: the task account must remain logged on.'
