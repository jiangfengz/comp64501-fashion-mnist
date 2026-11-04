"""Best-effort Windows reminder toast, with an append-only notification log as the fallback."""
import argparse
import base64
import json
import os
import subprocess
from xml.sax.saxutils import escape

from experiments.common import CREATE_NO_WINDOW, PIPELINES_DIR, now_iso

POWERSHELL = 'powershell.exe'  # Windows PowerShell 5.1 supplies WinRT; pwsh does not.
APP_ID = r'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'


def send(title, body, plan=None, state=None):
    """Never raise; return {ok, detail, setting} and always attempt to append the fallback log."""
    result = {'ok': False, 'detail': '', 'setting': None}
    try:
        xml = ('<toast scenario="reminder"><visual><binding template="ToastGeneric">'
               f'<text>{escape(str(title))}</text><text>{escape(str(body))}</text></binding></visual>'
               '<actions><action activationType="system" arguments="dismiss" content="关闭"/></actions></toast>')
        # $notifier.Setting throws "element not found" on this Windows build although the toast shows, so the check is
        # that the toast reached the notification centre (its history for this app id grew by one).
        script = """
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null
$id = '%s'
$manager = [Windows.UI.Notifications.ToastNotificationManager]
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml('%s')
$notifier = $manager::CreateToastNotifier($id)
$setting = try { [string]$notifier.get_Setting() } catch { 'Unknown' }
Write-Output "setting=$setting"
$before = @($manager::History.GetHistory($id)).Count
$notifier.Show([Windows.UI.Notifications.ToastNotification]::new($xml))
Start-Sleep -Milliseconds 1500
$after = @($manager::History.GetHistory($id)).Count
Write-Output "history=$before,$after"
""" % (APP_ID.replace("'", "''"), xml.replace("'", "''"))
        encoded = base64.b64encode(script.encode('utf-16le')).decode('ascii')
        proc = subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                              capture_output=True, timeout=30, creationflags=CREATE_NO_WINDOW)
        stdout = proc.stdout.decode('utf-8', errors='replace').strip()
        stderr = proc.stderr.decode('utf-8', errors='replace').strip()
        fields = dict(line.strip().split('=', 1) for line in stdout.splitlines() if '=' in line)
        result['setting'] = fields.get('setting')
        before, _, after = fields.get('history', '').partition(',')
        grew = before.isdigit() and after.isdigit() and int(after) > int(before)
        result['ok'] = proc.returncode == 0 and grew and not (result['setting'] or '').startswith('Disabled')
        result['detail'] = (f"toast in the notification centre (history {fields.get('history')})" if result['ok'] else
                            f'exit {proc.returncode}; {stdout}; {stderr}')[:2000]
    except Exception as e:
        result['detail'] = f'{type(e).__name__}: {e}'
    try:
        os.makedirs(PIPELINES_DIR, exist_ok=True)
        record = {'time': now_iso(), 'plan': plan, 'state': state, 'title': title, 'body': body, **result}
        with open(os.path.join(PIPELINES_DIR, 'notifications.log'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    except Exception as e:
        result['ok'] = False
        result['detail'] += f'; fallback log failed: {type(e).__name__}: {e}'
    return result


def pipeline_end(plan, state, audit=None, reason=''):
    """Chinese end-of-pipeline message shared by the orchestrator and watchdog."""
    label = {'finished': '已完成', 'paused': '已暂停', 'failed': '失败'}.get(state, state)
    audit = audit or {}
    if state == 'finished' and audit.get('missing'):
        label = '已结束，有缺失'
    body = (f"完成 {audit.get('completed', 0)}/{audit.get('planned', 0)}，"
            f"缺失 {len(audit.get('missing', []))}。报告：logs/pipelines/{plan}/report.md")
    if reason:
        body += f'。原因：{reason[:200]}'
    if len(body) > 200:
        body = body[:197] + '...'
    return send(f'COMP64501 流水线 {plan}：{label}', body, plan=plan, state=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', required=True)
    parser.parse_args()
    print(json.dumps(send('COMP64501 通知测试', '通知测试成功。请点击关闭按钮。', state='测试'), ensure_ascii=False))


if __name__ == '__main__':
    main()
