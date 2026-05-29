param(
  [Parameter(Mandatory=$true)][string]$ParquetPath,
  [string]$OutputDir = ""
)

# 若被阻止，可临时允许当前会话执行脚本：
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 尝试激活 conda 环境（根据你的安装位置调整）
$condaActivate = "$env:USERPROFILE\miniconda3\Scripts\activate"
if (Test-Path $condaActivate) {
  & $condaActivate
} else {
  Write-Host "警告：未找到 activate 脚本 $condaActivate，尝试直接运行 'conda activate'"
}

# 激活目标环境（按需修改环境名）
conda activate orekit

# 定义并调用 WinAPI 防睡眠（若已定义则跳过）。
$sleepUtilDefined = [AppDomain]::CurrentDomain.GetAssemblies() | ForEach-Object { $_.GetType("SleepUtil", $false, $false) } | Where-Object { $_ -ne $null }
if (-not $sleepUtilDefined) {
  try {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class SleepUtil {
  [DllImport("kernel32.dll")]
  public static extern uint SetThreadExecutionState(uint esFlags);
}
"@ -ErrorAction Stop
  } catch {
    Write-Host "Add-Type 失败: $($_.Exception.Message)"
    throw
  }
}

# 使用无符号的十进制常量以避免 PowerShell 将十六进制字面值解释为有符号
$ES_CONTINUOUS = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1
$flags = $ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED
[SleepUtil]::SetThreadExecutionState($flags)

try {
  $cmd = "python .\scr\global_window.py `"$ParquetPath`""
  if ($OutputDir -ne "") { $cmd += " --output-dir `"$OutputDir`"" }
  Write-Host "运行： $cmd"
  iex $cmd
} finally {
  Write-Host "恢复系统睡眠设置..."
  # 仅 ES_CONTINUOUS 清除先前请求
  [SleepUtil]::SetThreadExecutionState([uint32]2147483648)
}
