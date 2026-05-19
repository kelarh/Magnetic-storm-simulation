# ==================================================
# CHAMP 卫星 SP3 数据批量下载脚本 (PowerShell)
# ==================================================

# --- 参数设置 (按需修改) ---
$baseUrl = "https://isdc-data.gfz.de/orbit/L06/RSO/"
$year = 2003
$startDOY = 274     # 10月1日
$endDOY = 334       # 12月1日
# -------------------------

Write-Host "=== 开始批量下载 CHAMP 数据 ($year 年积日 $startDOY 至 $endDOY) ===" -ForegroundColor Green

for ($doy = $startDOY; $doy -le $endDOY; $doy++) {
    $doyFormatted = "{0:D3}" -f $doy
    $folderUrl = "$baseUrl$year/$doyFormatted/"
    $localFolder = ".\$year\$doyFormatted"
    
    # 创建本地文件夹
    if (-not (Test-Path $localFolder)) {
        New-Item -ItemType Directory -Path $localFolder -Force | Out-Null
    }
    
    Write-Host "正在处理: $folderUrl" -ForegroundColor Yellow
    
    try {
        # 获取文件夹内容（HTML页面）
        $response = Invoke-WebRequest -Uri $folderUrl -UseBasicParsing
        
        # 查找页面内所有以 .sp3.gz 结尾的链接
        $links = $response.Links | Where-Object { $_.href -like "*.sp3.gz" }
        
        if ($links.Count -eq 0) {
            Write-Host "  未找到 .sp3.gz 文件" -ForegroundColor Gray
            continue
        }
        
        foreach ($link in $links) {
            $fileName = $link.href
            $fileUrl = $folderUrl + $fileName
            $localPath = Join-Path $localFolder $fileName
            if (Test-Path $localPath) {
                Write-Host "  文件 $fileName 已存在，跳过" -ForegroundColor DarkGray
                continue
            }
            Write-Host "  正在下载: $fileName"
            Invoke-WebRequest -Uri $fileUrl -OutFile $localPath
        }
    }
    catch {
        Write-Host "  处理文件夹 $folderUrl 时出错: $_" -ForegroundColor Red
    }
}

Write-Host "=== 下载完成 ===" -ForegroundColor Green