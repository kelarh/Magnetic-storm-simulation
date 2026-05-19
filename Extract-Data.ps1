# ==================================================
# CHAMP 数据批量解压脚本 (纯 PowerShell 版)
# 功能：递归解压 2003 目录下所有 .sp3.gz 文件
# 原理：使用 System.IO.Compression.GZipStream
# ==================================================

# --- 参数设置 ---
$dataRoot = ".\2003"          # 数据根目录（脚本所在目录下的 2003 文件夹）
# -----------------

if (-not (Test-Path $dataRoot)) {
    Write-Host "错误：未找到数据目录 '$dataRoot'" -ForegroundColor Red
    Write-Host "请将本脚本放在包含 '2003' 文件夹的目录下运行" -ForegroundColor Yellow
    exit 1
}

Write-Host "=== 开始批量解压 CHAMP 数据 (纯PowerShell模式) ===" -ForegroundColor Green
Write-Host "扫描目录: $dataRoot" -ForegroundColor Cyan

# 递归查找所有 .sp3.gz 文件
$gzFiles = Get-ChildItem -Path $dataRoot -Recurse -Filter "*.sp3.gz"

if ($gzFiles.Count -eq 0) {
    Write-Host "未找到任何 .sp3.gz 文件" -ForegroundColor Red
    exit 0
}

Write-Host "共找到 $($gzFiles.Count) 个压缩文件`n" -ForegroundColor Yellow

$successCount = 0
$skipCount = 0

Add-Type -AssemblyName System.IO.Compression

foreach ($gz in $gzFiles) {
    # 解压后的目标文件路径（去掉 .gz）
    $targetFile = $gz.FullName -replace '\.gz$', ''
    
    # 如果已解压则跳过
    if (Test-Path $targetFile) {
        Write-Host "跳过（已存在）: $($gz.FullName)" -ForegroundColor DarkGray
        $skipCount++
        continue
    }
    
    Write-Host "正在解压: $($gz.FullName)" -ForegroundColor Yellow
    
    try {
        # 打开压缩文件流
        $inFileStream = [System.IO.File]::OpenRead($gz.FullName)
        $gzipStream = New-Object System.IO.Compression.GZipStream($inFileStream, [System.IO.Compression.CompressionMode]::Decompress)
        
        # 创建输出文件流
        $outFileStream = [System.IO.File]::Create($targetFile)
        
        # 拷贝数据
        $gzipStream.CopyTo($outFileStream)
        
        # 关闭流
        $outFileStream.Close()
        $gzipStream.Close()
        $inFileStream.Close()
        
        Write-Host "  成功解压到: $targetFile" -ForegroundColor Green
        $successCount++
    }
    catch {
        Write-Host "  解压出错: $_" -ForegroundColor Red
        # 确保流被关闭
        if ($outFileStream) { $outFileStream.Dispose() }
        if ($gzipStream) { $gzipStream.Dispose() }
        if ($inFileStream) { $inFileStream.Dispose() }
    }
}

Write-Host "`n=== 解压完成 ===" -ForegroundColor Green
Write-Host "成功: $successCount, 跳过(已存在): $skipCount, 总计: $($gzFiles.Count)" -ForegroundColor Cyan