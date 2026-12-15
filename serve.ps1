# ============================================================
#  serve.ps1 —— GitHub Pages 站点本地预览（与线上渲染引擎一致）
#
#  用法（PowerShell 或双击 preview.bat）：
#    .\serve.ps1                启动本地服务器并自动打开浏览器
#    .\serve.ps1 -Reload        同上，并开启改文件即时刷新(livereload)
#    .\serve.ps1 -Build         只静态构建到 _site/，不启动服务器
#    .\serve.ps1 -NoBrowser     启动服务器但不自动打开浏览器
#    .\serve.ps1 -Port 5000     指定端口（默认 4011）
#
#  原理：使用 github-pages gem（GitHub Pages 官方构建环境的同款依赖），
#        因此本地产出的页面与 github.com 托管后的效果一致。
# ============================================================
param(
    [switch]$Build,
    [switch]$NoBrowser,
    [switch]$Reload,
    [int]$Port = 4011
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location $PSScriptRoot

function Write-Step($msg) { Write-Host ">> $msg" -ForegroundColor Cyan }

# ---------- 1. 定位 Ruby ----------
if (-not (Get-Command bundle -ErrorAction SilentlyContinue)) {
    # RubyInstaller 默认安装位置（binstub 为 bundle.bat / ruby.exe）
    foreach ($cand in @('C:\Ruby33-x64\bin', 'C:\Ruby34-x64\bin', 'C:\Ruby32-x64\bin')) {
        if ((Test-Path (Join-Path $cand 'ruby.exe')) -or (Test-Path (Join-Path $cand 'bundle.bat'))) {
            $env:Path = "$cand;$env:Path"
            break
        }
    }
}
if (-not (Get-Command bundle -ErrorAction SilentlyContinue)) {
    Write-Host "未找到 Ruby/Bundler。请先安装 Ruby 3.x（winget install RubyInstallerTeam.Ruby.3.3），" -ForegroundColor Red
    Write-Host "然后执行: gem install bundler" -ForegroundColor Red
    exit 1
}

# ---------- 1.5 定位 Git（jekyll-github-metadata 插件需要 git 命令） ----------
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    $gitCandidates = @(
        'C:\Program Files\Git\cmd',
        'C:\Program Files (x86)\Git\cmd',
        (Join-Path $env:LOCALAPPDATA 'Program\Git\cmd')
    )
    # GitHub Desktop 自带的便携版 git（按版本号取最新）
    $gdRoots = Get-ChildItem "$env:LOCALAPPDATA\GitHubDesktop" -Directory -Filter 'app-*' -ErrorAction SilentlyContinue
    foreach ($gd in ($gdRoots | Sort-Object {
                $v = $null
                [void][version]::TryParse(($_.Name -replace '^app-', ''), [ref]$v)
                if ($v) { $v } else { [version]'0.0' }
            } -Descending)) {
        $gitCandidates += (Join-Path $gd.FullName 'resources\app\git\cmd')
    }
    foreach ($cand in $gitCandidates) {
        if (Test-Path (Join-Path $cand 'git.exe')) {
            $env:Path = "$cand;$env:Path"
            break
        }
    }
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "未找到 git 命令。GitHub Pages 的元数据插件依赖它，请先安装：" -ForegroundColor Red
    Write-Host "winget install -e --id Git.Git" -ForegroundColor Red
    exit 1
}

# ---------- 2. 首次运行自动装依赖（含代理探测） ----------
if (-not (Test-Path 'vendor\bundle')) {
    Write-Step '首次运行：安装依赖（github-pages gem 集合，约需几分钟）...'

    # rubygems.org 直连超时时，尝试走本机常见的本地代理端口
    $direct = curl.exe -s -o NUL -w '%{http_code}' --max-time 6 https://rubygems.org/ 2>$null
    if ($direct -ne '200') {
        foreach ($pp in @(7897, 7890, 10809, 1080)) {
            if (Test-NetConnection -ComputerName 127.0.0.1 -Port $pp -WarningAction SilentlyContinue -InformationLevel Quiet) {
                $env:HTTPS_PROXY = "http://127.0.0.1:$pp"
                $env:HTTP_PROXY  = "http://127.0.0.1:$pp"
                Write-Step "直连 rubygems.org 不通，已启用本地代理 127.0.0.1:$pp"
                break
            }
        }
    }

    bundle config set --local path 'vendor/bundle'
    bundle install --jobs 8
    if ($LASTEXITCODE -ne 0) { Write-Host '依赖安装失败，请检查网络后重试。' -ForegroundColor Red; exit 1 }
}

# ---------- 3. 构建 / 启动 ----------
if ($Build) {
    Write-Step '静态构建中（输出目录 _site/）...'
    bundle exec jekyll build --config "_config.yml,_config.preview.yml"
    if ($LASTEXITCODE -eq 0) {
        Write-Host "`n构建完成：$PSScriptRoot\_site" -ForegroundColor Green
        Write-Host '可用浏览器直接打开 _site\index.html 查看。'
    }
    exit $LASTEXITCODE
}

$jekyllArgs = @('serve', '--config', '_config.yml,_config.preview.yml', '--host', '127.0.0.1', '--port', "$Port")
if ($Reload) { $jekyllArgs += '--livereload'; $jekyllArgs += '--livereload-port', "$($Port + 35729)" }

$url = "http://127.0.0.1:$Port/"
if (-not $NoBrowser) {
    # 后台任务：等服务器就绪后自动打开浏览器
    Start-Job -ScriptBlock {
        param($u)
        for ($i = 0; $i -lt 90; $i++) {
            try {
                Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 2 | Out-Null
                Start-Process $u
                return
            } catch { Start-Sleep -Milliseconds 800 }
        }
    } -ArgumentList $url | Out-Null
}

Write-Host ''
Write-Host "============================================================" -ForegroundColor Green
Write-Host " 本地预览地址: $url"
Write-Host ' 与 GitHub Pages 线上环境使用同一套 Jekyll 渲染引擎。'
Write-Host ' 修改任意 .md / _layouts / assets 文件后会自动重新生成。'
Write-Host ' 按 Ctrl+C 停止服务。'
Write-Host "============================================================" -ForegroundColor Green
Write-Host ''

bundle exec jekyll @jekyllArgs