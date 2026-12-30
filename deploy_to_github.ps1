# -*- coding: utf-8 -*-
<#
把 data-analysis-portfolio 发布到 GitHub（配合 GitHub Pages）。
用法：
  1. 先在 GitHub 网页新建空的 public 仓库 data-analysis-portfolio（不要勾 README）
  2. 运行：powershell -ExecutionPolicy Bypass -File .\deploy_to_github.ps1 -GitHubUser 你的用户名
可选参数：
  -RepoName      默认 data-analysis-portfolio
  -CommitMessage 默认 "feat: add data analysis portfolio"
  -Force         强制覆盖远程 main（用于修复网页上传造成的目录错位；会覆盖远程内容）
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$')]
    [string]$GitHubUser,

    [ValidatePattern('^[A-Za-z0-9._-]+$')]
    [string]$RepoName = "data-analysis-portfolio",

    [string]$CommitMessage = "feat: add data analysis portfolio",

    [switch]$Force
)

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

if (-not (Test-Path -LiteralPath (Join-Path $root "index.html"))) {
    throw "找不到 index.html，请在 data-analysis-portfolio 目录内运行本脚本。"
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "未检测到 git，请先安装 Git：https://git-scm.com/download/win"
}

# 1) 替换页面与文档中的用户名占位符（UTF-8 无 BOM）
$utf8 = New-Object System.Text.UTF8Encoding($false)
$files = Get-ChildItem -LiteralPath $root -Recurse -File -Include *.html, *.md |
    Where-Object { $_.FullName -notmatch '\\\.git\\' -and $_.Name -ne 'DEPLOY.md' }
foreach ($f in $files) {
    $text = [System.IO.File]::ReadAllText($f.FullName, [System.Text.Encoding]::UTF8)
    if ($text.Contains("serueri")) {
        $text = $text.Replace("serueri", $GitHubUser)
        [System.IO.File]::WriteAllText($f.FullName, $text, $utf8)
        Write-Host "已替换占位符: $($f.FullName.Substring($root.Length + 1))"
    }
}

# 2) 初始化 Git 仓库
if (-not (Test-Path -LiteralPath (Join-Path $root ".git"))) {
    git init -b main | Out-Null
} else {
    git checkout -B main | Out-Null
}
if ($LASTEXITCODE -ne 0) { throw "git init / checkout main 失败。" }

# 3) 提交
git add .
if ($LASTEXITCODE -ne 0) { throw "git add 失败。" }
$status = git status --porcelain
if ($status) {
    git commit -m $CommitMessage | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "git commit 失败，请检查 git user.name / user.email 配置。" }
    Write-Host "已提交改动。"
} else {
    Write-Host "工作区无新改动，跳过 commit。"
}

# 4) 绑定远程
$remoteUrl = "https://github.com/$GitHubUser/$RepoName.git"
$remotes = @(git remote)
if ($remotes -contains "origin") {
    git remote set-url origin $remoteUrl
    if ($LASTEXITCODE -ne 0) { throw "git remote set-url 失败。" }
} else {
    git remote add origin $remoteUrl
    if ($LASTEXITCODE -ne 0) { throw "git remote add 失败。" }
}
Write-Host "远程仓库: $remoteUrl"

# 5) 推送
Write-Host "开始 push 到 main（首次会弹出浏览器登录 GitHub）..."
if ($Force) {
    Write-Host "使用 -Force：将用本地干净文件覆盖远程 main。" -ForegroundColor Yellow
    git push -u origin main --force
} else {
    git push -u origin main
}
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "push 失败。常见原因：" -ForegroundColor Yellow
    Write-Host "1) 还没在 GitHub 网页新建空仓库 $RepoName（不要勾 README）"
    Write-Host "2) 身份验证失败：按提示在浏览器登录，或用 Personal Access Token 作为密码"
    Write-Host "3) 远程已有 README：先执行 git pull --rebase origin main --allow-unrelated-histories，再 git push -u origin main"
    Write-Host "4) 代理/网络超时：检查 git config --global --get https.proxy"
    exit 1
}

$siteUrl = "https://$GitHubUser.github.io/$RepoName/"
$pagesUrl = "https://github.com/$GitHubUser/$RepoName/settings/pages"
Write-Host ""
Write-Host "推送成功！接下来开启 Pages：" -ForegroundColor Green
Write-Host "1) 打开 $pagesUrl"
Write-Host "2) Source 选 Deploy from a branch；Branch 选 main，目录 / (root)；点 Save"
Write-Host "3) 等待 1-2 分钟，访问 $siteUrl"
Write-Host ""
Write-Host "看板直达：" -ForegroundColor Cyan
Write-Host "  订单看板: ${siteUrl}dashboards/order-dashboard.html"
Write-Host "  复购看板: ${siteUrl}dashboards/retention-dashboard.html"
