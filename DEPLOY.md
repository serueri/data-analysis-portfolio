# 部署到 GitHub Pages（保姆级步骤）

目标：把本文件夹发布成 `https://<你的GitHub用户名>.github.io/data-analysis-portfolio/`，然后把链接写进简历。

> 前提：GitHub 账号 + 已安装 Git（本机已检测到 `git version 2.55.0`）。
> 本仓库已把路径改成相对路径、已生成 `.nojekyll`、已忽略原始大文件（数据在 `.gitignore` 中排除）。

---

## 一、先核对本地文件

当前仓库目录：

```text
C:\Users\孟\Desktop\终极简历\简历项目\data-analysis-portfolio
```

确认里面有 `index.html`、`dashboards/`、`notebooks/`、`projects/`、`README.md`、`deploy_to_github.ps1`。

可选自检：

```powershell
Set-Location "C:\Users\孟\Desktop\终极简历\简历项目\data-analysis-portfolio"
Get-ChildItem
```

---

## 二、在 GitHub 网页新建空仓库

1. 登录 GitHub，右上角 **+ → New repository**。
2. Repository name 填：`data-analysis-portfolio`（必须和脚本默认仓库名一致；改别的名字也行，脚本传 `-RepoName`）。
3. 选择 **Public**（作品集必须公开，HR 才不用登录就能打开；GitHub Pages 免费版也要求公开仓库）。
4. **不要勾选** Add a README、Add .gitignore、Choose a license（保持空仓库，避免首次 push 冲突）。
5. 点击 **Create repository**。

---

## 三、推送代码（二选一）

### 方法 A：运行一键脚本（推荐）

在 PowerShell 里执行：

```powershell
Set-Location "C:\Users\孟\Desktop\终极简历\简历项目\data-analysis-portfolio"
powershell -ExecutionPolicy Bypass -File .\deploy_to_github.ps1 -GitHubUser <你的GitHub用户名>
```

例如用户名叫 `mengjiapeng`：

```powershell
powershell -ExecutionPolicy Bypass -File .\deploy_to_github.ps1 -GitHubUser mengjiapeng
```

脚本会做 4 件事：

1. 把 `index.html` 与 `README.md` 里的 `__GITHUB_USER__` 替换成你的用户名；
2. 初始化本地 Git 仓库（`main` 分支）；
3. 提交全部文件；
4. 绑定 `origin` 并执行 `git push -u origin main`。

首次 push 会弹浏览器登录 GitHub，按提示授权即可；如果输密码，GitHub 现在要求用 **Personal Access Token**（见第五节），不能直接用账号密码。

> 如果仓库名不是 `data-analysis-portfolio`，加参数：`-RepoName 你的仓库名`。

### 方法 B：手动执行 Git 命令

```powershell
Set-Location "C:\Users\孟\Desktop\终极简历\简历项目\data-analysis-portfolio"

# 1) 把占位符替换成你的 GitHub 用户名（两处文件）
$user = "你的GitHub用户名"
(Get-Content index.html -Raw -Encoding UTF8).Replace("__GITHUB_USER__", $user) | Set-Content index.html -Encoding UTF8
(Get-Content README.md -Raw -Encoding UTF8).Replace("__GITHUB_USER__", $user) | Set-Content README.md -Encoding UTF8

# 2) 初始化并提交
git init -b main
git add .
git commit -m "feat: add data analysis portfolio"

# 3) 绑定远程仓库并推送
git remote add origin https://github.com/$user/data-analysis-portfolio.git
git push -u origin main
```

如果之前已经 `git remote add` 过，改用：

```powershell
git remote set-url origin https://github.com/$user/data-analysis-portfolio.git
git push -u origin main
```

---

## 四、开启 GitHub Pages

1. 打开仓库页面 → **Settings**。
2. 左侧点 **Pages**。
3. **Build and deployment**：
   - Source：`Deploy from a branch`
   - Branch：`main`，目录选 `/ (root)`
   - 点击 **Save**。
4. 等待 1–2 分钟，页面顶部会出现：
   `Your site is live at https://<用户名>.github.io/data-analysis-portfolio/`
5. 打开验证：
   - 首页：`https://<用户名>.github.io/data-analysis-portfolio/`
   - 订单看板：`https://<用户名>.github.io/data-analysis-portfolio/dashboards/order-dashboard.html`
   - 复购看板：`https://<用户名>.github.io/data-analysis-portfolio/dashboards/retention-dashboard.html`

> 首次发布如果 404：先等 2–3 分钟并刷新；再检查 Settings → Pages 是否显示 “Your site is live”；确认仓库根目录有 `.nojekyll` 和 `index.html`。

---

## 五、常见问题

### 1. `git push` 提示需要密码 / 403

GitHub 不支持账号密码 push，改用 **Personal Access Token**：

1. GitHub 右上角头像 → **Settings → Developer settings → Personal access tokens → Tokens (classic)**。
2. **Generate new token (classic)**，勾选 `repo` 权限，生成后复制。
3. 再次 `git push` 时，用户名填 GitHub 用户名，密码粘贴 token。

或者安装 **GitHub CLI** 后执行 `gh auth login`，再 `gh repo create` 一键创建；本机当前未安装 `gh`，所以脚本默认走 HTTPS + 浏览器登录。

### 2. `remote origin already exists`

```powershell
git remote set-url origin https://github.com/<用户名>/data-analysis-portfolio.git
```

### 3. `failed to push some refs` / 远程有 README

说明新建仓库时勾选了 README。先合并远程：

```powershell
git pull --rebase origin main
git push -u origin main
```

如果提示无关历史：

```powershell
git pull --rebase origin main --allow-unrelated-histories
```

### 4. 网页样式正常但点击看板 404

检查 `dashboards/` 下文件名严格为：

- `order-dashboard.html`
- `retention-dashboard.html`

并且是推在 `main` 分支根目录，不是套了两层文件夹。

### 5. 网络超时 / 443

本机如开了代理/加速器，确认 Git 能访问 `github.com`：

```powershell
git config --global --get http.proxy
git config --global --get https.proxy
```

如代理端口变更，可临时设置：

```powershell
# 示例：本地代理端口 7890，按实际修改
git config --global http.proxy http://127.0.0.1:7890
git config --global https.proxy http://127.0.0.1:7890
```

### 6. 后续更新简历/页面后怎么重新发布

```powershell
Set-Location "C:\Users\孟\Desktop\终极简历\简历项目\data-analysis-portfolio"
git add .
git commit -m "update portfolio"
git push
```

GitHub Pages 会自动重新构建，1–2 分钟后生效。

---


### 7. 网页上传后仓库结构错了 / 页面图片和看板 404

如果仓库根目录只有一个 `index.html`，而看板在子文件夹 `data-analysis-portfolio/` 里，页面会出现大量 404。修复方式（会覆盖远程旧内容）：

1. GitHub 仓库 **Settings → General → Repository name** 把仓库名从 `-` 改成 `data-analysis-portfolio` 并 Rename；
2. 本地运行：

```powershell
Set-Location "C:\Users\孟\Desktop\终极简历\简历项目\data-analysis-portfolio"
powershell -ExecutionPolicy Bypass -File .\deploy_to_github.ps1 -GitHubUser serueri -Force
```

`-Force` 会把本地干净的仓库根目录强制推送到远程 `main`，删除网页上传产生的嵌套文件夹；随后 Pages 会自动按新仓库名重建，地址变为：

```text
https://serueri.github.io/data-analysis-portfolio/
```

## 六、部署完成后把链接写进简历

建议把链接放到姓名/联系方式行或“个人优势”末尾，例如：

```text
作品集：https://<用户名>.github.io/data-analysis-portfolio/
```

或只写 GitHub 仓库：

```text
GitHub：https://github.com/<用户名>/data-analysis-portfolio
```

**提醒**：简历上只放你真正确认能打开的链接；如果 GitHub Pages 还没部署成功，先不要写。部署完成后把最终 URL 发我，我可以直接帮你写进 4 份简历的姓名栏/个人优势并重新导出 1 页 PDF。
