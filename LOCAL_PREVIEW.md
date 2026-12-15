# 本地预览机制说明（LOCAL_PREVIEW）

## 这是什么？

本仓库是 **Jekyll** 站点，也就是 GitHub Pages 的官方渲染引擎。
本目录提供了一套「本地一键预览」机制，让你在提交代码之前，就能在自己电脑上看到
网页效果。本地预览通过 `_config.preview.yml` 关闭 GitHub 元数据查询，因此默认主题可能省略许可证等仓库信息。

之所以能保持一致，是因为本地使用的 `github-pages` gem 就是
**GitHub Pages 构建服务器上同款、同版本的依赖组合**（相同的 Jekyll、kramdown、
Liquid 模板引擎版本），而不是某个近似替代品。

## 怎么用？

### 方式一：双击 `preview.bat`（最简单）

双击后会弹出一个控制台窗口，稍等片刻浏览器自动打开
<http://127.0.0.1:4011/> 。修改任何 `.md`、`_layouts/`、`assets/` 文件后
页面会自动重新生成，刷新浏览器即可看到最新效果。用完在控制台按 `Ctrl+C` 停止。

### 方式二：命令行

```powershell
.\serve.ps1              # 启动服务器 + 自动开浏览器
.\serve.ps1 -Reload      # 开启改文件即时刷新（livereload）
.\serve.ps1 -Build       # 只做静态构建，输出到 _site/
.\serve.ps1 -NoBrowser   # 启动但不自动打开浏览器
.\serve.ps1 -Port 5000   # 换端口
```

### 怎么停止？

- **双击 `stop-preview.bat`** —— 一键关掉 4011 端口的预览服务器；
- 如果是在自己的终端窗口里启动的：在那个窗口按 `Ctrl+C`（或直接关窗口）；
- 命令行方式：`.\stop-preview.ps1`（自定义端口加 `-Port 5000`）。

> 注：若 PowerShell 报「禁止运行脚本」（执行策略限制），两个 `.bat` 已内置绕过策略，
> 双击即可；或手动执行一次：`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。

首次运行会自动安装依赖（`bundle install`，装到仓库内的 `vendor/` 目录，
不污染系统环境）。脚本会自动探测网络：若 rubygems.org 直连超时，会尝试
走本机常见的本地代理端口（如 Clash 的 7897/7890 等）。

## 前置条件（已就绪则无需再装）

| 组件 | 要求 | 安装命令 |
|------|------|----------|
| Ruby | 3.x（当前装的是 3.3.14） | `winget install RubyInstallerTeam.Ruby.3.3` |
| Bundler | 任意新版本 | `gem install bundler` |
| Git | 任意版本（站点元数据插件需要） | `winget install Git.Git`；未装系统 Git 时脚本会自动使用 GitHub Desktop 自带的便携版 git |

> 网络提示：若 rubygems.org 直连超时，`serve.ps1` 首次装依赖时会自动探测本机常见代理端口
> （如 Clash 的 7897/7890）。页面的字体、MathJax 公式等来自 CDN，浏览器需能访问外网。

## 本地地址对照表

| 页面 | 本地地址 |
|------|----------|
| 主页 | http://127.0.0.1:4011/ |
| 论文发表 | http://127.0.0.1:4011/publications |
| 学生指导 | http://127.0.0.1:4011/students |
| 教学 | http://127.0.0.1:4011/teaching |
| 学术服务 | http://127.0.0.1:4011/services |
| 曾获荣誉 | http://127.0.0.1:4011/awards |
| 主持经费 | http://127.0.0.1:4011/sponsors |

与线上 URL 结构完全相同（因为路径由同一套 Jekyll 规则生成）。

## 常见问题

- **本地效果和线上 wangywust.github.io 不一样？** 这是正常现象：线上渲染的是
  **最近一次 push 到 GitHub 的版本**，而本地预览渲染的是你**当前工作区**的文件
  （包括尚未 commit/push 的修改）。本机制的意义正是：先在本地看到最终效果，
  确认无误后再 push——push 之后两边就会一致。用 `git status` 可以查看哪些文件还没提交。
- **页面样式缺失 / 字体不同？** 页面引用了 CDN 上的 Google Fonts、cdnjs 等资源，
  需要联网；如果你的网络访问这些 CDN 受限，开启系统代理后刷新即可。
- **启动时出现 `faraday-retry`、`No GitHub API authentication` 等黄色警告？** 无害，
  可忽略（前者只影响某插件的重试中间件，后者只影响未用到的元数据字段）。
- **MathJax 公式不渲染？** 同理，公式渲染依赖 cdnjs 的 MathJax 脚本，需联网。
- **想彻底离线？** 可把字体/CDN 资源下载到本地再引用，但这会与线上行为产生差异，
  不建议为了"精准还原"而改动。
- **`vendor/` 目录是什么？** 本项目专用的 gem 依赖存放处，已被 `.gitignore` 排除，
  不会提交到 GitHub，也不会影响线上构建。删掉后重新运行脚本会自动重装。

## 本次新增了哪些文件？

- `Gemfile` —— 声明依赖（`github-pages` gem），GitHub 构建时会自动忽略它，不影响线上。
- `serve.ps1` / `preview.bat` —— 一键预览脚本。
- `LOCAL_PREVIEW.md` —— 本说明文档。
- `.gitignore` —— 排除 `_site/`、`vendor/`、`.jekyll-cache/` 等本地产物。
- `_config.yml` —— 仅在 `exclude:` 中追加了上面几个本地工具文件名和 `vendor`
  （本地 gem 目录；防止它们被 Jekyll 当作站点内容处理/发布出去），未改动其他配置。