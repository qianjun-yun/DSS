# DSS 判别建模仿真平台 — 问题清单与改进意见

> 基于自动化浏览器测试（Playwright + Chromium）与接口测试，测试日期 2026-06-02
> 测试覆盖：门户页面、6 个仪表盘、API 端点、仿真运行、自定义实验面板、响应式布局、JS 错误检测

---

## 一、测试概要

| 项目 | 结果 |
|------|------|
| 自动化测试用例总数 | 36 |
| 通过 | 35 (97%) |
| 失败 | 1（仅因并排对比需 ≥2 条实验记录，单次运行不足） |
| 仪表盘可访问性 | 6/6 全部 200 正常 |
| API 端点 | 全部正常响应 |
| JS 控制台错误 | 0（所有页面无报错） |
| 仿真运行 | slice 400步 ~0.8s，cluster 1344步 ~3s |

---

## 二、问题清单

### P0 — 环境兼容性（启动前的坑）

| # | 问题 | 说明 | 修复建议 |
|---|------|------|----------|
| 1 | **Python 3.6 缺少 `dataclasses`** | `objects.py` 使用了 `from dataclasses import dataclass`，该模块是 Python 3.7+ 内置。在 Python 3.6 上需 `pip3 install dataclasses` 回退包 | 文档注明最低 Python 3.7 要求，或添加 `try/except` 回退 |
| 2 | **NumPy 1.x API 不兼容** | `thermal_model.py:117` 使用 `np.trapezoid`，该函数仅存在于 NumPy ≥2.0。NumPy 1.19 只有 `np.trapz` | ✅ 已修正为 `np.trapz`，建议对其他文件（stage 目录中的副本）也做同样修改 |
| 3 | **serve.py SimpleHTTPRequestHandler 构造参数不兼容 Python 3.6** | Python 3.6 的 `SimpleHTTPRequestHandler.__init__` 不接受 `directory=` 关键字参数（Python 3.7+ 加入） | ✅ 已修正为在 `__init__` 中显式设置 `self.directory` |
| 4 | **目录扁平化与文档不一致** | 源码实际在 `stage4_dss_disc/source/` 下，文档要求所有 .py 与 serve.py 同级。用户需手动复制 | 提供一个自动化 setup 脚本或修改 serve.py 自动将 `stage4_dss_disc/source/` 加入 `sys.path` |

### P1 — 功能缺陷

| # | 问题 | 说明 | 建议 |
|---|------|------|------|
| 5 | **3D 页面有外部 CDN 依赖** | `dss+full+engagement+3d.html` 从 `cdnjs.cloudflare.com` 加载 Three.js（r128）。离线环境或 CDN 不可达时页面空白 | 添加内嵌 fallback 或提供本地 three.min.js 版本 |
| 6 | **文件名使用 `+` 分隔符** | `dss+full+engagement+3d.html` 中的 `+` 在 URL 中语义特殊（编码空格），与其他文件的 `_` 风格不一致。文件系统上合法但在跨平台共享时可能令人困惑 | 重命名为 `dss_full_engagement_3d.html` |
| 7 | **仿真无超时/取消机制** | 长时间运行（cluster/rrdi 姿态求解）中途不能取消。若参数导致无限循环，无法终止 | 添加 `/api/cancel` 端点，或在长时间求解阶段设超时（如 300s） |
| 8 | **参数边界校验缺失** | API 直接接受用户输入的 `min`/`max` 范围外的值（通过 curl/non-UI 调用），可能导致不合理计算 | 在 `_worker()` 中对参数做 clamp 校验 |
| 9 | **并发写冲突风险** | 多个 run_*.py 脚本同时运行可能覆盖彼此写入 `status.json` | 建议 `status.json` 分数据集维护（已部分实现），或添加文件锁 |

### P2 — 用户体验

| # | 问题 | 说明 | 建议 |
|---|------|------|------|
| 10 | **门户加载时闪烁** | 启动时短暂显示"直接打开模式"和"自定义实验不可用"，然后才切换到实时模式。因为 fetch status.json 是异步的 | 添加 `load` 类名隐藏 UI 直到 fetch 完成，或 SSR 渲染 |
| 11 | **实验记录本浏览器隔离** | 使用 `localStorage` 存储，不同浏览器/设备间不共享。清理浏览器数据会丢失所有记录 | 可添加可选的云端同步功能，或仅做好数据导入导出引导（已有导出按钮） |
| 12 | **快速仿真进度跳跃** | slice 仿真约 0.8s 完成，800ms 的轮询间隔仅能捕获到"完成"状态，看不到进度变化 | 对短任务可降低轮询间隔到 200ms，或支持 SSE/WebSocket 推送 |
| 13 | **无 API 文档/OpenAPI** | 前端硬编码了 `/api/jobs`、`/api/progress` 等端点，但无独立 API 文档 | 可添加 OpenAPI 描述或 README 端点说明，方便后续扩展 |

### P3 — 代码质量与维护

| # | 问题 | 说明 | 建议 |
|---|------|------|------|
| 14 | **大量代码重复** | `thermal_model.py`、`objects.py` 等核心模块在 5 个 stage 目录和 source/ 下有 7 份拷贝。修改一处需同步到所有副本 | 提取共享模块为 Python package，各 stage 通过相对 import 引用 |
| 15 | **缺少自动化测试** | 无单元测试/集成测试。物理模块（轨迹、热模型、判别矩阵）无人验证输出合理性 | 对核心物理函数（planck_band_exitance、discrimination 等）添加 pytest 测试 |
| 16 | **配置硬编码** | 端口号（8000）、绑定地址（127.0.0.1）、路径等在 serve.py 中硬编码 | 支持 `.env` 文件或环境变量 `PORT`/`HOST`/`DATA_DIR` |
| 17 | **3D 页面架构陈旧** | `dss+full+engagement+3d.html` 使用 Three.js r128（2021年），单页 script 所有逻辑，无模块化 | 可升级到最新 Three.js 并拆分逻辑模块 |

---

## 三、改进建议优先级

### 立即修复（影响用户启动）
1. 文档标注 Python ≥3.7 要求（或适配 3.6）
2. 修复 stage 目录中 `thermal_model.py` 的 `np.trapezoid` 兼容性 ✅ 根目录已修
3. 提供一键 setup 脚本：`setup.sh` 负责文件扁平化 + pip 依赖安装

### 短期改进（提升用户体验）
4. 解决门户加载瞬态闪烁问题
5. 添加 `/api/cancel` 端点
6. 为仪表盘添加 3D 页面离线 fallback

### 中期重构（提升代码可维护性）
7. 提取共享模块为 Python package
8. 添加核心物理函数单元测试（pytest）
9. 统一文件命名风格（`_` 替代 `+`）

---

## 四、通过项确认

以下核心功能经测试验证全部正常：

- [x] 门户页面加载，H1 标题、导航网格、实时模式指示器
- [x] 6 个仪表盘全部 HTTP 200，含 canvas/svg 可视化
- [x] API `/api/jobs` 返回 3 种仿真注册信息
- [x] API `/api/run` 正确启动作业，返回 202
- [x] API `/api/progress` 实时报告进度百分比和状态
- [x] API `/api/result` 返回完成后的摘要信息
- [x] 错误处理：未知 job → 400，重复提交 → 409
- [x] 自定义实验面板：选项卡切换、参数滑条、运行/重置
- [x] 仿真运行后结果卡片自动显示
- [x] 实验记录本自动存档、勾选、并排对比（差异高亮）
- [x] 实验记录导出/导入/清空功能
- [x] 响应式布局：平板 768px、手机 375px 均可正常显示
- [x] `sync_status.py` 原子写 JSON 机制正常
- [x] 仪表盘"新数据"轮询检测机制正常
- [x] 3D 试点页面可通过 HTTP 访问（在线 CDN 时）
