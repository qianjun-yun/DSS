# DSS 探测与判别建模仿真平台 · 问题清单与改进意见表

> **版本**: v3.0 · **生成日期**: 2026-06-02  
> **测试方式**: 通过 gstack browse (Chromium 148) 对全部 7 个仪表盘 + 门户 + API endpoints 进行实际浏览器自动化测试  
> **测试环境**: Windows 10 22H2 · Python 3.9+ · serve.py localhost:8002  
> **项目性质**: 只读项目（仅提使用意见，不改动源码）

---

## 健康评分（基于浏览器自动化测试）

| 类别 | 权重 | 得分 | 说明 |
|------|------|------|------|
| 🖥️ 控制台错误 | 15% | 70 | 1 个持久性 404（favicon）；file:// 协议下 fetch 错误风暴 |
| 🔗 链接完整性 | 10% | 100 | 所有仪表盘链接可访问，HTTP 200 |
| 🎨 视觉呈现 | 10% | 85 | 门户卡片美观，信息层级清晰；移动端缺响应式适配 |
| ⚙️ 功能完整性 | 20% | 45 | 回放功能完整，但自定义实验（核心交互）不可用 |
| 🤝 用户体验 | 15% | 50 | 错误无反馈，参数无标签，双模式体验不一致 |
| ⚡ 性能 | 10% | 80 | 页面加载快；3D 页面有 WebGL GPU stall 警告 |
| 📝 内容准确性 | 5% | 100 | 物理描述、公式参数、数据时间戳均正确 |
| ♿ 无障碍 | 15% | 70 | 基本 ARIA 结构存在；部分图标按钮缺文本标签 |

**加权总分: 67/100**

---

## 功能测试结果总表

| 功能 | 状态 | 说明 |
|------|------|------|
| 统一门户加载 | ✅ HTTP 200 | 完整渲染，无 JS 运行时错误 |
| 6 个卡片导航链接 | ✅ 正确跳转 | 门户→各仪表盘导航链正常 |
| **运行仿真 (自定义实验)** | **❌ 不可用** | `ModuleNotFoundError`，详见 P0-1 |
| 仿真失败后 UI 反馈 | ❌ 无反馈 | Portal 页面无任何 Toast/进度/错误提示 |
| `/api/jobs` | ✅ 正常 | 返回 4 个作业定义及参数元数据 |
| `/api/progress` | ✅ 正常 | 返回运行状态 `idle` / `error` |
| `/api/run` | ⚠️ 提交成功但执行失败 | 返回 `{"started":"slice"}` 但 Worker 抛异常 |
| 仪表盘回放 (Play/Reset) | ✅ 正常工作 | 步进从 0→104→364→399 验证通过 |
| 仪表盘速度切换 | ✅ 正常 | 1×/2×/4×/8× 可选 |
| Canvas 可视化渲染 | ✅ 全部渲染 | slice:5 / cluster:4 / RRDI:2 / full:2 / constellation:3 / geometry:3 / 3D:1 |
| 嵌入式 fallback 数据 | ✅ 存在 | 所有仪表盘含 `const EMBED = {...}` |
| JSON 文件服务 | ✅ HTTP 200 | `*_timeline.json` 正确可访问 |
| 实验记录本 | ⚠️ 不可验证 | 因仿真运行失败，记录本始终为空 |
| 并排对比/导出 | ⚠️ 不可验证 | 依赖实验记录本的输出数据 |
| serve.py 根路径 `/` | ❌ 显示文件列表 | 应自动跳转到 `dss_portal.html` |
| file:// 双击模式 | ⚠️ 有 fetch 错误 | 嵌入数据可用，但控制台持续报 fetch 失败 |

---

## 问题清单

### 🔴 P0 — 严重 (Blocking)

---

#### P0-1 自定义实验功能不可用 — ModuleNotFoundError

| 字段 | 内容 |
|------|------|
| **位置** | `serve.py:146` → `importlib.import_module("run_slice")` |
| **类别** | 功能阻断 · 部署 |
| **发现方式** | 浏览器中点击"▶ 运行仿真"后从 API 响应中确认 |
| **影响** | 门户核心交互功能完全失效。用户无法在线修改孔径/波段/轨道高度等参数并重新仿真。预计算数据虽能回放 (`dss_slice_dashboard.html` 直接打开可看到 5 个 canvas 动画)，但丧失了 serve.py 作为"实时实验平台"的设计价值 |

**复现步骤：**
1. 运行 `python serve.py`
2. 浏览器访问 `http://localhost:8002/dss_portal.html`
3. 保持默认参数，点击 "▶ 运行仿真"
4. 页面无任何变化（按钮点击无反馈）
5. 服务端 `run_status.json` 显示: `{"state":"error","error":"ModuleNotFoundError: No module named 'run_slice'"}`

**根因分析：**
`serve.py` 位于项目根目录，执行 `os.chdir(DIRECTORY)` 后尝试 `import run_slice`。但所有 `run_*.py` 及 30+ 物理模块实际上位于 `stage4_dss_disc/source/`，Python 标准模块搜索路径中不包含该目录。

```
项目根目录/
├── serve.py                    ← 运行位置
├── stage4_dss_disc/
│   ├── source/
│   │   ├── run_slice.py        ← 需要 import 的目标
│   │   ├── trajectory.py
│   │   └── ... (30+ modules)
│   ├── cluster_timeline.json
│   └── ...
└── dss_portal.html
```

**改进意见：**

**方式 A（推荐，改动最小）：** 在 `serve.py` 的 `DIRECTORY` 定义后加入一行 `sys.path` 插入：
```python
DIRECTORY = os.path.dirname(os.path.abspath(__file__))
_source_dir = os.path.join(DIRECTORY, "stage4_dss_disc", "source")
if os.path.isdir(_source_dir):
    sys.path.insert(0, _source_dir)
```
这直接将 `stage4_dss_disc/source/` 加入模块搜索路径，脚本中的 `import run_slice` 即可找到模块。

**方式 B（更健壮）：** 在 `serve.py` 启动时自动检测并提示：
```python
def _ensure_modules():
    """自动定位物理模块目录，找不到时给出显式提示而非 ModuleNotFoundError"""
    import sys, os
    candidates = [
        os.path.join(DIRECTORY, "stage4_dss_disc", "source"),
        os.path.join(DIRECTORY, "source"),
        DIRECTORY,
    ]
    for d in candidates:
        if os.path.isdir(d) and any(f.startswith("run_") for f in os.listdir(d)):
            sys.path.insert(0, d)
            return d
    print("❌ 找不到物理模块目录。预期位置: stage4_dss_disc/source/")
    print("   可尝试: 将 stage4_dss_disc/source/ 中的所有 .py 复制到当前目录")
    sys.exit(1)
```

**方式 C（最彻底）：** 在 `serve.py` 头部不再依赖 `importlib` 动态加载，改为 `subprocess` 调用：
```python
proc = subprocess.Popen(
    [sys.executable, os.path.join(_source_dir, "run_slice.py")],
    cwd=_source_dir
)
```
这样无需修改 `sys.path`，完全隔离进程环境。

> **任务要求文档已明确指出**："目录扁平化是最大的坑。如果 serve.py 报 ModuleNotFoundError（找不到某个物理模块），就是 .py 没和 serve.py 放一起。把 source 里的 .py 全拷到 serve.py 同级即可。"

---

#### P0-2 仿真运行失败后门户无任何用户反馈

| 字段 | 内容 |
|------|------|
| **位置** | `dss_portal.html` → 前端 JS fetch 回调 |
| **类别** | 用户体验 · 错误处理 |
| **发现方式** | 点击"运行仿真"后观察页面——无任何视觉变化。服务端 `run_status.json` 已标记 `"error"`，但前端未读取或未显示 |

**复现步骤：**
1. 打开门户，点击"▶ 运行仿真"
2. 观察页面——没有进度条、Toast、错误弹窗、状态文字变化
3. 控制台（Chrome DevTools Network tab）可看到对 `/api/run` 的 POST 请求返回 `{"started":"slice"}`
4. 后台实际上在几毫秒内就失败了（`finished` 与 `started` 相差 <5ms），但用户无从知晓

**影响：** 用户以为按钮没反应，可能反复点击（触发多次失败）、或误以为整个平台不工作。这是从用户视角看到的"第一个 Bug"——虽然底层问题是 P0-1，但即使 P0-1 修复后，如果其他运行时错误发生，前端同样需要反馈机制。

**改进意见：**

在门户前端 JS 的仿真提交 `fetch` 回调中增加错误处理：

```javascript
// 提交运行请求
fetch('/api/run', { method:'POST', body:JSON.stringify(params) })
  .then(r => r.json())
  .then(data => {
    if (data.error) {
      showError('仿真启动失败: ' + data.error);
      return;
    }
    pollProgress(); // 开始轮询进度
  })
  .catch(err => showError('网络错误: ' + err.message));

// 在轮询进度时检测 error 状态
function pollProgress() {
  const timer = setInterval(() => {
    fetch('/api/progress').then(r => r.json()).then(state => {
      if (state.state === 'error') {
        clearInterval(timer);
        showError('仿真运行失败: ' + (state.error || '未知错误'));
        // 建议提供一个"查看详情"折叠面板展示完整错误堆栈
      } else if (state.state === 'completed') {
        clearInterval(timer);
        showSuccess('仿真完成！');
      }
    });
  }, 1000);
}
```

建议 UI 风格：红色横幅/Toast 在页面顶部，自动 10 秒后消失但有历史记录可查。

---

### 🟠 P1 — 高 (High)

---

#### P1-1 serve.py 根路径返回目录列表而非门户页面

| 字段 | 内容 |
|------|------|
| **位置** | `serve.py` → `SimpleHTTPRequestHandler` 的默认行为 |
| **类别** | 用户体验 · 导航 |

**描述：** 访问 `http://localhost:8002/` 时，Python `http.server` 的默认行为是显示当前目录的文件列表。控制台虽然打印了正确的 URL `http://localhost:8002/dss_portal.html`，但习惯输入根路径的用户首先看到的是 30+ 行文件/目录列表，而非精心设计的门户页面。

**改进意见：**

```python
class DSSHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/' or self.path == '':
            self.send_response(302)
            self.send_header('Location', '/dss_portal.html')
            self.end_headers()
            return
        return super().do_GET()
```

---

#### P1-2 仪表盘在 file:// 协议下反复产生 fetch 错误

| 字段 | 内容 |
|------|------|
| **位置** | 全部 6 个仪表盘 HTML → JS fetch 调用 |
| **类别** | 兼容性 · 控制台噪声 |

**描述：** 双击 HTML 文件（`file://` 协议）打开仪表盘时，浏览器的 `fetch()` API 因同源策略限制无法加载本地 `file://` 资源。仪表盘每 3 秒轮询 `status.json?ts=...` 和 `*_timeline.json?ts=...`，控制台持续输出：

```
Fetch API cannot load file:///D:/program/.../status.json
  URL scheme "file" is not supported.
```

虽然 HTML 内嵌了 `const EMBED = {...}` 回退数据，canvas 也能正常渲染（已验证：file:// 模式下 slice 仪表盘 5 个 canvas 正常工作），但持续的控制台错误让用户担忧、且轮询 CPU 浪费。

**改进意见：**

在每个仪表盘的 JS 主循环开头检测协议：
```javascript
if (window.location.protocol === 'file:') {
    // file:// 协议下直接使用嵌入数据，跳过所有 fetch 调用
    if (typeof EMBED !== 'undefined') {
        initializeDashboard(EMBED);
    } else {
        showMessage('请通过 python serve.py 启动后访问');
    }
    return; // 不再执行任何 fetch
}
```

同时，门户页的"两种打开方式"说明可以更明确地区分功能差异：
> "**浏览模式**（双击打开）— 查看预计算回放 · 如需运行自定义仿真，请执行 `python serve.py`"

---

#### P1-3 仿真按钮组行为不明确，参数控件缺标签

| 字段 | 内容 |
|------|------|
| **位置** | `dss_portal.html` → @e7-e10（类型按钮）、@e11-e16（参数控件） |
| **类别** | 用户体验 · 信息传达 |

**描述：** 门户顶部的 4 个按钮 "Multi-target cluster engagement" / "RRDI cueing-chain discrimination" / "Single-target end-to-end slice" / "Full boost-to-midcourse two-satellite engagement" 在界面上没有明确指示它们是"仿真类型选择器"。下拉框当前仅显示 "LWIR"（似乎是波段选择），而非仿真类型。

参数区域的三个滑块只显示原始数值：
- `0.298` → 用户不知道这是孔径（0.298 m）
- `995000` → 用户不知道这是轨道高度（995 km）
- `81` → 用户不知道这是倾角（81°）

下拉框仅显示 `[LWIR]`，无标签说明这是"波段选择"。

**改进意见：**
1. 为按钮组添加选中状态（高亮边框/背景色）和组标签："选择仿真类型"
2. 为滑块添加标签和单位：
   - "孔径: 0.298 m" 范围 [0.1, 1.0]
   - "轨道高度: 995 km" 范围 [500, 2000]
   - "轨道倾角: 81°" 范围 [30, 90]
3. 为下拉框添加标签："波段选择"
4. 「启用」复选框添加说明文字："自适应步长（检测窗口内 1s 精细步长，其余 20s 粗步长，加快计算）"

---

### 🟡 P2 — 中 (Medium)

---

#### P2-1 实验记录本功能因仿真不可用而不可验证

| 字段 | 内容 |
|------|------|
| **位置** | `dss_portal.html` → 实验记录本区域 |
| **类别** | 功能依赖 |

**描述：** 实验记录本始终显示"暂无记录。运行一次自定义实验即可自动存档"。由于 P0-1（仿真运行失败），记录本、并排对比、JSON 导出/导入等关联功能均无法测试。`localStorage` 中 `dss_experiment_log` 为 `null`。

**改进意见：**
- 修复 P0-1 后自然恢复该功能。
- 在修复前可添加引导提示："请先通过 `python run_slice.py` 命令行生成数据后，再通过门户启动服务进行在线实验。"

---

#### P2-2 门户参数滑块无单位标注

| 字段 | 内容 |
|------|------|
| **位置** | `dss_portal.html` → @e14/@e15/@e16 滑块 |
| **类别** | 用户体验 · 信息传达 |

**描述：** 三个滑块只显示浮点数值（0.298、995000、81），无单位提示。用户无法直接理解这些数值的物理含义。

**改进意见：**
直接在每个滑块上方或左侧添加 HTML 文本标签：
```html
<label>孔径: <span id="aperture_val">0.298</span> m</label>
<input type="range" min="0.1" max="1.0" step="0.001" value="0.298"
       oninput="document.getElementById('aperture_val').textContent=this.value">
```
同时滑块实时响应输入显示数值变化。

---

#### P2-3 WebGL GPU 性能警告（3D 可视化页面）

| 字段 | 内容 |
|------|------|
| **位置** | `dss+full+engagement+3d.html` |
| **类别** | 性能 |

**描述：** 浏览器控制台输出 WebGL 驱动警告：
```
[WebGL-0x55dc02538000] GL Driver Message (OpenGL, Performance, GL_CLOSE_PATH_NV, High):
  GPU stall due to ReadPixels
```

这是 `glReadPixels()` 调用导致的同步 GPU-CPU 滞留，在集成 GPU 上可能导致动画帧率下降。

**改进意见：**
- 减少 `ReadPixels` 调用频率（如果需要用于后处理）
- 使用 `requestAnimationFrame` 替代定时器驱动的读取操作
- 页面加载时检测帧率，低于 20fps 时提示用户降低渲染质量

---

#### P2-4 门户无响应式布局适配

| 字段 | 内容 |
|------|------|
| **位置** | `dss_portal.html` + 各仪表盘 |
| **类别** | 兼容性 · 体验 |

**描述：** 设置视口为 375×812（iPhone 尺寸）后，门户布局仍为桌面三列网格，卡片文本在窄屏上被截断或溢出不换行。各仪表盘的 canvas 可视化在窄屏上也无法正常缩放。

**改进意见：**
- 添加 CSS `@media (max-width: 768px)` 断点，将 grid 从 3 列切换为 1 列
- 控制区域使用 `flex-wrap: wrap` 允许控件换行
- 各仪表盘的 canvas 添加 `max-width: 100%` 确保不溢出

---

### 🟢 P3 — 低 (Low)

---

#### P3-1 favicon.ico 缺失导致 404

| 字段 | 内容 |
|------|------|
| **位置** | serve.py 根路径 |
| **类别** | 兼容性 · 控制台噪声 |

**描述：** 浏览器自动请求 `/favicon.ico`，服务端返回 404。对功能无影响，但控制台增加一条不必要的错误日志。

**改进意见：**
- 在项目根目录放置一个 16×16 或 32×32 的 favicon.ico
- 或在 HTML 的 `<head>` 中添加 `<link rel="icon" href="data:image/svg+xml,<svg .../>"` 避免 404

---

#### P3-2 门户部分图标按钮缺少无障碍标签

| 字段 | 内容 |
|------|------|
| **位置** | `dss_portal.html` → Emoji 图标导航 |
| **类别** | 无障碍 · WCAG 合规 |

**描述：** 门户卡片使用 Emoji 图标（🛰️🎯📡🔥🌐🔬）作为视觉标识，但屏幕阅读器用户只能听到"卫星""靶心"等 Emoji 描述，无法理解其导航功能。

**改进意见：**
```html
<a href="dss_slice_dashboard.html" aria-label="单目标端到端切片 - 进入仪表盘">
  <span role="img" aria-hidden="true">🛰️</span>
</a>
```

---

#### P3-3 门户在仿真运行前无预计时长提示

| 字段 | 内容 |
|------|------|
| **位置** | `dss_portal.html` → 运行按钮区 |
| **类别** | 用户体验 |

**描述：** 点击"运行仿真"前，用户不知道不同仿真类型（slice 约几秒、cluster/rrdi 约几十秒）的预计耗时。文档提到"姿态求解那一步耗时会比较长"，但用户界面上无此信息。

**改进意见：**
- 在按钮附近添加提示："slice: ~5s / cluster: ~30s / rrdi: ~20s / full: ~15s"
- 或在进度条上标注当前阶段名称（如"正在计算姿态..."）

---

## 代码审查补充项

以下问题源于静态代码分析，非浏览器测试发现，供参考：

### C-1 缺少 requirements.txt

项目依赖 numpy/scipy/matplotlib 但无 `requirements.txt`。添加后可 `pip install -r requirements.txt` 一键安装。

### C-2 VV&A 脚本无退出码

所有 `vva_*.py` 通过 `print()` 输出结果，未使用 `sys.exit(1)` 报告失败。无法通过 `$?` 判断是否通过。

### C-3 无单元测试

30+ 模块的代码库零测试文件（`test_*.py`），所有验证依赖集成级别的 VV&A 脚本。

### C-4 serve.py API 无独立文档

`/api/jobs`、`/api/run`、`/api/progress`、`/api/result` 端点仅在代码注释中有说明。建议添加 `API.md`。

---

## 改进优先级路线图

| 优先级 | 问题 | 改动量 | 预期效果 |
|--------|------|--------|----------|
| 🔴 P0 | P0-1 + P0-2 | ~10 行 Python + ~30 行 JS | 自定义实验从"完全不可用"变为"正常工作" |
| 🟠 P1 | P1-1 + P1-2 + P1-3 | ~5 行 Python + ~40 行 HTML/JS | 消除新手困惑，双模式体验一致 |
| 🟡 P2 | P2-1 → P2-4 | ~100 行 CSS + ~20 行 HTML | 数据展示更清晰，移动端可用 |
| 🟢 P3 | P3-1 → P3-3 | ~10 行 HTML | 控制台干净，无障碍提升 |

---

## 总结

该平台**物理仿真引擎和可视化回放功能已相当成熟**——6 个仪表盘在 HTTP 模式下全部正常加载，Play/Reset 动画流程正确，Canvas 图表渲染完整，预计算数据完备，嵌入式 fallback 数据可靠。

**核心断裂点**在于 `serve.py` 缺少一行 `sys.path.insert` 将 `stage4_dss_disc/source/` 加入模块搜索路径，导致浏览器端的"自定义实验"（参数调节→在线仿真→实时结果）功能链完全阻断。该问题修复成本极低（一行代码），一旦修复，整个平台的功能闭环即可打通。

次要改进集中在**前端信息传达**（参数标签、错误反馈、仿真类型选择状态）和**双模式一致性**（file:// 下的 fetch 错误处理），属于用户体验打磨，不影响核心仿真能力。

---

*文档编号: DSS-ISSUES-REVIEW-002 · 基于 2026-06-02 实际浏览器自动化测试生成*
