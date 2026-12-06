# 本地模型工作台（LLM Studio）

一个零依赖的本地大模型 Web 工作台：Node.js 控制台 + llama.cpp / llama-server 后端，界面全中文，支持本地模型与云端 API 两套通路。所有会话数据只保存在本机。

![图标](assets/llm-studio.png)

## 功能

- **多后端管理**：扫描 LM Studio 后端目录、自定义任意 `llama-server.exe`，按加速架构分组，可选模型自动匹配后端
- **模型管理**：扫描本地 GGUF 模型目录，支持双文件模型、自定义模型路径
- **对话界面**：微信式左右气泡、Markdown 渲染、思考过程折叠、流式输出与 token 统计
- **提示词预设**：多套 System 提示词，每个模型记住自己用的预设，跨设备共享
- **采样预设**：温度 / top_p / min_p 等参数预设，一键套用
- **工具调用**：内置工具 + MCP 工具，自动路由与调用前确认
- **小说阅读**：导入 txt / md，检索 + 边读边聊
- **云端 API**：可配置多家供应商，本地 / 云端随时切换
- **界面定制**：多套主题、自定义头像、字号与布局调节

## 快速开始

### 环境

- Node.js 18+（无需 npm install，控制台零依赖）
- 一个可用的 llama-server 后端（LM Studio 或自行编译的 llama.cpp）
- 本地 GGUF 模型（可选；只用云端 API 则不需要）

### 启动

Windows 下双击：

- `启动LLM-Studio.bat` —— 仅本机访问 `http://127.0.0.1:8765/`
- `启动LLM-Studio-局域网.bat` —— 手机 / 平板同 Wi-Fi 访问

也可手动运行：

```bash
node server.js
```

打开浏览器访问 `http://127.0.0.1:8765/`。

### 配置

首次使用：把 `config.example.json` 复制为 `config.json`，然后按需填写：

- `engines`：后端可执行文件路径（可多个）
- `model` / `modelDirs`：GGUF 模型文件与扫描目录
- `providers`：云端供应商（API Key 留空表示免 Key 或不启用）
- `ctx` / `ngl` / `kvType` 等：推理参数

也可以在网页界面里直接改，配置会自动写回 `config.json`。

> ⚠️ `config.json` 含本机路径与 API Key，已被 `.gitignore` 排除，不会进入仓库。

## 目录结构

| 文件 | 说明 |
|---|---|
| `index.html` | 前端单页应用（界面与交互逻辑） |
| `server.js` | Node 控制台服务：代理、模型/后端管理、工具调用、配置读写 |
| `novel.js` | 小说阅读与检索 |
| `voice.js` | 语音合成 / 识别 |
| `mcp-client.js` | MCP 工具客户端 |
| `scripts/` | 辅助脚本（语音模型处理等） |
| `assets/` | 图标 |
| `docs/` | 文档 |

## 注意事项

- 后端是启动参数驱动的：改上下文长度 / 模型 / 采样相关启动参数后，需重启后端才生效
- 后端进程会占用显存；如需用显卡做别的（如视频处理），请先在面板里卸载模型
- 本项目为个人使用习惯定制，配置路径需按你的机器调整

## License

仅供个人学习与使用。
