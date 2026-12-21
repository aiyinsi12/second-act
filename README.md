# ActFrist 学习与备考助手

ActFrist 支持资料导入、引用问答、五题练习、自动批改和错题复习。

## 环境要求

- Windows、Python 3.12、uv、Node.js 22 及 npm。
- Docker Desktop，启用 Docker Compose。
- Windows 桌面版 Ollama 和 Microsoft Visual C++ 2015–2022 x64 运行库。
- 完整的本地检索、重排及查询分类模型文件。

后端使用 FastAPI，前端使用 React、TypeScript 和 Vite。Docker Compose 提供 MySQL、Redis、Milvus 及其依赖服务。

## 模型与配置

### 配套模型清单

项目已包含约 409 MB 的已训练查询分类模型，位于 `models\bert_query_classifier`。从项目压缩包完整解压后保留该目录，无需重新下载或训练分类器。

默认以项目内的 `models` 为模型根目录。以项目解压到 `D:\ActFrist2.0` 为例，完整路径为 `D:\ActFrist2.0\models`；其他公开模型按下表准备，目录名称需与表中一致。

| 模型 | 用途与获取位置 | 本地目录 |
| --- | --- | --- |
| BGE-M3 | 向量及稀疏检索；下载 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) 完整模型目录 | `models\bge-m3` |
| BGE Reranker Large | 检索结果重排；下载 [BAAI/bge-reranker-large](https://huggingface.co/BAAI/bge-reranker-large) 完整模型目录 | `models\bge-reranker-large` |
| 查询分类 BERT | 已随项目提供，用于区分“通用知识”和“专业咨询” | `models\bert_query_classifier` |
| 中文基础 BERT | 随包分类器已含 `vocab.txt`，无需额外下载；更换为缺少该词表的分类器时，下载 [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese) 完整模型目录 | `models\bert-base-chinese`（按需） |
| Qwen3.5 4B | 本地问答与练习生成；通过 [Ollama 模型库](https://ollama.com/library/qwen3.5:4b) 获取 `qwen3.5:4b` | 由桌面 Ollama 管理，与上述模型根目录分开配置 |

云端生成模式仍需本地检索、重排和分类模型。分类器已经随包提供，BGE-M3 和重排模型仍需自行下载；应用运行时离线读取这些模型，安装脚本不会自动下载它们。

### 下载公开模型

安装 uv 后，在可访问 Hugging Face 的机器上执行以下 PowerShell 命令。将第一行替换为实际解压路径；`--local-dir` 将模型保存到项目的 `models` 目录，命令用法见 [Hugging Face CLI 文档](https://huggingface.co/docs/huggingface_hub/guides/cli)。

```powershell
Set-Location 'D:\ActFrist2.0'
$ActFristModels = Join-Path (Get-Location).Path 'models'
uvx hf download BAAI/bge-m3 --local-dir (Join-Path $ActFristModels 'bge-m3')
uvx hf download BAAI/bge-reranker-large --local-dir (Join-Path $ActFristModels 'bge-reranker-large')
```

随包分类器已有完整词表，不需要执行下面的命令。仅在更换后的分类器目录未包含 `vocab.txt` 时，额外下载中文基础 BERT：

```powershell
uvx hf download google-bert/bert-base-chinese --local-dir (Join-Path $ActFristModels 'bert-base-chinese')
```

目标机器不便联网时，可在其他机器下载完成，再将完整模型目录复制过去。保留原有子目录、权重分片和配置文件，避免只复制模型页面或 Git LFS 指针文件。

### 下载解压后的分类模型检查

完整解压项目压缩包后，检查以下五个文件均位于 `models\bert_query_classifier` 内。保留它们的相对位置，不要将权重单独移到项目根目录，或额外嵌套一层同名目录。

- `models\bert_query_classifier\config.json`：与已训练权重对应的二分类模型配置。
- `models\bert_query_classifier\model.safetensors`：已训练权重。
- `models\bert_query_classifier\vocab.txt`：中文词表。
- `models\bert_query_classifier\tokenizer_config.json`：分词器配置。
- `models\bert_query_classifier\special_tokens_map.json`：特殊标记配置。

该模型的类别索引与程序一致：`0` 为“通用知识”，`1` 为“专业咨询”。普通 `bert-base-chinese` 不能代替已训练好的二分类权重。随包的词表和分词器配置已经齐全，分类推理可直接离线读取此目录。

打包上传时，将整个项目文件夹连同上述五个实际文件一起压缩；下载者完整解压即可保留正确位置。BGE-M3、重排模型和 Ollama 生成模型仍按前面的清单准备。

### 检查文件并配置路径

- 每个 Hugging Face 模型目录均应保留 `config.json`、完整权重和配套分词器；权重分片索引中引用的文件必须齐全。
- `bge-m3` 还需保留 `sparse_linear.pt`、`colbert_linear.pt`，以及模型仓库中的分词器文件和模块配置。
- 默认目录下，分类器配置路径为 `D:\ActFrist2.0\models\bert_query_classifier\config.json`，避免多嵌套一层目录。
- 首次安装直接运行 `.\setup.ps1`，默认使用项目内的 `models`，并在生成的 `.env` 中配置模型路径。
- 如使用其他模型根目录，例如 `D:\Models\ActFrist`，需将随包的 `bert_query_classifier` 整个目录以及已准备的 BGE 模型目录一并放入该根目录，再运行 `.\setup.ps1 -ModelsDir 'D:\Models\ActFrist'`。
- 已有 `.env` 时，安装脚本会保留既有配置。更换位置后需将其中的 `MODELS_DIR` 改为实际模型根目录，例如 `MODELS_DIR=D:/ActFrist2.0/models` 或 `MODELS_DIR=D:/Models/ActFrist`，然后重新启动项目；不要把它设置为单独的 `bert_query_classifier` 子目录。

运行安装脚本前启动 Docker Desktop 和桌面 Ollama。Ollama 的模型存储位置应与安装参数 `-OllamaModelsDir` 一致，默认位置为 `D:\Work\ollama\models`。生成模型默认为 `qwen3.5:4b`，可先执行 `ollama pull qwen3.5:4b`；已下载时安装命令加 `-SkipModelPull`。

安装脚本根据 `.env.example` 创建本地 `.env` 并生成服务密码。

## 安装与启动

先完成前面的公开模型下载，启动 Docker Desktop 和桌面 Ollama，然后在 PowerShell 中执行。将第一行替换为项目实际解压位置：

```powershell
Set-Location 'D:\ActFrist2.0'
.\setup.ps1
.\start.ps1 -SkipModelPull
```

已安装生成模型时，安装命令可加 `-SkipModelPull`。安装完成后，日常启动使用 `.\start.ps1 -SkipModelPull`。

访问地址：`http://127.0.0.1:8765/`。模型设置页面为 `http://127.0.0.1:8765/#settings`，可配置本地、云端或本地优先模式；云端模式需填写自己的 API Key。

停止项目：

```powershell
.\stop.ps1
```

## 构建与测试

安装依赖后可执行：

```powershell
npm --prefix frontend run build
npm --prefix frontend test
.\.venv\Scripts\python.exe -m pytest backend
```

后端测试需要完成本地配置并启动对应的数据库等依赖服务。

## 项目目录

- `backend`：后端源码、测试及 Python 依赖清单。
- `frontend`：界面源码、样式和前端构建配置。
- `scripts`：环境初始化、进程管理、数据迁移与离线数据工具。
- `samples`：初始化导入及测试使用的示例数据。
- `models\bert_query_classifier`：随项目提供的已训练分类权重及配套分词器。

## 延伸阅读与学习资源

### 核心参考项目

- [DeerFlow 2.0](https://github.com/bytedance/deer-flow.git)
- [OpenSandbox](https://github.com/opensandbox-group/OpenSandbox.git)

### 加餐资源

1. [Hello Agent](https://github.com/datawhalechina/how-agentic.git)
2. [Learn-Claude-Code：Harness + Loop](https://github.com/shareAI-lab/learn-claude-code)
3. [PI-Agent](https://dg-ai-notes.pages.dev/modules/ch01-overview/)
4. [Mattpocock Skills 中英文工程范式](https://github.com/vinvcn/mattpocock-skills-zh-CN)
