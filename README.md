# CodeTrace

**CodeTrace** 是一个基于代码提交序列的编程知识追踪平台。它将 GitHub 仓库中的 commit、pull request、issue 和代码变更映射为知识点交互序列，使用 DKT、SAKT 与特征基线预测知识点掌握概率，并通过 FastAPI 与 Streamlit 输出可解释、可回溯的能力诊断报告。

> 算法层参考 [pykt-team/pykt-toolkit](https://github.com/pykt-team/pykt-toolkit) 的 DKT/SAKT 交互序列建模思路；应用层参考 [Justinvcj/Adapt_Code](https://github.com/Justinvcj/Adapt_Code) 的“掌握度更新 + 薄弱项推荐 + 证据反馈”闭环。本项目代码为独立实现，不复制上游代码。

## 核心能力

- **代码行为数据管道**：GitHub REST 采集 commit、PR、issue、文件路径、语言与增删行；统一去重、缺失处理、模块统计与按时间切分。
- **知识点序列构造**：8 个编程知识维度，基于路径、标题、正文与事件语义进行可审计映射；每条样本保留命中词与 GitHub 证据链接。
- **知识追踪建模**：PyTorch DKT、SAKT，以及 scikit-learn 逻辑回归、LightGBM 特征基线。
- **统一评测与校准**：AUC、F1、准确率、ECE、Brier、Log Loss；在验证集拟合 Platt 校准并在测试集评估。
- **诊断与增量预测**：输出知识点掌握概率、能力雷达数据、学习曲线、薄弱项列表与对应行为证据。
- **服务与可视化**：FastAPI 批量训练、仓库导入、增量预测接口；Streamlit 模型版本、训练进度与诊断报告。
- **双数据库模式**：本地默认 SQLite，Docker Compose 默认 PostgreSQL，共用 SQLAlchemy 数据模型。

## 系统结构

```mermaid
flowchart LR
    GH[GitHub REST API] --> COL[采集与规范化]
    DEMO[离线演示数据] --> COL
    COL --> FEAT[行为特征与模块分布]
    COL --> MAP[行为 → 知识点映射]
    FEAT --> DS[时间切分与序列样本]
    MAP --> DS
    DS --> DKT[DKT / SAKT]
    DS --> BASE[Logistic / LightGBM]
    DKT --> REG[模型版本与校准]
    BASE --> REG
    REG --> API[FastAPI]
    DB[(PostgreSQL / SQLite)] <--> API
    API --> UI[Streamlit 控制台]
    API --> INC[增量预测与证据]
```

## 快速开始

### 方式一：Docker Compose（PostgreSQL）

```bash
docker compose up --build
```

- 控制台：<http://localhost:8501>
- API 文档：<http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/health>

首次启动会自动导入离线演示数据，并在可用依赖下训练 `logistic`、`lightgbm`、`dkt`、`sakt`，因此无需 GitHub Token 即可看到完整页面。

### 方式二：本地 Python

需要 Python 3.11+。

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env

# 终端 1
codetrace serve --port 8000

# 终端 2
streamlit run src/codetrace/dashboard/app.py --server.port 8501
```

也可不启动控制台，直接使用命令行：

```bash
codetrace demo
codetrace train --models logistic,lightgbm,dkt,sakt --epochs 8
codetrace diagnose lin.wei
codetrace import-github owner/repository --commits 80 --pulls 40 --issues 40
```

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CODETRACE_DATABASE_URL` | `sqlite:///./data/local/codetrace.db` | SQLAlchemy URL；Compose 使用 PostgreSQL |
| `CODETRACE_ARTIFACT_DIR` | `./artifacts` | 模型产物目录 |
| `CODETRACE_BOOTSTRAP_DEMO` | `true` | 首次启动是否自动导入并训练演示数据 |
| `CODETRACE_API_KEY` | 空 | 设置后，写接口要求 `X-API-Key` |
| `CODETRACE_API_URL` | `http://localhost:8000` | Streamlit 访问 API 的地址 |
| `GITHUB_TOKEN` | 空 | 可选；提高 GitHub API 限额 |
| `CODETRACE_CORS_ORIGINS` | 本地 Streamlit 地址 | 逗号分隔的跨域来源 |

## 数据管道

### 1. 采集与规范化

`GitHubClient` 采集以下数据：

| 来源 | 提取字段 |
|---|---|
| Commit | SHA、作者、时间、消息、增删行、文件列表、父提交数 |
| Pull Request | 编号、作者、创建/关闭/合并时间、状态、标题、正文、标签、变更文件 |
| Issue | 编号、作者、创建/关闭时间、状态、标题、正文、标签 |

规范化阶段按 `(repository, source, external_id)` 去重；空作者填充 `unknown`，空标题生成可追踪占位符，负数指标截断为 0，缺失语言填充 `unknown`。处理统计保存在仓库的 `quality_report` 中。

### 2. 行为特征

每条行为提取 22 个不依赖全局拟合的特征：

- 规模：增删行对数、总变更对数、文件数对数、单文件 churn、增删比例；
- 内容：测试/源码/文档/配置文件比例、是否包含测试；
- 语义：PR、issue、commit、fix、feature、revert、merge；
- 时间：小时与星期的周期编码。

模块分布按首个目录桶统计，测试目录归并为 `tests`。

### 3. 行为到知识点

内置 8 个知识点：

1. Python 基础
2. 数据结构
3. 算法与复杂度
4. 后端与 API
5. 数据库与存储
6. 测试与调试
7. 机器学习建模
8. 工程协作

映射通过路径关键词（权重 2.0）、标题/正文/标签关键词（权重 1.1）与事件先验打分。每条行为默认取最高置信度的单个知识点，避免同一事件派生多个交互时产生同事件标签泄漏，并保留：

- `matched_terms`：命中的映射依据；
- `mapping_confidence`：映射置信度；
- `label_reason`：成败标签依据；
- `evidence_url`：GitHub 原始记录链接。

### 4. 成败标签

标签只使用事件自身可观察信息：

- PR `merged` → 成功；`closed` 未合并 → 失败；仍 `open` → 未完成；
- issue `closed` → 完成；`open` → 未完成；
- commit 被回滚或标题为 revert → 失败；其他已完成提交 → 成功。

规则在变更文件中显式维护，并在诊断证据中展示依据，避免“不可解释标签”。

### 5. 时间切分与防泄漏

- 交互按时间戳排序后，以全局时间分位点切分 70% / 15% / 15%；
- 切分边界只依赖时间，不依赖标签或模型输出；
- 基线特征的 `prior_*`、`skill_*` 与 EMA 仅使用该样本之前的历史；
- 神经网络在位置 `t` 只使用 `t-1` 及之前的题目和结果；
- 校准器只在验证集拟合，测试集保持完全留出；
- 验证集或测试集为空时直接拒绝训练，不回退到随机切分或测试集。

## 模型与评测

### DKT

将题目索引与结果合并为交互嵌入，经单层 LSTM 学习知识状态，再输出所有知识点的下一题成功概率。训练时严格移位输入与目标，避免看到当前结果。

### SAKT

历史交互作为 key/value，目标知识点作为 query，使用因果掩码的多头注意力与两层前馈网络。推理时以 8 个知识点分别作为 query，对完整历史做注意力汇聚。

### 特征基线

基线输入为行为特征、学习历史统计与知识点 one-hot，包含：

- 历史尝试次数与成功率；
- 当前知识点尝试次数、成功率与 EMA 掌握度；
- 距最近活动与最近同知识点活动的天数。

逻辑回归使用标准化流水线；LightGBM 使用浅层树与子采样控制过拟合。

### 指标

- AUC：排序能力；
- F1：默认阈值 0.5；
- ECE：10 桶期望校准误差；
- Brier / Log Loss：概率质量；
- 综合选择分：`AUC + 0.08*F1 - 0.30*ECE - 0.08*Brier`。

## API

启动后访问 `/docs` 查看完整 OpenAPI。主要接口：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 服务、数据库与模型状态 |
| GET | `/api/v1/catalog` | 知识点目录 |
| GET | `/api/v1/stats` | 数据资产与切分统计 |
| POST | `/api/v1/repositories/demo/import` | 导入离线演示数据 |
| POST | `/api/v1/repositories/import` | 导入 GitHub 仓库 |
| GET | `/api/v1/events` | 查询行为证据 |
| POST | `/api/v1/training/runs` | 创建后台训练任务 |
| GET | `/api/v1/training/runs/{id}` | 查询训练进度与指标 |
| GET | `/api/v1/models/compare` | 模型指标对比 |
| POST | `/api/v1/models/{id}/activate` | 切换启用模型 |
| GET | `/api/v1/learners/{actor}/diagnosis` | 学习者诊断报告 |
| GET | `/api/v1/learners/{actor}/evidence` | 按知识点查询行为证据 |
| POST | `/api/v1/predictions/incremental` | 增量行为预测 |

增量预测示例：

```bash
curl -X POST http://localhost:8000/api/v1/predictions/incremental \
  -H "Content-Type: application/json" \
  -d '{
    "actor": "lin.wei",
    "events": [
      {
        "source": "pull_request",
        "external_id": "pr-901",
        "actor": "lin.wei",
        "event_type": "pull_request_merged",
        "occurred_at": "2026-01-15T10:00:00Z",
        "title": "feat: add FastAPI endpoint validation",
        "files": ["src/api/routes.py", "tests/test_api.py"],
        "status": "merged",
        "evidence_url": "https://github.com/example/repo/pull/901"
      }
    ]
  }'
```

## 项目结构

```text
CodeTrace/
├── src/codetrace/
│   ├── api/                 # FastAPI 应用
│   ├── dashboard/           # Streamlit 控制台
│   ├── models/              # DKT、SAKT、基线、数据准备与指标
│   ├── pipeline/            # GitHub 采集、特征、映射、切分与演示数据
│   ├── services/            # 导入、训练编排与诊断
│   ├── storage/             # SQLAlchemy 模型与数据仓库
│   ├── catalog.py           # 知识点目录
│   ├── config.py            # 环境配置
│   ├── domain.py            # 领域对象
│   ├── schemas.py           # API 契约
│   └── cli.py               # 命令行入口
├── tests/                   # 管道、指标、模型与服务测试
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.dashboard
└── pyproject.toml
```

## 测试

```bash
pytest
ruff check src tests
```

测试使用临时 SQLite 数据库与 `httpx.MockTransport`，不访问真实 GitHub。

## 设计说明

- 公开仓库主要体现个人对项目的贡献，但协作仓库中的 commit/PR/issue 会受团队分工影响；能力画像应结合行为证据阅读。
- 当前标签是显式启发式规则，不等价于真实测验成绩。接入课程作业、代码评审结论或测试通过结果后，可替换 `infer_event_correctness` 并保持其余管道不变。
- 模型产物包含 Python pickle（基线）或 `torch.save` 字典（神经模型）。API 只加载本服务训练生成的本地产物，不接收外部任意模型文件。
- 生产部署应限制 GitHub Token 权限、启用 API Key、为 PostgreSQL 配置独立凭据，并在反向代理层启用 HTTPS 与访问日志。

## License

MIT

