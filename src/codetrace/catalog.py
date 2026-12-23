from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class KnowledgePoint:
    id: str
    name: str
    name_zh: str
    category: str
    color: str
    description: str
    path_keywords: tuple[str, ...]
    text_keywords: tuple[str, ...]
    recommendation: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


KNOWLEDGE_POINTS: tuple[KnowledgePoint, ...] = (
    KnowledgePoint(
        id="python_fundamentals",
        name="Python Fundamentals",
        name_zh="Python 基础",
        category="language",
        color="#2563EB",
        description="Python syntax, typing, functions, packaging and idiomatic utilities.",
        path_keywords=("python", "typing", "utils", "package", "pyproject", "requirements"),
        text_keywords=("python", "refactor", "typing", "function", "package", "依赖"),
        recommendation="通过小型重构任务练习类型标注、模块拆分与边界条件处理。",
    ),
    KnowledgePoint(
        id="data_structures",
        name="Data Structures",
        name_zh="数据结构",
        category="core",
        color="#0D9488",
        description="Arrays, maps, trees, graphs, queues and representation trade-offs.",
        path_keywords=("tree", "graph", "heap", "queue", "stack", "linked", "trie"),
        text_keywords=(
            "data structure",
            "tree",
            "graph",
            "heap",
            "queue",
            "stack",
            "trie",
            "数据结构",
        ),
        recommendation="补一组树/图遍历与哈希结构选择练习，并记录复杂度取舍。",
    ),
    KnowledgePoint(
        id="algorithms",
        name="Algorithms & Complexity",
        name_zh="算法与复杂度",
        category="core",
        color="#D97706",
        description="Search, sorting, dynamic programming, greedy methods and complexity analysis.",
        path_keywords=("algorithm", "dp", "sort", "search", "scheduler", "planner"),
        text_keywords=(
            "algorithm",
            "complexity",
            "dynamic programming",
            "sort",
            "search",
            "算法",
            "复杂度",
        ),
        recommendation="从一个可验证的 DP 或图搜索题开始，先写复杂度说明再实现。",
    ),
    KnowledgePoint(
        id="backend_api",
        name="Backend & APIs",
        name_zh="后端与 API",
        category="application",
        color="#7C3AED",
        description="HTTP services, validation, authentication, routing and service boundaries.",
        path_keywords=("api", "route", "router", "endpoint", "server", "service", "controller"),
        text_keywords=("api", "endpoint", "fastapi", "request", "response", "auth", "接口", "服务"),
        recommendation="围绕一个接口补齐输入校验、错误码与契约测试，重点检查幂等性。",
    ),
    KnowledgePoint(
        id="databases",
        name="Databases & Storage",
        name_zh="数据库与存储",
        category="application",
        color="#DC2626",
        description="Schema design, SQL, indexes, transactions, caching and data access layers.",
        path_keywords=("db", "database", "migration", "schema", "model", "sql", "repository"),
        text_keywords=(
            "sql",
            "postgres",
            "database",
            "index",
            "migration",
            "transaction",
            "数据库",
            "迁移",
        ),
        recommendation="针对一个慢查询设计索引与迁移脚本，并验证事务边界。",
    ),
    KnowledgePoint(
        id="testing_debugging",
        name="Testing & Debugging",
        name_zh="测试与调试",
        category="quality",
        color="#059669",
        description=(
            "Automated tests, edge cases, observability, debugging and regression prevention."
        ),
        path_keywords=("test", "tests", "spec", "debug", "fixture", "mock"),
        text_keywords=(
            "test",
            "bug",
            "fix",
            "regression",
            "pytest",
            "mock",
            "调试",
            "修复",
            "测试",
        ),
        recommendation="为最近的缺陷补一个最小复现测试，再覆盖边界输入和错误路径。",
    ),
    KnowledgePoint(
        id="ml_modeling",
        name="ML Modeling",
        name_zh="机器学习建模",
        category="ai",
        color="#DB2777",
        description="Feature engineering, model training, evaluation, calibration and inference.",
        path_keywords=("model", "train", "predict", "feature", "ml", "neural", "metric"),
        text_keywords=(
            "model",
            "training",
            "predict",
            "feature",
            "pytorch",
            "lightgbm",
            "auc",
            "training",
            "模型",
            "训练",
            "评测",
        ),
        recommendation="复核一次训练的数据切分与评估指标，并补充校准误差和基线对比。",
    ),
    KnowledgePoint(
        id="engineering_workflow",
        name="Engineering Workflow",
        name_zh="工程协作",
        category="practice",
        color="#475569",
        description="Version control, issue/PR workflow, CI, containers and reproducible delivery.",
        path_keywords=("docker", "github", "workflow", "ci", "deploy", "readme", "config"),
        text_keywords=(
            "docker",
            "ci",
            "merge",
            "release",
            "deploy",
            "issue",
            "pull request",
            "部署",
            "容器",
            "协作",
        ),
        recommendation="打通一个小型 PR 的评审、自动化检查与可复现部署流程。",
    ),
)

KNOWLEDGE_BY_ID: dict[str, KnowledgePoint] = {item.id: item for item in KNOWLEDGE_POINTS}
SKILL_IDS: tuple[str, ...] = tuple(item.id for item in KNOWLEDGE_POINTS)
SKILL_TO_INDEX: dict[str, int] = {skill_id: idx for idx, skill_id in enumerate(SKILL_IDS)}


def knowledge_catalog() -> list[dict[str, object]]:
    return [item.to_dict() for item in KNOWLEDGE_POINTS]


def skill_index(skill_id: str) -> int:
    return SKILL_TO_INDEX[skill_id]
