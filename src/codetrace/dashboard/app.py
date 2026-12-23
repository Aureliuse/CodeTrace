from __future__ import annotations

import html
import os
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("CODETRACE_API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("CODETRACE_API_KEY", "")
RADAR_LABELS = {
    "python_fundamentals": "Python",
    "data_structures": "数据结构",
    "algorithms": "算法",
    "backend_api": "API",
    "databases": "数据库",
    "testing_debugging": "测试",
    "ml_modeling": "机器学习",
    "engineering_workflow": "协作",
}


class ApiClient:
    def __init__(self, base_url: str = API_URL, api_key: str = API_KEY):
        self.base_url = base_url
        self.headers = {"X-API-Key": api_key} if api_key else {}

    def get(self, path: str, **kwargs: Any) -> Any:
        response = httpx.get(
            f"{self.base_url}{path}",
            headers=self.headers,
            timeout=60,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()

    def post(self, path: str, **kwargs: Any) -> Any:
        response = httpx.post(
            f"{self.base_url}{path}",
            headers=self.headers,
            timeout=120,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()


api = ApiClient()

st.set_page_config(
    page_title="CodeTrace | 编程能力追踪",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
      --ink: #172033;
      --muted: #667085;
      --line: #dde2e9;
      --paper: #ffffff;
      --canvas: #f5f6f8;
      --teal: #0f766e;
      --teal-soft: #dff3ef;
      --amber: #b45309;
      --red: #b42318;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stSidebar"] { background: #141b2d; border-right: 1px solid #27314a; }
    [data-testid="stSidebar"] * { color: #e8edf5; }
    [data-testid="stSidebar"] .stRadio label { padding: 5px 0; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #cbd5e1; }
    .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1500px; }
    [data-testid="stHeader"] { background: transparent; height: 0; min-height: 0; }
    [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
    h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
    h1 { font-size: 1.75rem !important; line-height: 1.2 !important; }
    h2 { font-size: 1.15rem !important; margin-top: 0.3rem !important; }
    h3 { font-size: 1rem !important; }
    .ct-topline {
      display: flex; align-items: center; justify-content: space-between;
      border-bottom: 1px solid var(--line); padding-bottom: 14px; margin-bottom: 18px;
    }
    .ct-brand { display: flex; align-items: center; gap: 12px; }
    .ct-mark {
      width: 38px; height: 38px; display: grid; place-items: center;
      background: var(--ink); color: white; border-radius: 7px;
      font-weight: 750; font-size: 14px; border-bottom: 3px solid var(--teal);
    }
    .ct-title { font-weight: 730; font-size: 19px; line-height: 1.1; color: var(--ink); }
    .ct-subtitle { color: var(--muted); font-size: 12px; margin-top: 3px; }
    .ct-health { color: #166534; background: #e7f6ec; border: 1px solid #b8dfc5;
      padding: 5px 10px; border-radius: 999px; font-size: 12px; font-weight: 650; }
    .ct-health.offline { color: #991b1b; background: #feeceb; border-color: #f5c2bd; }
    [data-testid="stMetric"] {
      background: var(--paper); border: 1px solid var(--line); border-radius: 7px;
      padding: 14px 16px; box-shadow: none;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: 12px; }
    [data-testid="stMetricValue"] { color: var(--ink); font-size: 26px; font-weight: 720; }
    [data-testid="stExpander"], [data-testid="stForm"] {
      background: var(--paper); border: 1px solid var(--line); border-radius: 7px;
    }
    .stButton > button, .stFormSubmitButton > button {
      border-radius: 6px; border: 1px solid #c7ced9; font-weight: 650;
    }
    [data-testid="stBaseButton-primary"] {
      background: var(--teal) !important; border-color: var(--teal) !important;
      color: white !important;
    }
    .ct-section-label {
      color: var(--muted); text-transform: uppercase; font-size: 11px;
      font-weight: 700; margin: 16px 0 8px;
    }
    .ct-skill-row {
      background: white; border: 1px solid var(--line); border-radius: 7px;
      padding: 11px 13px; margin-bottom: 8px;
    }
    .ct-skill-head { display: flex; justify-content: space-between; gap: 12px;
      font-size: 13px; font-weight: 680; margin-bottom: 7px; }
    .ct-skill-meta { color: var(--muted); font-size: 11px; margin-top: 6px; }
    .ct-bar { height: 6px; background: #e9edf2; border-radius: 999px; overflow: hidden; }
    .ct-bar > span { display: block; height: 100%; border-radius: 999px; }
    .ct-badge { display: inline-block; font-size: 11px; font-weight: 650; padding: 2px 7px;
      border-radius: 4px; background: #eef2f6; color: #475467; }
    .ct-badge.ok { background: #e7f6ec; color: #166534; }
    .ct-badge.fail { background: #feeceb; color: #991b1b; }
    .ct-note { color: var(--muted); font-size: 12px; line-height: 1.5; }
    .ct-divider { border-top: 1px solid var(--line); margin: 18px 0 12px; }
    code { color: #0f5b56; }
    @media (max-width: 760px) {
      .block-container { padding-top: 1rem; padding-left: 1rem; padding-right: 1rem; }
      .ct-subtitle { display: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_percent(value: float | None) -> str:
    return "—" if value is None else f"{(value or 0) * 100:.1f}%"


def chart_layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=32, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#344054", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="#172033", font_color="white"),
    )
    return fig


def render_topline(health: dict[str, Any] | None) -> None:
    if health:
        database = html.escape(str(health.get("database", "")))
        status_markup = f'<span class="ct-health">服务在线 · {database}</span>'
    else:
        status_markup = '<span class="ct-health offline">API 离线</span>'
    st.markdown(
        f"""
        <div class="ct-topline">
          <div class="ct-brand">
            <div class="ct-mark">CT</div>
            <div>
              <div class="ct-title">CodeTrace</div>
              <div class="ct-subtitle">基于开发行为序列的编程能力追踪</div>
            </div>
          </div>
          {status_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mastery_rows(items: list[dict[str, Any]], limit: int | None = None) -> None:
    selected = items[:limit] if limit else items
    if not selected:
        st.markdown('<div class="ct-note">当前没有低于阈值的知识点。</div>', unsafe_allow_html=True)
        return
    for item in selected:
        mastery = float(item.get("mastery", 0))
        color = "#b42318" if mastery < 0.45 else "#b45309" if mastery < 0.60 else "#0f766e"
        bar_style = f"width:{mastery * 100:.1f}%;background:{color}"
        attempts = item.get("attempts", 0)
        recommendation = html.escape(str(item.get("recommendation", "")))
        name = html.escape(str(item.get("name_zh") or item.get("name") or item.get("skill_id")))
        st.markdown(
            f"""
            <div class="ct-skill-row">
              <div class="ct-skill-head">
                <span>{name}</span><span>{mastery * 100:.1f}%</span>
              </div>
              <div class="ct-bar"><span style="{bar_style}"></span></div>
              <div class="ct-skill-meta">{attempts} 条行为证据 · {recommendation}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_api_error(exc: Exception) -> None:
    st.error(f"无法连接 CodeTrace API：{exc}")
    st.code("codetrace serve --port 8000", language="bash")


def load_health() -> dict[str, Any] | None:
    try:
        return api.get("/health")
    except Exception:
        return None


def diagnosis_page() -> None:
    try:
        learners = api.get("/api/v1/learners")
    except Exception as exc:
        show_api_error(exc)
        return
    if not learners:
        st.info("尚无学习者数据。请在“数据接入”页导入演示数据或 GitHub 仓库。")
        return

    actors = [item["actor"] for item in learners]
    control_a, control_b = st.columns([0.38, 0.62])
    with control_a:
        actor = st.selectbox("学习者", actors, index=0)
    learner_meta = next(item for item in learners if item["actor"] == actor)
    with control_b:
        st.markdown(
            f'<div class="ct-note" style="padding-top:28px">'
            f"{learner_meta['event_count']} 条原始行为 · "
            f"{learner_meta['interaction_count']} 条知识交互 · "
            f"最近活动 {learner_meta['last_seen'][:10]}</div>",
            unsafe_allow_html=True,
        )

    try:
        report = api.get(f"/api/v1/learners/{actor}/diagnosis")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 409:
            st.warning("数据已就绪，但还没有可用模型。请先到“训练与模型”页发起训练。")
            return
        st.error(f"诊断报告加载失败：{exc.response.text}")
        return
    except Exception as exc:
        show_api_error(exc)
        return

    metrics = st.columns(4)
    metrics[0].metric("综合掌握度", format_percent(report["overall_mastery"]))
    metrics[1].metric("薄弱知识点", len(report["weak_items"]))
    metrics[2].metric("已覆盖知识点", f"{report['stats']['skills_practiced']}/8")
    metrics[3].metric("观察成功率", format_percent(report["stats"]["success_rate"]))

    st.markdown('<div class="ct-divider"></div>', unsafe_allow_html=True)
    left, right = st.columns([0.52, 0.48], gap="large")
    with left:
        st.subheader("能力雷达")
        mastery_items = report["mastery"]
        labels = [RADAR_LABELS.get(item["skill_id"], item["name_zh"]) for item in mastery_items]
        values = [float(item["mastery"]) for item in mastery_items]
        radar = go.Figure(
            go.Scatterpolar(
                r=[*values, values[0]],
                theta=[*labels, labels[0]],
                fill="toself",
                fillcolor="rgba(15, 118, 110, 0.16)",
                line=dict(color="#0f766e", width=2.2),
                name="掌握概率",
                hovertemplate="%{theta}: %{r:.1%}<extra></extra>",
            )
        )
        radar.update_layout(
            polar=dict(
                bgcolor="#ffffff",
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    tickvals=[0.25, 0.5, 0.75, 1.0],
                    ticktext=["25", "50", "75", "100"],
                    gridcolor="#e5e9ef",
                    linecolor="#d7dde5",
                ),
                angularaxis=dict(gridcolor="#e5e9ef", linecolor="#d7dde5"),
            ),
            showlegend=False,
            margin=dict(l=56, r=56, t=24, b=24),
            height=370,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, Segoe UI, sans-serif", color="#344054", size=12),
        )
        st.plotly_chart(radar, width="stretch", config={"displayModeBar": False})

    with right:
        st.subheader("优先补齐")
        render_mastery_rows(report["weak_items"], limit=5)
        if report["weak_items"]:
            top = report["weak_items"][0]
            st.markdown(
                f'<div class="ct-note"><b>建议起点：</b>{html.escape(top["recommendation"])}</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="ct-divider"></div>', unsafe_allow_html=True)
    curve_left, curve_right = st.columns([0.64, 0.36], gap="large")
    with curve_left:
        st.subheader("学习曲线")
        curve = pd.DataFrame(report["learning_curve"])
        if not curve.empty:
            figure = go.Figure()
            figure.add_trace(
                go.Scatter(
                    x=curve["step"],
                    y=curve["rolling_success"],
                    mode="lines",
                    name="滚动成功率",
                    line=dict(color="#0f766e", width=2.4),
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=curve["step"],
                    y=curve["mastery_ema"],
                    mode="lines",
                    name="掌握度 EMA",
                    line=dict(color="#d97706", width=2, dash="dot"),
                )
            )
            figure.update_yaxes(range=[0, 1], tickformat=".0%", gridcolor="#e9edf2", zeroline=False)
            figure.update_xaxes(title=None, gridcolor="#eef1f5", zeroline=False)
            st.plotly_chart(
                chart_layout(figure, 300),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.caption("暂无学习序列。")
    with curve_right:
        st.subheader("知识点明细")
        detail = pd.DataFrame(
            [
                {
                    "知识点": item["name_zh"],
                    "掌握度": item["mastery"],
                    "证据数": item["attempts"],
                }
                for item in mastery_items
            ]
        )
        st.dataframe(
            detail,
            hide_index=True,
            width="stretch",
            height=300,
            column_config={
                "掌握度": st.column_config.ProgressColumn(
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=1.0,
                ),
            },
        )

    st.markdown('<div class="ct-divider"></div>', unsafe_allow_html=True)
    st.subheader("行为证据")
    evidence_options = [item["skill_id"] for item in report["mastery"]]
    selected_skill = st.selectbox(
        "选择知识点",
        evidence_options,
        format_func=lambda skill: next(
            item["name_zh"] for item in report["mastery"] if item["skill_id"] == skill
        ),
    )
    records = report["evidence"].get(selected_skill, [])
    if not records:
        st.caption("该知识点尚无直接行为证据。")
    for record in records:
        verdict = "通过 / 完成" if record["correct"] else "未通过 / 未完成"
        badge_class = "ok" if record["correct"] else "fail"
        with st.expander(
            f"{record['occurred_at'][:10]} · {record['title']} · {record['source']}",
            expanded=False,
        ):
            st.markdown(
                f'<span class="ct-badge {badge_class}">{verdict}</span> '
                f'<span class="ct-badge">{html.escape(record["status"])}</span> '
                f'<span class="ct-badge">映射置信度 {record["mapping_confidence"]:.0%}</span>',
                unsafe_allow_html=True,
            )
            st.write(f"模块：`{record['module']}` · 标签依据：`{record['label_reason']}`")
            if record["files"]:
                st.write("变更文件：" + "、".join(f"`{path}`" for path in record["files"]))
            if record["matched_terms"]:
                st.write("命中特征：" + "、".join(f"`{term}`" for term in record["matched_terms"]))
            if record["evidence_url"]:
                st.link_button("查看 GitHub 原始记录", record["evidence_url"])


@st.fragment(run_every=2)
def live_training_panel(run_id: str) -> None:
    try:
        run = api.get(f"/api/v1/training/runs/{run_id}")
    except Exception as exc:
        st.warning(f"任务状态读取失败：{exc}")
        return
    label = {"queued": "排队中", "running": "训练中", "completed": "已完成", "failed": "失败"}.get(
        run["status"], run["status"]
    )
    st.markdown(f"**训练任务 `{run_id}`** · {label}")
    st.progress(min(1.0, max(0.0, float(run["progress"]))), text=f"{run['progress'] * 100:.0f}%")
    stage = run.get("metrics", {}).get("stage")
    if stage:
        st.caption(stage)
    if run["status"] == "failed":
        st.error(run.get("error") or "训练失败")
    if run["status"] == "completed":
        st.success("训练完成。回到模型版本表查看新产物。")


def training_page() -> None:
    try:
        comparison = api.get("/api/v1/models/compare")
        models = api.get("/api/v1/models")
        runs = api.get("/api/v1/training/runs")
        stats = api.get("/api/v1/stats")
    except Exception as exc:
        show_api_error(exc)
        return

    best = comparison["models"][0] if comparison["models"] else None
    active = next((model for model in models if model["is_active"]), None)
    cols = st.columns(4)
    cols[0].metric("模型版本", stats["model_versions"])
    cols[1].metric("训练任务", stats["training_runs"])
    cols[2].metric("最佳测试 AUC", f"{best['auc']:.3f}" if best else "—")
    cols[3].metric("当前启用", active["model_type"].upper() if active else "未启用")

    st.markdown('<div class="ct-divider"></div>', unsafe_allow_html=True)
    st.subheader("发起训练")
    with st.form("training-run-form"):
        c1, c2, c3, c4 = st.columns([1.5, 0.7, 0.7, 0.8])
        selected_models = c1.multiselect(
            "模型",
            ["logistic", "lightgbm", "dkt", "sakt"],
            default=["logistic", "lightgbm", "dkt", "sakt"],
        )
        epochs = c2.number_input("Epochs", min_value=1, max_value=80, value=8)
        batch_size = c3.number_input("Batch size", min_value=4, max_value=256, value=32)
        learning_rate = c4.number_input(
            "Learning rate",
            min_value=0.0001,
            max_value=0.1,
            value=0.003,
            format="%.4f",
        )
        submitted = st.form_submit_button("创建训练任务", type="primary")
    if submitted:
        if not selected_models:
            st.error("至少选择一个模型。")
        else:
            try:
                run = api.post(
                    "/api/v1/training/runs",
                    json={
                        "model_types": selected_models,
                        "epochs": int(epochs),
                        "batch_size": int(batch_size),
                        "learning_rate": float(learning_rate),
                        "seed": 42,
                        "activate_best": True,
                    },
                )
                st.session_state["live_run_id"] = run["id"]
                st.rerun()
            except httpx.HTTPStatusError as exc:
                st.error(f"创建失败：{exc.response.text}")
            except Exception as exc:
                show_api_error(exc)

    if st.session_state.get("live_run_id"):
        st.markdown('<div class="ct-section-label">实时进度</div>', unsafe_allow_html=True)
        live_training_panel(st.session_state["live_run_id"])
    elif runs:
        latest = runs[0]
        st.markdown('<div class="ct-section-label">最近任务</div>', unsafe_allow_html=True)
        live_training_panel(latest["id"])

    st.markdown('<div class="ct-divider"></div>', unsafe_allow_html=True)
    st.subheader("模型对比")
    if not comparison["models"]:
        st.info("尚无模型版本。创建上方训练任务后会生成可比较的模型。")
    else:
        table = pd.DataFrame(
            [
                {
                    "启用": "●" if row["is_active"] else "",
                    "模型": row["name"],
                    "版本": row["version"],
                    "AUC": row["auc"],
                    "F1": row["f1"],
                    "ECE": row["ece"],
                    "Brier": row["brier"],
                    "综合分": row["score"],
                    "模型 ID": row["id"],
                }
                for row in comparison["models"]
            ]
        )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "AUC": st.column_config.NumberColumn(format="%.3f"),
                "F1": st.column_config.NumberColumn(format="%.3f"),
                "ECE": st.column_config.NumberColumn(format="%.3f"),
                "Brier": st.column_config.NumberColumn(format="%.3f"),
                "综合分": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        chart_models = comparison["models"][:10]
        figure = go.Figure()
        figure.add_trace(
            go.Bar(
                name="AUC",
                x=[row["name"] + " · " + row["version"] for row in chart_models],
                y=[row["auc"] for row in chart_models],
                marker_color="#0f766e",
                hovertemplate="%{x}<br>AUC %{y:.3f}<extra></extra>",
            )
        )
        figure.add_trace(
            go.Bar(
                name="F1",
                x=[row["name"] + " · " + row["version"] for row in chart_models],
                y=[row["f1"] for row in chart_models],
                marker_color="#d97706",
                hovertemplate="%{x}<br>F1 %{y:.3f}<extra></extra>",
            )
        )
        figure.add_trace(
            go.Bar(
                name="ECE（越低越好）",
                x=[row["name"] + " · " + row["version"] for row in chart_models],
                y=[row["ece"] for row in chart_models],
                marker_color="#64748b",
                hovertemplate="%{x}<br>ECE %{y:.3f}<extra></extra>",
            )
        )
        figure.update_yaxes(range=[0, 1], gridcolor="#e9edf2")
        figure.update_layout(barmode="group")
        st.plotly_chart(
            chart_layout(figure, 310), width="stretch", config={"displayModeBar": False}
        )

        inactive = [model for model in models if not model["is_active"]]
        if inactive:
            with st.expander("切换启用模型"):
                selected_label = st.selectbox(
                    "模型版本",
                    inactive,
                    format_func=lambda item: (
                        f"{item['name']} · {item['version']} · "
                        f"AUC {item['metrics'].get('auc', 0):.3f}"
                    ),
                )
                if st.button("启用该模型"):
                    try:
                        api.post(f"/api/v1/models/{selected_label['id']}/activate")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"切换失败：{exc}")


def data_page() -> None:
    try:
        repositories = api.get("/api/v1/repositories")
        stats = api.get("/api/v1/stats")
    except Exception as exc:
        show_api_error(exc)
        return

    cols = st.columns(4)
    cols[0].metric("已导入仓库", stats["repositories"])
    cols[1].metric("原始行为", stats["events"])
    cols[2].metric("知识交互", stats["interactions"])
    cols[3].metric("学习者", stats["learners"])

    st.markdown('<div class="ct-divider"></div>', unsafe_allow_html=True)
    import_left, import_right = st.columns([0.48, 0.52], gap="large")
    with import_left:
        st.subheader("GitHub 仓库导入")
        with st.form("github-import-form"):
            full_name = st.text_input("仓库", placeholder="owner/repository")
            c1, c2, c3 = st.columns(3)
            max_commits = c1.number_input("Commits", min_value=1, max_value=500, value=80)
            max_pulls = c2.number_input("PRs", min_value=0, max_value=200, value=40)
            max_issues = c3.number_input("Issues", min_value=0, max_value=200, value=40)
            include_details = st.checkbox("拉取文件与代码变更详情", value=True)
            import_submitted = st.form_submit_button("导入 GitHub 仓库", type="primary")
        if import_submitted:
            if "/" not in full_name:
                st.error("请输入 owner/repository 格式。")
            else:
                with st.spinner("正在采集提交、PR 与 issue 并构造知识点样本…"):
                    try:
                        result = api.post(
                            "/api/v1/repositories/import",
                            json={
                                "full_name": full_name.strip(),
                                "max_commits": int(max_commits),
                                "max_pull_requests": int(max_pulls),
                                "max_issues": int(max_issues),
                                "include_details": bool(include_details),
                            },
                        )
                        st.success(
                            f"已导入 {result['full_name']}："
                            f"{result['quality_report']['accepted_events']} 条有效行为"
                        )
                        st.rerun()
                    except httpx.HTTPStatusError as exc:
                        detail = exc.response.json().get("detail", exc.response.text)
                        st.error(f"导入失败：{detail}")
                    except Exception as exc:
                        show_api_error(exc)
    with import_right:
        st.subheader("离线演示数据")
        st.markdown(
            '<div class="ct-note">演示数据包含 16 名学习者的跨模块提交、PR 与 issue，'
            "用于离线验证时间切分、模型训练、能力诊断和证据回溯。导入后可立即训练模型。</div>",
            unsafe_allow_html=True,
        )
        if st.button("重置并导入演示数据", type="primary"):
            with st.spinner("正在重建演示数据集…"):
                try:
                    result = api.post("/api/v1/repositories/demo/import?force=true")
                    st.success(
                        f"演示数据已更新：{result['quality_report']['accepted_events']} 条有效行为"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"导入失败：{exc}")
        st.markdown(
            f'<div class="ct-note" style="margin-top:14px">当前切分：'
            f"训练 {stats['split_counts'].get('train', 0)} · "
            f"验证 {stats['split_counts'].get('validation', 0)} · "
            f"测试 {stats['split_counts'].get('test', 0)}</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="ct-divider"></div>', unsafe_allow_html=True)
    st.subheader("数据资产与质量")
    if not repositories:
        st.info("尚无仓库数据。导入 GitHub 仓库或演示数据后即可查看质量报告。")
        return
    repository_labels = [item["full_name"] for item in repositories]
    selected_name = st.selectbox("数据仓库", repository_labels)
    repo = next(item for item in repositories if item["full_name"] == selected_name)
    quality = repo["quality_report"]
    qcols = st.columns(5)
    qcols[0].metric("输入行为", quality.get("input_events", 0))
    qcols[1].metric("有效行为", quality.get("accepted_events", 0))
    qcols[2].metric("去重移除", quality.get("duplicates_removed", 0))
    qcols[3].metric("缺失 actor", quality.get("missing_actor", 0))
    qcols[4].metric("缺失标题", quality.get("missing_title", 0))

    module_left, source_right = st.columns([0.58, 0.42], gap="large")
    with module_left:
        st.markdown('<div class="ct-section-label">模块分布</div>', unsafe_allow_html=True)
        distribution = quality.get("module_distribution", {})
        if distribution:
            items = sorted(distribution.items(), key=lambda pair: pair[1], reverse=True)[:12]
            figure = go.Figure(
                go.Bar(
                    x=[pair[1] for pair in items],
                    y=[pair[0] for pair in items],
                    orientation="h",
                    marker_color="#0f766e",
                    hovertemplate="%{y}: %{x} 条<extra></extra>",
                )
            )
            figure.update_yaxes(autorange="reversed", gridcolor="#eef1f5")
            figure.update_xaxes(gridcolor="#e9edf2")
            st.plotly_chart(
                chart_layout(figure, max(260, len(items) * 29 + 70)),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.caption("暂无模块分布。")
    with source_right:
        st.markdown('<div class="ct-section-label">行为来源</div>', unsafe_allow_html=True)
        source_counts = stats.get("source_counts", {})
        if source_counts:
            label_map = {
                "commit": "Commit",
                "pull_request": "Pull Request",
                "issue": "Issue",
                "manual": "人工事件",
            }
            source_colors = {
                "commit": "#2563eb",
                "pull_request": "#d97706",
                "issue": "#0f766e",
                "manual": "#64748b",
            }
            figure = go.Figure(
                go.Bar(
                    x=[label_map.get(key, key) for key in source_counts],
                    y=list(source_counts.values()),
                    marker_color=[source_colors.get(key, "#64748b") for key in source_counts],
                    hovertemplate="%{x}: %{y} 条<extra></extra>",
                )
            )
            figure.update_yaxes(gridcolor="#e9edf2")
            st.plotly_chart(
                chart_layout(figure, 270),
                width="stretch",
                config={"displayModeBar": False},
            )

    st.markdown('<div class="ct-section-label">最近行为记录</div>', unsafe_allow_html=True)
    try:
        events = api.get(
            "/api/v1/events",
            params={"repository_id": repo["id"], "limit": 80},
        )
        event_table = pd.DataFrame(
            [
                {
                    "时间": event["occurred_at"][:16].replace("T", " "),
                    "来源": event["source"],
                    "类型": event["event_type"],
                    "学习者": event["actor"],
                    "标题": event["title"],
                    "模块": event["features"].get("module", "")
                    if isinstance(event.get("features"), dict)
                    else "",
                    "文件数": event["file_count"],
                    "变更行": event["changed_lines"],
                    "GitHub": event["evidence_url"],
                }
                for event in events
            ]
        )
        st.dataframe(
            event_table,
            hide_index=True,
            width="stretch",
            height=380,
            column_config={"GitHub": st.column_config.LinkColumn("GitHub", display_text="打开")},
        )
    except Exception as exc:
        st.caption(f"行为记录读取失败：{exc}")


def main() -> None:
    health = load_health()
    with st.sidebar:
        st.markdown("### CodeTrace")
        st.caption("Programming Knowledge Tracing")
        st.markdown("---")
        page = st.radio(
            "工作区",
            ["能力诊断", "训练与模型", "数据接入"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        if health:
            st.caption(f"API {health['version']} · {API_URL}")
            st.caption(f"模型 {health['models_available']} 个")
        else:
            st.caption("API 未连接")
        if st.button("刷新数据", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.caption("DKT / SAKT · FastAPI · PostgreSQL")

    render_topline(health)
    if not health:
        show_api_error(RuntimeError(f"无法访问 {API_URL}"))
        return

    if page == "能力诊断":
        diagnosis_page()
    elif page == "训练与模型":
        training_page()
    else:
        data_page()


if __name__ == "__main__":
    main()
