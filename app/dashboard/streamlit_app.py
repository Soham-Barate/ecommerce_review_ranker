"""Professional analytical Streamlit dashboard for Ecommerce Review Ranker v2.0.

Tabs:
1. Ranking Workspace (custom or real product reviews + TreeSHAP explanations)
2. Product Comparison (ML ranking vs Rating / Recency / Actual Helpful Votes)
3. Model Performance (baselines, models, 95% CIs, feature ablation, bias analysis)
4. Data Quality (DuckDB provenance, rating/vote distributions, quality gates)
5. Experiments (comparison across versioned runs)
6. System Health (artifact manifest, checksum status, API probe, latency benchmark)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import altair as alt
import duckdb
import pandas as pd
import requests
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inference.service import InferenceService  # noqa: E402
from src.settings import PROJECT_ROOT, get_settings  # noqa: E402

st.set_page_config(
    page_title="Ecommerce Review Ranker — Analytical Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(120deg, #0f172a 0%, #1e293b 65%, #334155 100%);
        color: #f8fafc;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid #334155;
    }
    .hero-banner h1 { color: #f8fafc; font-size: 1.65rem; margin: 0 0 0.25rem 0; }
    .hero-banner p { color: #cbd5e1; font-size: 0.95rem; margin: 0; }
    .badge-ok {
        display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px;
        background: #dcfce7; color: #166534; font-weight: 600; font-size: 0.78rem;
    }
    .badge-warn {
        display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px;
        background: #fee2e2; color: #991b1b; font-weight: 600; font-size: 0.78rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading verified model bundle...")
def load_service(artifacts_dir: str) -> tuple[InferenceService | None, str | None]:
    svc = InferenceService(artifacts_dir=Path(artifacts_dir), verify_checksums=True)
    try:
        svc.load()
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: model bundle could not be verified or loaded."
    else:
        return svc, None


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(show_spinner=False)
def load_duckdb_products(duckdb_path: str, limit: int = 80) -> pd.DataFrame:
    p = Path(duckdb_path)
    if not p.exists():
        return pd.DataFrame()
    con = duckdb.connect(str(p), read_only=True)
    try:
        return con.execute(
            """
            SELECT product_id, review_count, total_helpful_votes, avg_rating, reviews_with_votes
            FROM product_summary
            WHERE reviews_with_votes >= 3
            ORDER BY total_helpful_votes DESC, review_count DESC
            LIMIT ?
            """,
            [limit],
        ).df()
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def load_product_reviews(duckdb_path: str, product_id: str) -> pd.DataFrame:
    p = Path(duckdb_path)
    if not p.exists():
        return pd.DataFrame()
    con = duckdb.connect(str(p), read_only=True)
    try:
        return con.execute(
            "SELECT * FROM reviews WHERE product_id = ? ORDER BY review_timestamp_ms DESC",
            [product_id],
        ).df()
    finally:
        con.close()


def render_header(svc: InferenceService | None) -> None:
    model_line = (
        f"Active Model: <b>{svc.model_name}</b> &nbsp;|&nbsp; Version: <code>{svc.model_version}</code> &nbsp;|&nbsp; Zero-Leakage Cold-Start LTR"
        if svc and svc.is_loaded
        else "Model bundle not loaded — run ingestion & training pipelines first."
    )
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>Ecommerce Review Ranker — Analytical Workbench</h1>
            <p>{model_line}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tab_workspace(svc: InferenceService | None) -> None:
    st.subheader("Interactive Single-Product Ranking Workspace")
    if svc is None:
        st.error("Model bundle unavailable. Run `python -m pipelines.train_pipeline` to generate verified artifacts.")
        return

    if "workspace_reviews" not in st.session_state:
        st.session_state.workspace_reviews = [
            {
                "review_id": "demo_1",
                "product_id": "B0DEMO001",
                "title": "3-week sensitive skin update",
                "review_text": (
                    "After three weeks of daily use on sensitive skin, this serum absorbs "
                    "quickly with zero residue. The glass dropper prevents leaks and the bottle "
                    "still looks almost full. Slight scent at first that fades in two minutes."
                ),
                "rating": 4,
                "verified_purchase": True,
                "has_images": True,
                "review_date": "2023-07-10",
            },
            {
                "review_id": "demo_2",
                "product_id": "B0DEMO001",
                "title": "Pump broke in two days",
                "review_text": (
                    "Do not overlook the packaging issue: the pump snapped off after two days "
                    "of normal use and liquid leaked inside the box. Returned immediately for a refund."
                ),
                "rating": 1,
                "verified_purchase": True,
                "has_images": False,
                "review_date": "2023-06-12",
            },
            {
                "review_id": "demo_3",
                "product_id": "B0DEMO001",
                "title": "Good",
                "review_text": "Works okay.",
                "rating": 3,
                "verified_purchase": False,
                "has_images": False,
                "review_date": "2023-09-20",
            },
            {
                "review_id": "demo_4",
                "product_id": "B0DEMO001",
                "title": "Noise test",
                "review_text": "asdf jkl qoieurop zxcvbnm qwert",
                "rating": 5,
                "verified_purchase": False,
                "has_images": False,
                "review_date": "2023-09-25",
            },
        ]

    with (
        st.expander("Add a custom review to this product batch", expanded=False),
        st.form("add_review_form", clear_on_submit=True),
    ):
        c1, c2 = st.columns([3, 1])
        with c1:
            title = st.text_input("Headline", placeholder="Concise summary...")
            text = st.text_area("Review Text", placeholder="Write detailed product feedback...")
        with c2:
            rating = st.slider("Rating", min_value=1, max_value=5, value=4)
            verified = st.checkbox("Verified Purchase", value=True)
            has_img = st.checkbox("Has Images", value=False)
            rev_date = st.date_input("Review Date")
        if st.form_submit_button("Add Review") and text.strip():
            pid = (
                st.session_state.workspace_reviews[0]["product_id"]
                if st.session_state.workspace_reviews
                else "B0DEMO001"
            )
            st.session_state.workspace_reviews.append(
                {
                    "review_id": f"custom_{len(st.session_state.workspace_reviews) + 1}",
                    "product_id": pid,
                    "title": title.strip(),
                    "review_text": text.strip(),
                    "rating": int(rating),
                    "verified_purchase": bool(verified),
                    "has_images": bool(has_img),
                    "review_date": str(rev_date),
                }
            )
            st.rerun()

    col_a, col_b = st.columns([4, 1])
    with col_a:
        st.caption(
            "Reviews are ranked in **cold-start mode** — community helpful votes are never passed as input features."
        )
    with col_b:
        if st.button("Reset Demo Batch", width="stretch"):
            del st.session_state.workspace_reviews
            st.rerun()

    result = svc.rank_product_reviews(
        st.session_state.workspace_reviews, include_explanations=True
    )
    ranked = result["ranked_reviews"]
    df_ranked = pd.DataFrame(ranked)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Product ID", result["product_id"])
    m2.metric("Valid Reviews", result["valid_reviews"])
    m3.metric("Filtered Noise", result["filtered_reviews"])
    m4.metric("Inference Latency", f"{result['latency_ms']:.2f} ms")

    st.dataframe(
        df_ranked[
            [
                "rank",
                "ranking_score",
                "raw_score",
                "rating",
                "verified_purchase",
                "is_valid_for_ranking",
                "exclusion_reason",
                "title",
                "review_text",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "ranking_score": st.column_config.ProgressColumn(
                "Relative Score", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "raw_score": st.column_config.NumberColumn("Model Score", format="%.4f"),
        },
    )

    chart = (
        alt.Chart(df_ranked)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("ranking_score:Q", title="Normalized Relative Score (0-1)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("review_id:N", sort="-x", title="Review ID"),
            color=alt.Color("is_valid_for_ranking:N", title="Valid"),
            tooltip=["rank", "review_id", "ranking_score", "raw_score", "exclusion_reason", "title"],
        )
        .properties(height=240)
    )
    st.altair_chart(chart, width="stretch")

    st.markdown("### Per-Review Ranking Explanations (TreeSHAP / Linear Drivers)")
    for item in ranked:
        if not item.get("explanation"):
            continue
        with st.expander(f"#{item['rank']} — {item['review_id']} ({item['title'] or 'Untitled'}) · score {item['ranking_score']:.3f}"):
            st.write(item["review_text"])
            c_pos, c_neg = st.columns(2)
            with c_pos:
                st.markdown("**Top Positive Drivers**")
                if item["explanation"]["top_positive"]:
                    st.dataframe(pd.DataFrame(item["explanation"]["top_positive"]), hide_index=True, width="stretch")
                else:
                    st.caption("None")
            with c_neg:
                st.markdown("**Top Negative Drivers**")
                if item["explanation"]["top_negative"]:
                    st.dataframe(pd.DataFrame(item["explanation"]["top_negative"]), hide_index=True, width="stretch")
                else:
                    st.caption("None")


def tab_product_comparison(svc: InferenceService | None, duckdb_path: Path) -> None:
    st.subheader("Real Product-Level Ranking Comparison")
    prods = load_duckdb_products(str(duckdb_path))
    if svc is None or prods.empty:
        st.info("Real curated DuckDB dataset or model bundle not found. Run ingestion and training pipelines.")
        return

    options = prods["product_id"].tolist()
    chosen = st.selectbox(
        "Select Amazon Reviews 2023 product (`parent_asin`)",
        options=options,
        format_func=lambda pid: (
            f"{pid} ({int(prods.loc[prods['product_id'] == pid, 'review_count'].iloc[0])} reviews, "
            f"{int(prods.loc[prods['product_id'] == pid, 'total_helpful_votes'].iloc[0])} helpful votes)"
        ),
    )
    raw_df = load_product_reviews(str(duckdb_path), chosen)
    payload = raw_df[
        [
            "review_id",
            "product_id",
            "title",
            "review_text",
            "rating",
            "verified_purchase",
            "has_images",
            "review_date",
        ]
    ].to_dict(orient="records")
    res = svc.rank_product_reviews(payload, include_explanations=False)
    ml_df = pd.DataFrame(res["ranked_reviews"])
    merged = ml_df.merge(
        raw_df[["review_id", "helpful_votes", "review_timestamp_ms"]],
        on="review_id",
        how="left",
    )

    k = st.slider("Inspect Top-K", min_value=3, max_value=min(10, len(merged)), value=min(5, len(merged)))
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"**Model Top-{k} (Cold-Start)**")
        top_ml = merged.sort_values("rank").head(k)
        st.metric("Helpful Votes Captured", int(top_ml["helpful_votes"].sum()))
        st.dataframe(top_ml[["rank", "ranking_score", "rating", "helpful_votes", "title"]], hide_index=True, width="stretch")
    with c2:
        st.markdown(f"**Most Recent Top-{k}**")
        top_rec = merged.sort_values("review_timestamp_ms", ascending=False).head(k)
        st.metric("Helpful Votes Captured", int(top_rec["helpful_votes"].sum()))
        st.dataframe(top_rec[["review_date", "rating", "helpful_votes", "title"]], hide_index=True, width="stretch")
    with c3:
        st.markdown(f"**Oracle Helpful Votes Top-{k}**")
        top_ora = merged.sort_values("helpful_votes", ascending=False).head(k)
        st.metric("Max Possible Votes", int(top_ora["helpful_votes"].sum()))
        st.dataframe(top_ora[["helpful_votes", "rating", "review_date", "title"]], hide_index=True, width="stretch")


def tab_model_performance(latest_run: dict[str, Any] | None) -> None:
    st.subheader("Model Performance, Baselines & Bias Diagnostics")
    if latest_run is None:
        st.info("No experiment run found at `experiments/latest_run.json`. Run `python -m pipelines.train_pipeline`.")
        return

    winner = latest_run["selected_model"]
    winner_test = latest_run["models"][winner]["test"]["metrics"]
    winner_ci = latest_run["models"][winner]["test"]["ci_95"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", winner)
    c2.metric(
        "Test NDCG@5",
        f"{winner_test['ndcg@5']:.4f}",
        help=f"95% CI: [{winner_ci['ndcg@5'][0]:.4f}, {winner_ci['ndcg@5'][1]:.4f}]",
    )
    c3.metric("Test NDCG@10", f"{winner_test['ndcg@10']:.4f}")
    c4.metric("Pairwise Accuracy", f"{winner_test['pairwise_acc']:.4f}")

    rows = []
    for b_name, b_val in latest_run["baselines"].items():
        kind = "Oracle (Ref Only)" if "oracle" in b_name else "Baseline"
        m = b_val["metrics"]
        ci = b_val["ci_95"]["ndcg@5"]
        rows.append(
            {
                "method": b_name,
                "type": kind,
                "ndcg@5": m["ndcg@5"],
                "ndcg@5_lo": ci[0],
                "ndcg@5_hi": ci[1],
                "ndcg@10": m["ndcg@10"],
                "map@5": m["map@5"],
                "mrr": m["mrr"],
                "pairwise_acc": m["pairwise_acc"],
                "spearman": m["spearman"],
            }
        )
    for m_name, m_val in latest_run["models"].items():
        m = m_val["test"]["metrics"]
        ci = m_val["test"]["ci_95"]["ndcg@5"]
        rows.append(
            {
                "method": m_name,
                "type": "ML Model (Winner)" if m_name == winner else "ML Model",
                "ndcg@5": m["ndcg@5"],
                "ndcg@5_lo": ci[0],
                "ndcg@5_hi": ci[1],
                "ndcg@10": m["ndcg@10"],
                "map@5": m["map@5"],
                "mrr": m["mrr"],
                "pairwise_acc": m["pairwise_acc"],
                "spearman": m["spearman"],
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("ndcg@5", ascending=False)
    st.dataframe(comp_df, hide_index=True, width="stretch")

    bar = (
        alt.Chart(comp_df[comp_df["type"] != "Oracle (Ref Only)"])
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("ndcg@5:Q", title="Test NDCG@5 (Unseen Products)"),
            y=alt.Y("method:N", sort="-x", title="Method"),
            color=alt.Color("type:N", title="Category"),
            tooltip=["method", "ndcg@5", "ndcg@5_lo", "ndcg@5_hi", "ndcg@10", "pairwise_acc"],
        )
        .properties(height=320)
    )
    st.altair_chart(bar, width="stretch")

    c_ab, c_imp = st.columns(2)
    with c_ab:
        st.markdown("### Feature Ablation (Test Set)")
        ab_rows = [
            {
                "feature_set": k,
                "n_features": v["n_features"],
                "ndcg@5": v["test"]["metrics"]["ndcg@5"],
                "ndcg@10": v["test"]["metrics"]["ndcg@10"],
                "pairwise_acc": v["test"]["metrics"]["pairwise_acc"],
            }
            for k, v in latest_run.get("feature_ablation", {}).items()
        ]
        if ab_rows:
            st.dataframe(pd.DataFrame(ab_rows), hide_index=True, width="stretch")
    with c_imp:
        st.markdown("### Top 12 Feature Importances")
        imps = latest_run["models"][winner].get("feature_importance", {})
        if imps:
            imp_df = (
                pd.DataFrame([{"feature": k, "importance": v} for k, v in imps.items()])
                .sort_values("importance", ascending=False)
                .head(12)
            )
            chart_imp = (
                alt.Chart(imp_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("importance:Q", title="Normalized Importance"),
                    y=alt.Y("feature:N", sort="-x", title=""),
                    tooltip=["feature", "importance"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart_imp, width="stretch")

    bias = latest_run.get("bias_and_error_analysis", {})
    if bias:
        st.markdown("### Bias & Exposure Diagnostics")
        b1, b2, b3 = st.columns(3)
        with b1:
            st.json(bias.get("rating_bias", {}))
        with b2:
            st.json(bias.get("length_bias", {}))
        with b3:
            st.json(bias.get("cold_start_age_slices", {}))


def tab_data_quality(processed_dir: Path) -> None:
    st.subheader("Data Provenance, Quality Profile & Gates")
    prov = _read_json(processed_dir / "provenance.json")
    dq = _read_json(processed_dir / "data_quality_preprocessed.json")
    if prov:
        st.markdown(f"**Dataset:** `{prov['dataset_name']}` ({prov['source_type']})")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows Scanned", f"{prov['raw_rows_scanned']:,}")
        c2.metric("Curated Rows", f"{prov['sampled_rows']:,}")
        c3.metric("Unique Products", f"{prov['unique_products']:,}")
        c4.metric("Date Range", f"{prov['date_min']} → {prov['date_max']}")
        st.caption(f"License: {prov['license']} · Output SHA-256: `{prov['output_sha256'][:16]}...`")

    if dq:
        st.markdown("### Quality Gate Results")
        gates_df = pd.DataFrame(dq.get("gate_checks", []))
        if not gates_df.empty:
            st.dataframe(gates_df, hide_index=True, width="stretch")

        rep = dq.get("quality_report", {})
        rating_dist = rep.get("rating_distribution", {})
        if rating_dist:
            r_df = pd.DataFrame(
                [{"rating": k, "count": v} for k, v in rating_dist.items()]
            )
            ch = (
                alt.Chart(r_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("rating:O", title="Star Rating"),
                    y=alt.Y("count:Q", title="Reviews"),
                    tooltip=["rating", "count"],
                )
                .properties(height=240)
            )
            st.altair_chart(ch, width="stretch")
        with st.expander("Full JSON Quality Report"):
            st.json(rep)
    else:
        st.info("Quality report not yet generated. Run the ingestion and training pipelines.")


def tab_experiments(experiments_dir: Path) -> None:
    st.subheader("Versioned Experiment Registry")
    if not experiments_dir.exists():
        st.info("No experiment runs recorded yet.")
        return
    files = sorted(experiments_dir.glob("*.json"), reverse=True)
    if not files:
        st.info("No experiment runs recorded yet.")
        return
    rows = []
    for f in files:
        rec = _read_json(f)
        if not rec:
            continue
        sel = rec.get("selected_model", "")
        metrics = rec.get("models", {}).get(sel, {}).get("test", {}).get("metrics", {})
        rows.append(
            {
                "model_version": rec.get("model_version"),
                "created_at": rec.get("created_at_utc"),
                "git_commit": rec.get("git_commit"),
                "dataset": rec.get("dataset", {}).get("name"),
                "selected_model": sel,
                "n_features": rec.get("n_features"),
                "ndcg@5": metrics.get("ndcg@5"),
                "ndcg@10": metrics.get("ndcg@10"),
                "pairwise_acc": metrics.get("pairwise_acc"),
                "duration_s": rec.get("duration_seconds"),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def tab_system_health(svc: InferenceService | None, artifacts_dir: Path, api_url: str) -> None:
    st.subheader("System Health, Artifact Integrity & Latency Benchmarks")
    manifest = _read_json(artifacts_dir / "manifest.json")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Active Model Bundle")
        if svc and svc.is_loaded:
            st.markdown('<span class="badge-ok">VERIFIED & LOADED</span>', unsafe_allow_html=True)
            st.json(svc.health_snapshot())
        else:
            st.markdown('<span class="badge-warn">NOT LOADED</span>', unsafe_allow_html=True)
        if manifest:
            with st.expander("Artifact Manifest & SHA-256 Checksums"):
                st.json(manifest)
    with c2:
        st.markdown("### Live FastAPI Probe")
        if st.button("Probe API /health/live & /health/ready"):
            for endpoint in ("/health/live", "/health/ready"):
                try:
                    r = requests.get(f"{api_url.rstrip('/')}{endpoint}", timeout=3)
                    st.write(f"`GET {endpoint}` → HTTP **{r.status_code}**")
                    st.json(r.json())
                except requests.RequestException as exc:
                    st.warning(f"API unreachable at `{api_url}{endpoint}` ({type(exc).__name__}).")

        bench = _read_json(PROJECT_ROOT / "experiments" / "inference_benchmark.json")
        if bench:
            st.markdown("### Inference Latency Benchmark")
            st.dataframe(pd.DataFrame(bench.get("benchmarks", [])), hide_index=True, width="stretch")


def main() -> None:
    settings = get_settings()
    svc, load_err = load_service(str(settings.artifacts_dir))
    latest_run = _read_json(settings.experiments_dir.parent / "latest_run.json")

    render_header(svc)
    if load_err:
        st.warning(load_err)

    with st.sidebar:
        st.markdown("### Configuration")
        st.caption(f"Environment: `{settings.environment}`")
        st.caption(f"Artifacts: `{settings.artifacts_dir.name}`")
        api_url = st.text_input("FastAPI Base URL", value=settings.api_url)
        st.divider()
        st.markdown("### Scientific Guarantee")
        st.caption(
            "Zero vote leakage · Product-grouped splits · Train-only TF-IDF & gibberish calibration · "
            "SHA-256 verified artifacts."
        )

    tabs = st.tabs(
        [
            "Ranking Workspace",
            "Product Comparison",
            "Model Performance",
            "Data Quality",
            "Experiments",
            "System Health",
        ]
    )
    with tabs[0]:
        tab_workspace(svc)
    with tabs[1]:
        tab_product_comparison(svc, settings.data_dir / "reviews.duckdb")
    with tabs[2]:
        tab_model_performance(latest_run)
    with tabs[3]:
        tab_data_quality(settings.data_dir)
    with tabs[4]:
        tab_experiments(settings.experiments_dir)
    with tabs[5]:
        tab_system_health(svc, settings.artifacts_dir, api_url)


if __name__ == "__main__":
    main()
