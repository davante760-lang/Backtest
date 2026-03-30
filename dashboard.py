"""
Forex Strategy Tournament — Interactive Dashboard
Run with: streamlit run dashboard.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Forex Strategy Tournament",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULTS_DIR = Path(config.RESULTS_DIR)


# ── Data loading ─────────────────────────────────────────────────
@st.cache_data
def load_leaderboard():
    path = RESULTS_DIR / "leaderboard.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_regime_breakdown():
    path = RESULTS_DIR / "regime_breakdown.csv"
    if path.exists():
        df = pd.read_csv(path)
        if not df.empty:
            return df
    return pd.DataFrame()


@st.cache_data
def load_deployment_config():
    path = RESULTS_DIR / "deployment_config.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_trade_logs():
    logs = {}
    for f in RESULTS_DIR.glob("trade_log_*.csv"):
        df = pd.read_csv(f)
        name = f.stem.replace("trade_log_", "")
        logs[name] = df
    return logs


@st.cache_data
def load_experiment_registry():
    reg_dir = RESULTS_DIR / "experiment_registry"
    runs = []
    if reg_dir.exists():
        for f in sorted(reg_dir.glob("run_*.json")):
            with open(f) as fh:
                runs.append(json.load(fh))
    return runs


def load_equity_images():
    images = {}
    for f in RESULTS_DIR.glob("equity_s*.png"):
        sid = f.stem.replace("equity_s", "")
        images[f"equity_{sid}"] = str(f)
    for f in RESULTS_DIR.glob("drawdown_s*.png"):
        sid = f.stem.replace("drawdown_s", "")
        images[f"drawdown_{sid}"] = str(f)
    return images


# ── Sidebar ──────────────────────────────────────────────────────
def sidebar():
    st.sidebar.title("📊 Strategy Tournament")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigate",
        [
            "🏆 Leaderboard",
            "📈 Strategy Deep Dive",
            "🌍 Regime Analysis",
            "💼 Portfolio View",
            "🔧 Deployment Config",
            "🧪 Experiment Log",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**DEV_ONLY:** `{config.DEV_ONLY}`")
    st.sidebar.markdown(f"**Pairs:** {len(config.ALL_PAIRS)}")
    st.sidebar.markdown(f"**Strategies:** {len(config.STRATEGY_NAMES)}")

    return page


# ── Pages ────────────────────────────────────────────────────────
def page_leaderboard():
    st.title("🏆 Strategy Leaderboard")

    df = load_leaderboard()
    if df.empty:
        st.warning(
            "No results found. Run `python backtest_runner.py` first to generate results."
        )
        return

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    total = len(df)
    shortlisted = df["shortlisted"].sum() if "shortlisted" in df.columns else 0
    passed = len(df[df.get("rank", 999) < 999]) if "rank" in df.columns else 0
    best_sortino = df["sortino"].max() if "sortino" in df.columns else 0

    col1.metric("Total Combos", total)
    col2.metric("Passed Filters", passed)
    col3.metric("Shortlisted", int(shortlisted))
    col4.metric("Best Sortino", f"{best_sortino:.2f}")

    st.markdown("---")

    # Filters
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        family_filter = st.multiselect(
            "Filter by Family",
            options=sorted(df["family"].unique()) if "family" in df.columns else [],
            default=[],
        )
    with col_b:
        pair_filter = st.multiselect(
            "Filter by Pair",
            options=sorted(df["pair"].unique()) if "pair" in df.columns else [],
            default=[],
        )
    with col_c:
        show_controls = st.checkbox("Show Controls", value=False)

    filtered = df.copy()
    if family_filter:
        filtered = filtered[filtered["family"].isin(family_filter)]
    if pair_filter:
        filtered = filtered[filtered["pair"].isin(pair_filter)]
    if not show_controls and "family" in filtered.columns:
        filtered = filtered[filtered["family"] != "control"]

    # Sort
    sort_col = st.selectbox(
        "Sort by",
        ["rank", "sortino", "calmar", "profit_factor", "win_rate", "total_trades", "max_drawdown"],
        index=0,
    )
    ascending = sort_col in ("rank", "max_drawdown")
    filtered = filtered.sort_values(sort_col, ascending=ascending)

    # Color-coded table
    st.dataframe(
        filtered.style.applymap(
            lambda v: "background-color: #1a472a; color: #4ade80"
            if v == True
            else "",
            subset=["shortlisted"] if "shortlisted" in filtered.columns else [],
        ).format(
            {
                "win_rate": "{:.1%}",
                "sortino": "{:.2f}",
                "calmar": "{:.2f}",
                "profit_factor": "{:.2f}",
                "max_drawdown": "{:.1%}",
                "expectancy": "{:.5f}",
                "dsr": "{:.2f}",
                "dsr_p_value": "{:.4f}",
                "tail_ratio": "{:.2f}",
                "recovery_factor": "{:.2f}",
                "bootstrap_5th_expectancy": "{:.5f}",
            }
        ),
        use_container_width=True,
        height=600,
    )

    # Scatter plot: Sortino vs Max Drawdown
    st.markdown("### Sortino vs Max Drawdown")
    if "sortino" in filtered.columns and "max_drawdown" in filtered.columns:
        fig = px.scatter(
            filtered,
            x="max_drawdown",
            y="sortino",
            color="family" if "family" in filtered.columns else None,
            size="total_trades" if "total_trades" in filtered.columns else None,
            hover_data=["strategy_name", "pair", "timeframe", "profit_factor"],
            labels={"max_drawdown": "Max Drawdown", "sortino": "Sortino Ratio"},
        )
        fig.update_layout(height=500)
        fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)
        st.plotly_chart(fig, use_container_width=True)

    # Bar chart: top strategies by Sortino
    st.markdown("### Top Strategies by Sortino")
    top = filtered.head(20)
    if not top.empty and "sortino" in top.columns:
        fig = px.bar(
            top,
            x="strategy_name",
            y="sortino",
            color="family" if "family" in top.columns else None,
            hover_data=["pair", "timeframe", "profit_factor", "win_rate"],
        )
        fig.update_layout(xaxis_tickangle=-45, height=450)
        st.plotly_chart(fig, use_container_width=True)


def page_strategy_deep_dive():
    st.title("📈 Strategy Deep Dive")

    df = load_leaderboard()
    if df.empty:
        st.warning("No results found.")
        return

    # Strategy selector
    strategies = df["strategy_name"].unique().tolist()
    selected = st.selectbox("Select Strategy", strategies)

    strat_df = df[df["strategy_name"] == selected]

    if strat_df.empty:
        st.info("No data for this strategy.")
        return

    # Show all pair/timeframe combos for this strategy
    st.markdown(f"### {selected} — All Configurations")

    display_cols = [
        "pair", "timeframe", "exit_variant", "total_trades", "win_rate",
        "profit_factor", "sortino", "calmar", "max_drawdown", "expectancy",
        "dsr", "dsr_p_value", "shortlisted",
    ]
    available_cols = [c for c in display_cols if c in strat_df.columns]

    st.dataframe(
        strat_df[available_cols].style.format(
            {
                "win_rate": "{:.1%}",
                "sortino": "{:.2f}",
                "calmar": "{:.2f}",
                "profit_factor": "{:.2f}",
                "max_drawdown": "{:.1%}",
                "expectancy": "{:.5f}",
                "dsr": "{:.2f}",
                "dsr_p_value": "{:.4f}",
            }
        ),
        use_container_width=True,
    )

    # Equity curve images
    images = load_equity_images()
    sid = strat_df["strategy_id"].iloc[0] if "strategy_id" in strat_df.columns else None

    if sid:
        eq_key = f"equity_{sid}"
        dd_key = f"drawdown_{sid}"

        col1, col2 = st.columns(2)
        if eq_key in images:
            col1.markdown("#### Equity Curve")
            col1.image(images[eq_key])
        if dd_key in images:
            col2.markdown("#### Drawdown")
            col2.image(images[dd_key])

    # Heatmap: performance by pair × timeframe
    st.markdown("### Performance Heatmap (Sortino)")
    if len(strat_df) > 1 and "pair" in strat_df.columns and "timeframe" in strat_df.columns:
        pivot = strat_df.pivot_table(
            values="sortino", index="pair", columns="timeframe", aggfunc="max"
        )
        if not pivot.empty:
            fig = px.imshow(
                pivot,
                text_auto=".2f",
                color_continuous_scale="RdYlGn",
                labels={"color": "Sortino"},
                aspect="auto",
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    # Trade logs
    trade_logs = load_trade_logs()
    matching_logs = {k: v for k, v in trade_logs.items() if str(sid) in k}

    if matching_logs:
        st.markdown("### Trade Log")
        log_key = st.selectbox("Select log", list(matching_logs.keys()))
        log_df = matching_logs[log_key]

        # PnL distribution
        if "pnl" in log_df.columns:
            col1, col2 = st.columns(2)

            with col1:
                fig = px.histogram(
                    log_df, x="pnl", nbins=50,
                    title="PnL Distribution",
                    color_discrete_sequence=["steelblue"],
                )
                fig.add_vline(x=0, line_dash="dash", line_color="red")
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                cumulative = log_df["pnl"].cumsum()
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=cumulative, mode="lines", name="Cumulative PnL",
                    line=dict(color="steelblue"),
                ))
                fig.update_layout(title="Cumulative PnL", yaxis_title="PnL")
                st.plotly_chart(fig, use_container_width=True)

        st.dataframe(log_df.head(100), use_container_width=True)


def page_regime_analysis():
    st.title("🌍 Regime Analysis")

    regime_df = load_regime_breakdown()
    if regime_df.empty:
        st.warning(
            "No regime breakdown data. This is generated when strategies produce trades "
            "tagged with regime info. Run with real data (`DEV_ONLY=False`) to populate."
        )
        return

    # Summary
    st.markdown("### Performance by Regime Bucket")

    col1, col2 = st.columns(2)

    with col1:
        if "regime_bucket" in regime_df.columns and "sortino" in regime_df.columns:
            fig = px.box(
                regime_df, x="regime_bucket", y="sortino",
                color="regime_bucket",
                title="Sortino by Regime",
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "regime_bucket" in regime_df.columns and "win_rate" in regime_df.columns:
            fig = px.box(
                regime_df, x="regime_bucket", y="win_rate",
                color="regime_bucket",
                title="Win Rate by Regime",
            )
            st.plotly_chart(fig, use_container_width=True)

    # Heatmap: strategy × regime
    st.markdown("### Strategy × Regime Heatmap (Sortino)")
    if "strategy_name" in regime_df.columns and "regime_bucket" in regime_df.columns:
        pivot = regime_df.pivot_table(
            values="sortino", index="strategy_name",
            columns="regime_bucket", aggfunc="mean",
        )
        if not pivot.empty:
            fig = px.imshow(
                pivot,
                text_auto=".2f",
                color_continuous_scale="RdYlGn",
                labels={"color": "Sortino"},
                aspect="auto",
            )
            fig.update_layout(height=max(400, len(pivot) * 30))
            st.plotly_chart(fig, use_container_width=True)

    # Full table
    st.markdown("### Full Regime Breakdown")
    st.dataframe(
        regime_df.style.format(
            {
                "win_rate": "{:.1%}",
                "expectancy": "{:.5f}",
                "sortino": "{:.2f}",
            }
        ),
        use_container_width=True,
    )


def page_portfolio():
    st.title("💼 Portfolio View")

    # Portfolio equity curve
    eq_path = RESULTS_DIR / "portfolio_equity.png"
    if eq_path.exists():
        st.image(str(eq_path), caption="Portfolio Equity Curve")
    else:
        st.info("No portfolio equity curve. Strategies must be shortlisted first.")

    # Exposure heatmap
    exp_path = RESULTS_DIR / "exposure_heatmap.png"
    if exp_path.exists():
        st.image(str(exp_path), caption="Currency Exposure Over Time")

    # Slippage sensitivity
    slip_path = RESULTS_DIR / "slippage_sensitivity.png"
    if slip_path.exists():
        st.markdown("### Slippage Sensitivity")
        st.image(str(slip_path))

    # Portfolio rules reference
    st.markdown("### Portfolio Rules")
    st.markdown(f"""
    | Rule | Value |
    |------|-------|
    | Max concurrent positions | {config.MAX_CONCURRENT_POSITIONS} |
    | Max currency exposure | {config.MAX_CURRENCY_EXPOSURE_PCT:.1%} of equity |
    | Correlation threshold | {config.CORRELATION_THRESHOLD} |
    | Daily risk budget | {config.DAILY_PORTFOLIO_RISK_PCT:.1%} |
    | Per-position risk | {config.PER_POSITION_RISK_PCT:.1%} |
    | Diversity cap per family | {config.ARCHETYPE_DIVERSITY_CAP} |
    """)


def page_deployment():
    st.title("🔧 Deployment Config")

    deploy = load_deployment_config()
    if deploy is None:
        st.warning("No deployment config. Run the tournament first and shortlist strategies.")
        return

    # Account settings
    st.markdown("### Account Settings")
    account = deploy.get("account", {})
    cols = st.columns(4)
    cols[0].metric("Currency", account.get("currency", "USD"))
    cols[1].metric("Initial Equity", f"${account.get('initial_equity', 0):,.0f}")
    cols[2].metric("Position Risk", f"{account.get('per_position_risk_pct', 0):.1%}")
    cols[3].metric("Max Positions", account.get("max_concurrent_positions", 0))

    # Deployed strategies
    strategies = deploy.get("strategies", [])
    if strategies:
        st.markdown(f"### Deployed Strategies ({len(strategies)})")
        for s in strategies:
            with st.expander(f"**{s.get('strategy_name', '')}** — {s.get('pair', '')} {s.get('timeframe', '')}"):
                col1, col2 = st.columns(2)
                metrics = s.get("backtest_metrics", {})
                with col1:
                    st.markdown("**Performance Metrics**")
                    st.json(metrics)
                with col2:
                    st.markdown("**Parameters**")
                    st.json(s.get("parameters", {}))

                st.markdown("**Regime Filter**")
                regime = s.get("regime_filter", {})
                if regime:
                    st.json(regime)
                else:
                    st.info("No regime filter applied")
    else:
        st.info("No strategies deployed yet.")

    # Kill switches
    st.markdown("### Kill Switch Rules")
    ks = deploy.get("kill_switches", {})
    st.json(ks)

    # Paper trading requirements
    st.markdown("### Paper Trading Requirements")
    pt = deploy.get("paper_trading", {})
    st.json(pt)

    # Raw JSON
    with st.expander("Raw deployment config JSON"):
        st.json(deploy)


def page_experiment_log():
    st.title("🧪 Experiment Log")

    runs = load_experiment_registry()

    if not runs:
        st.info("No experiment runs recorded yet.")
        return

    st.markdown(f"### {len(runs)} Recorded Run(s)")

    for i, run in enumerate(reversed(runs)):
        ts = run.get("run_timestamp", "unknown")
        verified = run.get("config_verified", False)
        summary = run.get("results_summary", {})

        status = "✅ Verified" if verified else "⚠️ Hash Mismatch"

        with st.expander(f"Run {len(runs) - i}: {ts} — {status}"):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Config**")
                st.markdown(f"- Hash: `{run.get('config_hash', 'N/A')[:16]}...`")
                st.markdown(f"- Git: `{run.get('git_commit', 'N/A')[:12]}...`")
                st.markdown(f"- Verified: {verified}")

            with col2:
                st.markdown("**Results Summary**")
                st.markdown(f"- Total combos: {summary.get('total_combos', 0)}")
                st.markdown(f"- Passed filters: {summary.get('passed_filters', 0)}")
                st.markdown(f"- Shortlisted: {summary.get('shortlisted', 0)}")
                st.markdown(f"- Total trials: {summary.get('total_trials', 0)}")

            # Data snapshot
            snapshot = run.get("data_snapshot", {})
            if snapshot:
                st.markdown("**Data Snapshot**")
                snap_df = pd.DataFrame([
                    {
                        "Dataset": k,
                        "Rows": v.get("rows", 0),
                        "Start": v.get("date_range", [None, None])[0],
                        "End": v.get("date_range", [None, None])[1],
                        "Source": v.get("source", ""),
                    }
                    for k, v in snapshot.items()
                ])
                st.dataframe(snap_df, use_container_width=True)


# ── Main ─────────────────────────────────────────────────────────
def main():
    page = sidebar()

    if page == "🏆 Leaderboard":
        page_leaderboard()
    elif page == "📈 Strategy Deep Dive":
        page_strategy_deep_dive()
    elif page == "🌍 Regime Analysis":
        page_regime_analysis()
    elif page == "💼 Portfolio View":
        page_portfolio()
    elif page == "🔧 Deployment Config":
        page_deployment()
    elif page == "🧪 Experiment Log":
        page_experiment_log()


if __name__ == "__main__":
    main()
