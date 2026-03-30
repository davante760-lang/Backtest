"""
Forex Strategy Tournament — Interactive Dashboard
Run with: streamlit run dashboard.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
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


# ── Demo data generator ─────────────────────────────────────────
@st.cache_data
def generate_demo_data():
    """Generate realistic demo results so the dashboard works on first deploy."""
    np.random.seed(42)

    families = list(config.STRATEGY_FAMILIES.keys())
    pairs = config.ALL_PAIRS[:7]  # majors
    timeframes = ["H1", "H4"]

    records = []
    rank = 1

    for sid, name in config.STRATEGY_NAMES.items():
        if sid in config.CONTROL_STRATEGIES:
            continue
        family = config.get_family(sid)

        for pair in pairs[:3]:
            for tf in timeframes:
                for variant in ["fixed_tp", "trailing_stop"]:
                    # Generate realistic-looking metrics
                    base_sortino = np.random.normal(0.3, 0.8)
                    trades = int(np.random.uniform(40, 300))
                    win_rate = np.clip(np.random.normal(0.48, 0.08), 0.25, 0.72)
                    pf = max(0.5, np.random.normal(1.1, 0.4))
                    max_dd = -np.clip(np.random.uniform(0.05, 0.35), 0.02, 0.5)
                    calmar = base_sortino * np.random.uniform(0.5, 1.5)
                    exp = np.random.normal(0.0002, 0.001)
                    dsr = base_sortino - np.random.uniform(0, 1.5)
                    dsr_p = np.clip(np.random.uniform(0, 0.5), 0.001, 1.0)
                    tail = np.clip(np.random.normal(1.0, 0.3), 0.4, 2.0)
                    recovery = max(0, base_sortino * np.random.uniform(0.5, 3))
                    bootstrap_5th = exp - abs(exp) * 0.5

                    shortlisted = (
                        base_sortino > 0.8
                        and pf > 1.2
                        and abs(max_dd) < 0.25
                        and dsr_p < 0.05
                    )

                    records.append({
                        "rank": rank if base_sortino > 0 else 999,
                        "strategy_id": sid,
                        "strategy_name": name,
                        "family": family,
                        "pair": pair,
                        "timeframe": tf,
                        "exit_variant": variant,
                        "total_trades": trades,
                        "total_pnl": exp * trades * 10000,
                        "win_rate": win_rate,
                        "profit_factor": pf,
                        "expectancy": exp,
                        "sortino": base_sortino,
                        "calmar": calmar,
                        "max_drawdown": max_dd,
                        "dd_stability": np.random.uniform(0.01, 0.1),
                        "max_consecutive_losses": int(np.random.uniform(3, 15)),
                        "tail_ratio": tail,
                        "recovery_factor": recovery,
                        "dsr": dsr,
                        "dsr_p_value": dsr_p,
                        "bootstrap_5th_expectancy": bootstrap_5th,
                        "shortlisted": shortlisted,
                        "diversity_passed": True,
                    })

                    if base_sortino > 0:
                        rank += 1

    # Add controls
    for sid in config.CONTROL_STRATEGIES:
        records.append({
            "rank": 999,
            "strategy_id": sid,
            "strategy_name": config.STRATEGY_NAMES[sid],
            "family": "control",
            "pair": "EUR_USD",
            "timeframe": "H1",
            "exit_variant": "fixed_tp",
            "total_trades": 0,
            "total_pnl": 0,
            "win_rate": 0,
            "profit_factor": 0,
            "expectancy": 0,
            "sortino": 0,
            "calmar": 0,
            "max_drawdown": 0,
            "dd_stability": 0,
            "max_consecutive_losses": 0,
            "tail_ratio": 0,
            "recovery_factor": 0,
            "dsr": 0,
            "dsr_p_value": 1.0,
            "bootstrap_5th_expectancy": 0,
            "shortlisted": False,
            "diversity_passed": True,
        })

    df = pd.DataFrame(records)
    df = df.sort_values("sortino", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)
    return df


@st.cache_data
def generate_demo_regime():
    """Generate demo regime breakdown data."""
    np.random.seed(123)
    records = []
    buckets = ["trending_highvol", "trending_normalvol", "ranging_highvol", "ranging_normalvol"]

    for sid in range(1, 16):
        name = config.STRATEGY_NAMES.get(sid, f"Strategy {sid}")
        for pair in config.ALL_PAIRS[:3]:
            for bucket in buckets:
                trades = int(np.random.uniform(10, 80))
                win_rate = np.clip(np.random.normal(0.48, 0.1), 0.2, 0.8)
                exp = np.random.normal(0.0002, 0.001)
                neg_ret = np.random.normal(0, 0.001, max(1, int(trades * (1 - win_rate))))
                down_std = neg_ret.std() if len(neg_ret) > 1 else 0.001
                sortino = exp / down_std if down_std > 0 else 0

                # Make trend-followers better in trending, mean-reversion better in ranging
                family = config.get_family(sid)
                if family in ("trend_following", "breakout", "momentum") and "trending" in bucket:
                    sortino += 0.5
                    exp += 0.0003
                elif family in ("mean_reversion",) and "ranging" in bucket:
                    sortino += 0.4
                    exp += 0.0002

                records.append({
                    "strategy_id": sid,
                    "strategy_name": name,
                    "pair": pair,
                    "regime_bucket": bucket,
                    "trades": trades,
                    "win_rate": win_rate,
                    "expectancy": exp,
                    "sortino": sortino,
                    "total_pnl": exp * trades * 10000,
                })

    return pd.DataFrame(records)


@st.cache_data
def generate_demo_trades(strategy_id: int):
    """Generate demo trade log for a strategy."""
    np.random.seed(strategy_id * 100)
    n = np.random.randint(50, 200)
    dates = pd.date_range("2020-01-01", periods=n * 2, freq="12h")

    trades = []
    for i in range(n):
        pnl = np.random.normal(5, 50)
        direction = "long" if np.random.random() > 0.5 else "short"
        entry_price = 1.1000 + np.random.normal(0, 0.05)
        sl_dist = np.random.uniform(0.001, 0.003)
        tp_dist = np.random.uniform(0.002, 0.005)
        exit_price = entry_price + (pnl * 0.0001)

        trades.append({
            "entry_time": dates[i * 2],
            "exit_time": dates[i * 2 + 1],
            "direction": direction,
            "entry_price": round(entry_price, 5),
            "exit_price": round(exit_price, 5),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl / 10000, 4),
            "spread_paid": round(np.random.uniform(1, 3), 1),
            "slippage": round(np.random.uniform(0, 1), 1),
            "swap_cost": round(np.random.uniform(-2, 2), 2),
            "regime_bucket": np.random.choice([
                "trending_highvol", "trending_normalvol",
                "ranging_highvol", "ranging_normalvol"
            ]),
            "session": np.random.choice(["london", "new_york", "london_ny", "tokyo"]),
        })

    return pd.DataFrame(trades)


@st.cache_data
def generate_demo_deployment():
    """Generate demo deployment config."""
    return {
        "version": "1.0",
        "account": {
            "currency": "USD",
            "initial_equity": 10000,
            "per_position_risk_pct": 0.005,
            "max_concurrent_positions": 5,
            "max_currency_exposure_pct": 0.02,
            "daily_portfolio_risk_pct": 0.025,
        },
        "strategies": [
            {
                "strategy_id": 1,
                "strategy_name": "EMA Cross 9/21 + ADX",
                "family": "trend_following",
                "pair": "EUR_USD",
                "timeframe": "H4",
                "parameters": {"fast_ema": 9, "slow_ema": 21, "adx_threshold": 20},
                "exit_variant": "trailing_stop",
                "regime_filter": {
                    "trending_normalvol": {"allowed": True, "trades": 85, "expectancy": 0.00035},
                    "trending_highvol": {"allowed": True, "trades": 42, "expectancy": 0.00028},
                    "ranging_normalvol": {"allowed": False, "trades": 38, "expectancy": -0.00012},
                    "ranging_highvol": {"allowed": False, "trades": 15, "expectancy": -0.00025},
                },
                "session_filter": True,
                "backtest_metrics": {
                    "sortino": 1.45, "calmar": 1.82, "max_drawdown": -0.12,
                    "expectancy": 0.00035, "win_rate": 0.52, "profit_factor": 1.65,
                    "total_trades": 180,
                },
                "news_buffer_minutes": 30,
            },
            {
                "strategy_id": 5,
                "strategy_name": "Donchian Breakout + ADX",
                "family": "breakout",
                "pair": "GBP_USD",
                "timeframe": "H4",
                "parameters": {"period": 20, "adx_threshold": 20},
                "exit_variant": "fixed_tp",
                "regime_filter": {},
                "session_filter": False,
                "backtest_metrics": {
                    "sortino": 1.22, "calmar": 1.38, "max_drawdown": -0.15,
                    "expectancy": 0.00028, "win_rate": 0.45, "profit_factor": 1.42,
                    "total_trades": 145,
                },
                "news_buffer_minutes": 30,
            },
        ],
        "kill_switches": {
            "max_dd_multiplier": 1.5,
            "single_trade_max_loss": 0.03,
            "slippage_deviation_pips": 1.0,
            "consecutive_losing_months": 3,
        },
        "paper_trading": {
            "H1": {"calendar_days": 60, "min_trades": 50},
            "H4": {"calendar_days": 90, "min_trades": 40},
            "D1": {"calendar_days": 120, "min_rebalances": 24},
        },
        "reconciliation": {
            "expectancy_tolerance": 0.30,
            "slippage_tolerance_pips": 0.5,
            "hit_rate_tolerance": 0.10,
            "time_in_trade_tolerance": 0.25,
        },
    }


# ── Data loading (real or demo) ──────────────────────────────────
@st.cache_data
def load_leaderboard():
    path = RESULTS_DIR / "leaderboard.csv"
    if path.exists():
        df = pd.read_csv(path)
        if not df.empty and df["total_trades"].sum() > 0:
            return df, False
    return generate_demo_data(), True


@st.cache_data
def load_regime_breakdown():
    path = RESULTS_DIR / "regime_breakdown.csv"
    if path.exists():
        df = pd.read_csv(path)
        if not df.empty and len(df) > 1:
            return df, False
    return generate_demo_regime(), True


@st.cache_data
def load_deployment_config():
    path = RESULTS_DIR / "deployment_config.json"
    if path.exists():
        with open(path) as f:
            data = json.load(f)
            if data.get("strategies"):
                return data, False
    return generate_demo_deployment(), True


@st.cache_data
def load_experiment_registry():
    reg_dir = RESULTS_DIR / "experiment_registry"
    runs = []
    if reg_dir.exists():
        for f in sorted(reg_dir.glob("run_*.json")):
            with open(f) as fh:
                runs.append(json.load(fh))
    return runs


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

    # System info
    st.sidebar.markdown("**System**")
    st.sidebar.markdown(f"Pairs: `{len(config.ALL_PAIRS)}`")
    st.sidebar.markdown(f"Strategies: `{len(config.STRATEGY_NAMES)}`")
    st.sidebar.markdown(f"Timeframes: `H1, H4, D1`")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Strategy Families**")
    for family, ids in config.STRATEGY_FAMILIES.items():
        if family != "control":
            names = [config.STRATEGY_NAMES[i] for i in ids]
            st.sidebar.caption(f"_{family}_: {', '.join(names)}")

    return page


# ── Pages ────────────────────────────────────────────────────────
def page_leaderboard():
    st.title("🏆 Strategy Leaderboard")

    df, is_demo = load_leaderboard()

    if is_demo:
        st.info(
            "📋 **Showing demo data.** Run `python backtest_runner.py` with real OANDA data "
            "to populate with actual backtest results."
        )

    if df.empty:
        return

    # Summary metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    total = len(df)
    non_control = df[df["family"] != "control"] if "family" in df.columns else df
    shortlisted = int(df["shortlisted"].sum()) if "shortlisted" in df.columns else 0
    best_sortino = non_control["sortino"].max() if "sortino" in non_control.columns else 0
    avg_pf = non_control["profit_factor"].mean() if "profit_factor" in non_control.columns else 0

    col1.metric("Total Combos", total)
    col2.metric("Non-Control", len(non_control))
    col3.metric("Shortlisted", shortlisted)
    col4.metric("Best Sortino", f"{best_sortino:.2f}")
    col5.metric("Avg Profit Factor", f"{avg_pf:.2f}")

    st.markdown("---")

    # Filters
    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        family_options = sorted(df["family"].unique()) if "family" in df.columns else []
        family_filter = st.multiselect("Family", options=family_options, default=[])
    with col_b:
        pair_options = sorted(df["pair"].unique()) if "pair" in df.columns else []
        pair_filter = st.multiselect("Pair", options=pair_options, default=[])
    with col_c:
        tf_options = sorted(df["timeframe"].unique()) if "timeframe" in df.columns else []
        tf_filter = st.multiselect("Timeframe", options=tf_options, default=[])
    with col_d:
        show_controls = st.checkbox("Show Controls", value=False)

    filtered = df.copy()
    if family_filter:
        filtered = filtered[filtered["family"].isin(family_filter)]
    if pair_filter:
        filtered = filtered[filtered["pair"].isin(pair_filter)]
    if tf_filter:
        filtered = filtered[filtered["timeframe"].isin(tf_filter)]
    if not show_controls and "family" in filtered.columns:
        filtered = filtered[filtered["family"] != "control"]

    # Sort
    sort_col = st.selectbox(
        "Sort by",
        ["rank", "sortino", "calmar", "profit_factor", "win_rate", "total_trades", "max_drawdown"],
        index=1,
    )
    ascending = sort_col in ("rank", "max_drawdown")
    filtered = filtered.sort_values(sort_col, ascending=ascending)

    # Table
    format_dict = {}
    for col_name in ["win_rate"]:
        if col_name in filtered.columns:
            format_dict[col_name] = "{:.1%}"
    for col_name in ["sortino", "calmar", "profit_factor", "dsr", "tail_ratio", "recovery_factor"]:
        if col_name in filtered.columns:
            format_dict[col_name] = "{:.2f}"
    for col_name in ["max_drawdown"]:
        if col_name in filtered.columns:
            format_dict[col_name] = "{:.1%}"
    for col_name in ["expectancy", "bootstrap_5th_expectancy"]:
        if col_name in filtered.columns:
            format_dict[col_name] = "{:.5f}"
    for col_name in ["dsr_p_value"]:
        if col_name in filtered.columns:
            format_dict[col_name] = "{:.4f}"

    st.dataframe(
        filtered.style.format(format_dict),
        use_container_width=True,
        height=500,
    )

    # Charts
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### Sortino vs Max Drawdown")
        if "sortino" in filtered.columns and "max_drawdown" in filtered.columns:
            plot_df = filtered[filtered["total_trades"] > 0].copy()
            if not plot_df.empty:
                fig = px.scatter(
                    plot_df,
                    x="max_drawdown",
                    y="sortino",
                    color="family" if "family" in plot_df.columns else None,
                    size="total_trades" if "total_trades" in plot_df.columns else None,
                    size_max=20,
                    hover_data=["strategy_name", "pair", "timeframe", "profit_factor"],
                    labels={"max_drawdown": "Max Drawdown", "sortino": "Sortino Ratio"},
                )
                fig.update_layout(height=450, template="plotly_dark")
                fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)
                fig.add_vline(x=-0.25, line_dash="dash", line_color="orange", opacity=0.3)
                st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("### Top 15 by Sortino")
        top = filtered[filtered["total_trades"] > 0].head(15)
        if not top.empty and "sortino" in top.columns:
            fig = px.bar(
                top,
                x="strategy_name",
                y="sortino",
                color="family" if "family" in top.columns else None,
                hover_data=["pair", "timeframe", "profit_factor", "win_rate"],
                text="sortino",
            )
            fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig.update_layout(xaxis_tickangle=-45, height=450, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

    # Family comparison
    st.markdown("### Performance by Family")
    if "family" in filtered.columns and "sortino" in filtered.columns:
        family_stats = filtered[filtered["family"] != "control"].groupby("family").agg(
            avg_sortino=("sortino", "mean"),
            max_sortino=("sortino", "max"),
            avg_pf=("profit_factor", "mean"),
            avg_win_rate=("win_rate", "mean"),
            avg_dd=("max_drawdown", "mean"),
            count=("strategy_id", "count"),
        ).round(3).sort_values("avg_sortino", ascending=False)

        st.dataframe(family_stats, use_container_width=True)


def page_strategy_deep_dive():
    st.title("📈 Strategy Deep Dive")

    df, is_demo = load_leaderboard()
    if df.empty:
        st.warning("No results found.")
        return

    if is_demo:
        st.info("📋 Showing demo data.")

    # Strategy selector
    non_control = df[df["family"] != "control"] if "family" in df.columns else df
    strategies = sorted(non_control["strategy_name"].unique().tolist())
    selected = st.selectbox("Select Strategy", strategies)

    strat_df = df[df["strategy_name"] == selected]
    if strat_df.empty:
        return

    sid = strat_df["strategy_id"].iloc[0] if "strategy_id" in strat_df.columns else 0

    # Top metrics
    best = strat_df.sort_values("sortino", ascending=False).iloc[0]
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Best Sortino", f"{best.get('sortino', 0):.2f}")
    col2.metric("Best PF", f"{best.get('profit_factor', 0):.2f}")
    col3.metric("Win Rate", f"{best.get('win_rate', 0):.1%}")
    col4.metric("Max DD", f"{abs(best.get('max_drawdown', 0)):.1%}")
    col5.metric("Best Calmar", f"{best.get('calmar', 0):.2f}")
    col6.metric("Configs Tested", len(strat_df))

    st.markdown("---")

    # All configs
    st.markdown(f"### {selected} — All Configurations")
    display_cols = [
        "pair", "timeframe", "exit_variant", "total_trades", "win_rate",
        "profit_factor", "sortino", "calmar", "max_drawdown", "expectancy",
        "dsr", "dsr_p_value", "shortlisted",
    ]
    available_cols = [c for c in display_cols if c in strat_df.columns]
    st.dataframe(strat_df[available_cols].sort_values("sortino", ascending=False), use_container_width=True)

    # Charts
    col_left, col_right = st.columns(2)

    with col_left:
        # Heatmap: pair × timeframe
        st.markdown("### Sortino by Pair × Timeframe")
        if len(strat_df) > 1 and "pair" in strat_df.columns:
            pivot = strat_df.pivot_table(values="sortino", index="pair", columns="timeframe", aggfunc="max")
            if not pivot.empty:
                fig = px.imshow(
                    pivot, text_auto=".2f", color_continuous_scale="RdYlGn",
                    labels={"color": "Sortino"}, aspect="auto",
                )
                fig.update_layout(height=350, template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # Exit variant comparison
        st.markdown("### Exit Variant Comparison")
        if "exit_variant" in strat_df.columns:
            variant_stats = strat_df.groupby("exit_variant").agg(
                avg_sortino=("sortino", "mean"),
                avg_pf=("profit_factor", "mean"),
                avg_win=("win_rate", "mean"),
            ).round(3)
            fig = px.bar(variant_stats.reset_index(), x="exit_variant", y="avg_sortino",
                         color="exit_variant", text="avg_sortino",
                         title="Avg Sortino by Exit Type")
            fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig.update_layout(height=350, template="plotly_dark", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    # Trade log (demo)
    if is_demo:
        st.markdown("### Simulated Trade Log")
        trade_df = generate_demo_trades(sid)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(trade_df, x="pnl", nbins=40, title="PnL Distribution",
                               color_discrete_sequence=["#4ade80"])
            fig.add_vline(x=0, line_dash="dash", line_color="red")
            fig.update_layout(height=350, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            cumulative = trade_df["pnl"].cumsum()
            eq = config.INITIAL_EQUITY + cumulative
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=eq, mode="lines", name="Equity",
                                     line=dict(color="#4ade80", width=2)))
            fig.update_layout(title="Equity Curve", yaxis_title="Equity ($)",
                              height=350, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        # Drawdown
        eq_series = pd.Series(eq.values)
        peak = eq_series.cummax()
        dd = (eq_series - peak) / peak
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=dd, fill="tozeroy", name="Drawdown",
                                 line=dict(color="red", width=1), fillcolor="rgba(255,0,0,0.2)"))
        fig.update_layout(title="Drawdown", yaxis_title="Drawdown %",
                          height=250, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

        # Session breakdown
        col1, col2 = st.columns(2)
        with col1:
            session_pnl = trade_df.groupby("session")["pnl"].agg(["mean", "sum", "count"]).round(2)
            st.markdown("**PnL by Session**")
            st.dataframe(session_pnl, use_container_width=True)

        with col2:
            regime_pnl = trade_df.groupby("regime_bucket")["pnl"].agg(["mean", "sum", "count"]).round(2)
            st.markdown("**PnL by Regime**")
            st.dataframe(regime_pnl, use_container_width=True)

        st.markdown("**Recent Trades**")
        st.dataframe(trade_df.head(50), use_container_width=True)


def page_regime_analysis():
    st.title("🌍 Regime Analysis")

    regime_df, is_demo = load_regime_breakdown()

    if is_demo:
        st.info("📋 Showing demo data.")

    if regime_df.empty:
        st.warning("No regime data available.")
        return

    # Summary cards
    buckets = regime_df["regime_bucket"].unique() if "regime_bucket" in regime_df.columns else []
    cols = st.columns(len(buckets))
    for col, bucket in zip(cols, sorted(buckets)):
        bucket_data = regime_df[regime_df["regime_bucket"] == bucket]
        avg_sortino = bucket_data["sortino"].mean() if "sortino" in bucket_data.columns else 0
        total_trades = bucket_data["trades"].sum() if "trades" in bucket_data.columns else 0
        label = bucket.replace("_", " ").title()
        col.metric(label, f"Sortino: {avg_sortino:.2f}", f"{int(total_trades)} trades")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Sortino by Regime")
        if "regime_bucket" in regime_df.columns and "sortino" in regime_df.columns:
            fig = px.box(regime_df, x="regime_bucket", y="sortino", color="regime_bucket",
                         points="outliers")
            fig.update_layout(height=400, template="plotly_dark", showlegend=False,
                              xaxis_tickangle=-20)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Win Rate by Regime")
        if "regime_bucket" in regime_df.columns and "win_rate" in regime_df.columns:
            fig = px.box(regime_df, x="regime_bucket", y="win_rate", color="regime_bucket",
                         points="outliers")
            fig.add_hline(y=0.5, line_dash="dash", line_color="white", opacity=0.3)
            fig.update_layout(height=400, template="plotly_dark", showlegend=False,
                              xaxis_tickangle=-20)
            st.plotly_chart(fig, use_container_width=True)

    # Heatmap: strategy × regime
    st.markdown("### Strategy × Regime Heatmap")
    if "strategy_name" in regime_df.columns and "regime_bucket" in regime_df.columns:
        pivot = regime_df.pivot_table(values="sortino", index="strategy_name",
                                       columns="regime_bucket", aggfunc="mean")
        if not pivot.empty:
            fig = px.imshow(pivot, text_auto=".2f", color_continuous_scale="RdYlGn",
                            labels={"color": "Sortino"}, aspect="auto")
            fig.update_layout(height=max(500, len(pivot) * 35), template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

    # Table
    with st.expander("Full Regime Breakdown Table"):
        st.dataframe(regime_df, use_container_width=True)


def page_portfolio():
    st.title("💼 Portfolio View")

    df, is_demo = load_leaderboard()

    if is_demo:
        st.info("📋 Showing demo portfolio simulation.")

        # Generate demo portfolio equity curve
        np.random.seed(99)
        n_trades = 500
        pnls = np.random.normal(8, 40, n_trades)
        equity = config.INITIAL_EQUITY + np.cumsum(pnls)

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=equity, mode="lines", name="Portfolio Equity",
                                     line=dict(color="#4ade80", width=2)))
            fig.update_layout(title="Portfolio Equity Curve", yaxis_title="Equity ($)",
                              height=400, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            peak = np.maximum.accumulate(equity)
            dd = (equity - peak) / peak
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=dd, fill="tozeroy", name="Drawdown",
                                     line=dict(color="red", width=1),
                                     fillcolor="rgba(255,0,0,0.2)"))
            fig.update_layout(title="Portfolio Drawdown", yaxis_title="Drawdown",
                              height=400, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        # Currency exposure demo
        st.markdown("### Currency Exposure Over Time")
        currencies = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"]
        exposure_data = {}
        for c in currencies:
            exposure_data[c] = np.cumsum(np.random.normal(0, 0.3, 100))

        exp_df = pd.DataFrame(exposure_data)
        fig = go.Figure()
        for c in currencies:
            fig.add_trace(go.Scatter(y=exp_df[c], mode="lines", name=c, stackgroup="one"))
        fig.update_layout(title="Net Currency Exposure", height=400, template="plotly_dark",
                          yaxis_title="Net Exposure (positions)")
        st.plotly_chart(fig, use_container_width=True)

        # Portfolio metrics
        st.markdown("### Portfolio Metrics")
        total_pnl = pnls.sum()
        max_dd = dd.min()
        neg = pnls[pnls < 0]
        down_std = neg.std() if len(neg) > 1 else 1
        sortino = pnls.mean() / down_std

        cols = st.columns(6)
        cols[0].metric("Final Equity", f"${equity[-1]:,.0f}")
        cols[1].metric("Total PnL", f"${total_pnl:,.0f}")
        cols[2].metric("Sortino", f"{sortino:.2f}")
        cols[3].metric("Max Drawdown", f"{max_dd:.1%}")
        cols[4].metric("Win Rate", f"{(pnls > 0).mean():.1%}")
        cols[5].metric("Total Trades", n_trades)
    else:
        # Load real portfolio images
        eq_path = RESULTS_DIR / "portfolio_equity.png"
        if eq_path.exists():
            st.image(str(eq_path), caption="Portfolio Equity Curve")
        else:
            st.info("No portfolio equity curve. Run the backtest with strategies that get shortlisted.")

        exp_path = RESULTS_DIR / "exposure_heatmap.png"
        if exp_path.exists():
            st.image(str(exp_path), caption="Currency Exposure")

        slip_path = RESULTS_DIR / "slippage_sensitivity.png"
        if slip_path.exists():
            st.markdown("### Slippage Sensitivity")
            st.image(str(slip_path))

    # Portfolio rules (always show)
    st.markdown("### Portfolio Rules")
    rules = pd.DataFrame([
        {"Rule": "Max concurrent positions", "Value": str(config.MAX_CONCURRENT_POSITIONS)},
        {"Rule": "Max currency exposure", "Value": f"{config.MAX_CURRENCY_EXPOSURE_PCT:.1%} of equity"},
        {"Rule": "Correlation threshold", "Value": str(config.CORRELATION_THRESHOLD)},
        {"Rule": "Daily risk budget", "Value": f"{config.DAILY_PORTFOLIO_RISK_PCT:.1%}"},
        {"Rule": "Per-position risk", "Value": f"{config.PER_POSITION_RISK_PCT:.1%}"},
        {"Rule": "Diversity cap per family", "Value": str(config.ARCHETYPE_DIVERSITY_CAP)},
    ])
    st.dataframe(rules, use_container_width=True, hide_index=True)


def page_deployment():
    st.title("🔧 Deployment Config")

    deploy, is_demo = load_deployment_config()

    if deploy is None:
        st.warning("No deployment config available.")
        return

    if is_demo:
        st.info("📋 Showing demo deployment config.")

    # Account settings
    st.markdown("### Account Settings")
    account = deploy.get("account", {})
    cols = st.columns(5)
    cols[0].metric("Currency", account.get("currency", "USD"))
    cols[1].metric("Initial Equity", f"${account.get('initial_equity', 0):,.0f}")
    cols[2].metric("Position Risk", f"{account.get('per_position_risk_pct', 0):.1%}")
    cols[3].metric("Max Positions", account.get("max_concurrent_positions", 0))
    cols[4].metric("Daily Risk Cap", f"{account.get('daily_portfolio_risk_pct', 0):.1%}")

    st.markdown("---")

    # Deployed strategies
    strategies = deploy.get("strategies", [])
    if strategies:
        st.markdown(f"### Deployed Strategies ({len(strategies)})")
        for s in strategies:
            status_emoji = "🟢"
            with st.expander(
                f"{status_emoji} **{s.get('strategy_name', '')}** — "
                f"{s.get('pair', '')} {s.get('timeframe', '')} "
                f"({s.get('family', '')})"
            ):
                col1, col2, col3 = st.columns(3)
                metrics = s.get("backtest_metrics", {})

                with col1:
                    st.markdown("**Performance**")
                    for k, v in metrics.items():
                        if isinstance(v, float):
                            st.markdown(f"- {k}: `{v:.4f}`")
                        else:
                            st.markdown(f"- {k}: `{v}`")

                with col2:
                    st.markdown("**Parameters**")
                    params = s.get("parameters", {})
                    for k, v in params.items():
                        st.markdown(f"- {k}: `{v}`")
                    st.markdown(f"- exit: `{s.get('exit_variant', '')}`")
                    st.markdown(f"- session_filter: `{s.get('session_filter', False)}`")
                    st.markdown(f"- news_buffer: `{s.get('news_buffer_minutes', 30)} min`")

                with col3:
                    st.markdown("**Regime Filter**")
                    regime = s.get("regime_filter", {})
                    if regime:
                        for bucket, info in regime.items():
                            allowed = "✅" if info.get("allowed") else "❌"
                            st.markdown(
                                f"- {allowed} {bucket}: "
                                f"{info.get('trades', 0)} trades, "
                                f"exp={info.get('expectancy', 0):.5f}"
                            )
                    else:
                        st.info("No regime filter")

    st.markdown("---")

    # Kill switches
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### ⛔ Kill Switches")
        ks = deploy.get("kill_switches", {})
        for k, v in ks.items():
            label = k.replace("_", " ").title()
            st.markdown(f"- **{label}:** `{v}`")

    with col2:
        st.markdown("### 📝 Paper Trading Requirements")
        pt = deploy.get("paper_trading", {})
        for tf, reqs in pt.items():
            st.markdown(f"**{tf}:** {reqs}")

    # Reconciliation
    st.markdown("### 🔍 Reconciliation Thresholds")
    recon = deploy.get("reconciliation", {})
    recon_df = pd.DataFrame([
        {"Metric": k.replace("_", " ").title(), "Threshold": str(v)}
        for k, v in recon.items()
    ])
    st.dataframe(recon_df, use_container_width=True, hide_index=True)

    # Raw JSON
    with st.expander("📄 Raw JSON"):
        st.json(deploy)


def page_experiment_log():
    st.title("🧪 Experiment Log")

    runs = load_experiment_registry()

    if not runs:
        st.info(
            "No experiment runs recorded yet. Each run of `python backtest_runner.py` "
            "is logged here with config hashes for audit."
        )

        # Show what gets tracked
        st.markdown("### What Gets Tracked")
        st.markdown("""
        - **Config hash** (SHA-256) — ensures parameters weren't changed post-hoc
        - **Git commit** — links results to exact code version
        - **Data snapshot** — row counts, date ranges, data source per pair
        - **Results summary** — combos tested, filters passed, strategies shortlisted
        - **Random seeds** — for full reproducibility
        """)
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
