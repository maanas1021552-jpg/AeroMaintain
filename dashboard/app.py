"""AeroMaintain's interactive FD001 simulation dashboard."""

from dataclasses import dataclass
from typing import Optional

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import RAW_DIR, SENSORS, load_fd001
from src.evaluate_holdouts import policy_splits, score_policies
from src.failure_risk import RISK_MODEL_PATH, predict_failure_risk
from src.maintenance_cost import MaintenanceCosts
from src.predict_rul import MODEL_PATH, predict_rul
from src.scheduler import DEFAULT_RISK_LIMIT, GUARDED_SCHEDULER, ServiceRiskLimit, service_forecasts

MINT = "#71E5C7"
BLUE = "#8BB6FF"
AMBER = "#F8BE74"
SLATE = "#A4B4C3"
GRID = "#233542"
POLICIES = {
    "lookahead": ("Lookahead", MINT),
    GUARDED_SCHEDULER: ("Risk-limited lookahead", AMBER),
    "highest_risk": ("Highest risk first", BLUE),
    "first_come": ("First come", "#A997E8"),
    "fixed_age": ("Fixed age", SLATE),
    "run_to_failure": ("Run to failure", "#B88E96"),
}

CSS = """
<style>
.block-container {max-width: 1500px; padding: 2.1rem 2.8rem 3rem;}
header[data-testid="stHeader"] {background: rgba(11,18,26,.94);}
section[data-testid="stSidebar"] {border-right: 1px solid #263743;}
div[data-testid="stMetric"] {
  padding: 1rem 1.15rem; background: #111e28; border: 1px solid #253746;
  border-radius: 12px; font-variant-numeric: tabular-nums;
}
div[data-testid="stMetricValue"] {font-weight: 670; letter-spacing: -.045em;}
button[data-testid="stBaseButton-primaryFormSubmit"] {color: #0B2420; font-weight: 700;}
.hero {
  background: radial-gradient(ellipse at 89% -15%, #224b4b, transparent 55%),
              linear-gradient(110deg, #101d28, #142730);
  border: 1px solid #2b424d; border-radius: 16px; padding: 1.8rem 2rem;
  margin-bottom: .4rem;
}
.hero h1 {font-size: clamp(2.25rem, 5vw, 3.75rem); line-height: 1; margin: .4rem 0 .75rem;
          padding: 0; letter-spacing: -.065em;}
.hero p {color: #b6c7d3; margin: 0; max-width: 70ch;}
.hero .source {color: #91e1ce; letter-spacing: .11em; font-size: .72rem;
               text-transform: uppercase; font-weight: 650;}
@media (max-width: 760px) {
  .block-container {padding: 2.7rem 1rem;}
  .hero {padding: 1.3rem 1.15rem;}
}
</style>
"""

FILES = (
    RAW_DIR / "train_FD001.txt", RAW_DIR / "test_FD001.txt",
    RAW_DIR / "RUL_FD001.txt", MODEL_PATH, RISK_MODEL_PATH,
)


@dataclass(frozen=True)
class Scenario:
    bays: int = 4
    duration: int = 10
    risk_threshold: float = .50
    costs: MaintenanceCosts = MaintenanceCosts()
    service_risk_limit: Optional[float] = None


@st.cache_data(show_spinner="Loading FD001 fleet and saved models…")
def load_fleet(file_versions: tuple[int, ...]):
    train, _, _ = load_fd001()
    reference, fleet = policy_splits(train)
    model, calibrator = joblib.load(MODEL_PATH), joblib.load(RISK_MODEL_PATH)
    operating = fleet.loc[fleet["rul"].gt(0)]
    prediction = predict_rul(model, operating)
    risk = predict_failure_risk(calibrator, prediction)
    history = operating.assign(predicted_rul=prediction, risk=risk)
    return fleet, history, predict_rul(model, reference), reference["rul"]


@st.cache_data(show_spinner="Replaying policies and reserving bays…", max_entries=20)
def run_scenario(scenario: Scenario, file_versions: tuple[int, ...]):
    fleet, history, reference_prediction, reference_rul = load_fleet(file_versions)
    forecasts, risk_by_delay = service_forecasts(
        history["predicted_rul"], reference_prediction, reference_rul, scenario.costs
    )
    limit = (None if scenario.service_risk_limit is None
             else ServiceRiskLimit(risk_by_delay, scenario.service_risk_limit))
    return score_policies(
        fleet, history["risk"], forecasts, capacities=(scenario.bays,),
        duration=scenario.duration, threshold=scenario.risk_threshold, costs=scenario.costs,
        service_limit=limit,
    )


def scenario_controls() -> Scenario:
    st.sidebar.header("Scenario")
    with st.sidebar.form("scenario"):
        bays = st.slider("Service bays", 1, 8, 4)
        duration = st.slider("Service duration (cycles)", 1, 20, 10)
        threshold = st.slider("Queue risk threshold", 10, 90, 50, 5,
                              format="%d%%", help="Applied to the two predictive queue rules.")
        use_limit = st.checkbox("Limit risk at service", help=(
            "Add a lookahead policy that minimizes over-limit plans first, then cost."
        ))
        limit = st.slider(
            "Service-date risk limit", 0, 50, round(DEFAULT_RISK_LIMIT * 100), 5, format="%d%%",
            help="Used only when the service-date risk limit is enabled.",
        )
        with st.expander("Cost assumptions ($)"):
            planned = st.number_input("Planned service", 0, 500_000, 20_000, 1_000)
            repair = st.number_input("Unplanned repair", 0, 500_000, 70_000, 1_000)
            disruption = st.number_input("Disruption per failure", 0, 500_000, 30_000, 1_000)
            unused = st.number_input("Unused life per cycle", 0, 10_000, 500, 50)
        if st.form_submit_button("Run scenario", type="primary", width="stretch"):
            st.session_state["active_scenario"] = Scenario(
                bays, duration, threshold / 100, MaintenanceCosts(planned, repair, disruption, unused),
                limit / 100 if use_limit else None,
            )
    st.sidebar.caption("All engines start together. Each planned service occupies one bay.")
    return st.session_state.get("active_scenario", Scenario())


def style_chart(fig: go.Figure, height: int = 345) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#BDC9D3", family="system-ui, sans-serif", size=12),
        margin=dict(l=10, r=24, t=14, b=20), height=height,
        hoverlabel=dict(bgcolor="#192936", font_color="#F5FAFD"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    return fig


def show_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, theme=None, key=key,
                    config={"displayModeBar": False, "scrollZoom": False})


def fleet_view(history: pd.DataFrame, threshold: float) -> None:
    cycle = st.slider("Fleet observation cycle", 1, int(history["cycle"].max()), 180)
    snapshot = history.loc[history["cycle"].eq(cycle)].sort_values("risk", ascending=False)
    left, right = st.columns([1.35, 1], gap="medium")
    with left, st.container(border=True):
        st.subheader("Fleet risk ranking")
        st.caption("Operating engines in the original simulated trajectories at this cycle.")
        ranking = snapshot[["engine_id", "predicted_rul", "risk"]].rename(columns={
            "engine_id": "Engine", "predicted_rul": "Predicted RUL", "risk": "20-cycle risk",
        }).reset_index(drop=True)
        ranking["Engine"] = ranking["Engine"].map(lambda engine: f"ENG {engine:03d}")
        ranking["20-cycle risk"] *= 100
        st.dataframe(ranking, hide_index=True, height=335, column_config={
            "Predicted RUL": st.column_config.NumberColumn("Predicted RUL", format="%.1f cycles"),
            "20-cycle risk": st.column_config.ProgressColumn("20-cycle risk", min_value=0,
                                                            max_value=100, format="%.1f%%"),
        })
    with right, st.container(border=True):
        st.subheader("Risk distribution")
        st.caption(f"{len(snapshot)} operating · {snapshot['risk'].ge(threshold).sum()} at or above the queue threshold")
        distribution = go.Figure(go.Histogram(
            x=snapshot["risk"], xbins=dict(start=0, end=1.01, size=.1),
            marker_color=MINT, hovertemplate="Probability band %{x}<br>Engines %{y}<extra></extra>",
        ))
        distribution.add_vline(x=threshold, line_color=AMBER, line_dash="dash")
        distribution.update_xaxes(range=[0, 1.02], tickformat=".0%", title="Failure risk within 20 cycles")
        distribution.update_yaxes(title="Engines", dtick=1)
        show_chart(style_chart(distribution, 326), "risk_distribution")


def engine_view(history: pd.DataFrame, threshold: float) -> None:
    selectors = st.columns(2)
    engine = selectors[0].selectbox("Engine", sorted(history["engine_id"].unique()),
                                    format_func=lambda item: f"ENG {item:03d}")
    sensor = selectors[1].selectbox("Sensor", SENSORS, index=10,
                                    format_func=lambda item: item.replace("_", " ").title())
    trace = history.loc[history["engine_id"].eq(engine)].sort_values("cycle")
    cycle = st.slider("Observation cycle", 1, int(trace["cycle"].max()),
                      min(150, int(trace["cycle"].max())), key=f"observation_{engine}")
    visible = trace.loc[trace["cycle"].le(cycle)]
    selected = visible.iloc[-1]
    readings = st.columns(3)
    readings[0].metric("Predicted remaining life", f"{selected['predicted_rul']:.1f} cycles")
    readings[1].metric("Failure risk in 20 cycles", f"{selected['risk']:.1%}")
    readings[2].metric("Observed sensor reading", f"{selected[sensor]:.4g}")

    left, right = st.columns(2, gap="medium")
    for panel, title, column, color in [
        (left, "Sensor history", sensor, BLUE), (right, "Estimated failure risk", "risk", MINT)
    ]:
        with panel, st.container(border=True):
            st.subheader(title)
            fig = go.Figure(go.Scatter(
                x=visible["cycle"], y=visible[column], mode="lines",
                line=dict(color=color, width=2), fill="tozeroy" if column == "risk" else None,
                fillcolor="rgba(113,229,199,.10)", name=title,
            ))
            if column == "risk":
                fig.add_hline(y=threshold, line_color=AMBER, line_dash="dash")
                fig.update_yaxes(range=[0, 1.03], tickformat=".0%")
            fig.update_xaxes(title="Operating cycle")
            show_chart(style_chart(fig), f"engine_{column}")


def schedule_view(events: pd.DataFrame, scenario: Scenario) -> None:
    options = [policy for policy in POLICIES if events["policy"].eq(policy).any()]
    picked = st.selectbox("Schedule policy", options, format_func=lambda item: POLICIES[item][0])
    selected = events.loc[events["policy"].eq(picked)].sort_values(["event_cycle", "engine_id"])
    st.caption("Bars show planned bay occupancy. Failure markers use realized simulated outcomes.")
    fig = go.Figure()
    available = [0] * scenario.bays
    names = [f"Bay {index + 1}" for index in range(scenario.bays)]
    for row in selected.loc[~selected["unplanned_failure"]].itertuples():
        bay = min(range(scenario.bays), key=available.__getitem__)
        available[bay] = row.event_cycle + scenario.duration
        booked_risk = ""
        if picked == GUARDED_SCHEDULER:
            booked_risk = f"<br>Estimated risk before service {row.planned_service_risk:.1%}"
        fig.add_bar(
            x=[scenario.duration], base=[row.event_cycle], y=[names[bay]], orientation="h",
            marker_color=POLICIES[picked][1], showlegend=False,
            hovertemplate=f"ENG {row.engine_id:03d}<br>Start {row.event_cycle}"
                          f"<br>End {available[bay]}{booked_risk}<extra></extra>",
        )
    failed = selected.loc[selected["unplanned_failure"]]
    if not failed.empty:
        names.append("Failure")
        fig.add_scatter(
            x=failed["event_cycle"], y=["Failure"] * len(failed), mode="markers",
            marker=dict(color=AMBER, size=10, symbol="x"), showlegend=False,
            text=failed["engine_id"].map(lambda engine: f"ENG {engine:03d}"),
            hovertemplate="%{text}<br>Failure at cycle %{x}<extra></extra>",
        )
    fig.update_layout(barmode="overlay", bargap=.48)
    fig.update_xaxes(title="Fleet cycle")
    fig.update_yaxes(categoryorder="array", categoryarray=names, autorange="reversed")
    show_chart(style_chart(fig, max(260, 38 * len(names) + 90)), "bay_schedule")
    st.download_button("Download schedule CSV", selected.to_csv(index=False).encode(),
                       file_name=f"aeromaintain-{picked}.csv", mime="text/csv", on_click="ignore")


def policy_view(metrics: pd.DataFrame, costs: MaintenanceCosts) -> None:
    ranking = metrics.sort_values("mean_cost")
    labels = [POLICIES[name][0] for name in ranking["policy"]]
    colors = [POLICIES[name][1] for name in ranking["policy"]]
    left, right = st.columns(2, gap="medium")
    for panel, title, field, chart_key in [
        (left, "Cost per engine", "mean_cost", "cost"),
        (right, "Unplanned failures", "unplanned_failures", "failure"),
    ]:
        with panel, st.container(border=True):
            st.subheader(title)
            values = ranking[field]
            text = [f"${value:,.0f}" if chart_key == "cost" else f"{value:d}" for value in values]
            fig = go.Figure(go.Bar(
                x=values, y=labels, orientation="h", marker_color=colors,
                text=text, textposition="outside", cliponaxis=False, hoverinfo="skip",
            ))
            fig.update_xaxes(range=[0, max(1, values.max()) * 1.25],
                             tickprefix="$" if chart_key == "cost" else "", rangemode="tozero")
            fig.update_yaxes(autorange="reversed", showgrid=False)
            show_chart(style_chart(fig, 290), chart_key)
    comparison = ranking.assign(policy=labels).rename(columns={
        "policy": "Policy", "mean_unused_cycles": "Unused cycles / engine",
        "mean_cost": "Cost / engine", "unplanned_failures": "Failures",
    })
    st.dataframe(
        comparison[["Policy", "Cost / engine", "Failures", "Unused cycles / engine"]],
        hide_index=True,
        column_config={
            "Cost / engine": st.column_config.NumberColumn(format="dollar"),
            "Unused cycles / engine": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    with st.expander("Cost breakdown"):
        failures = ranking["unplanned_failures"] / ranking["engines"]
        chart = go.Figure()
        for name, values, color in [
            ("Planned service", (1 - failures) * costs.planned_service, MINT),
            ("Unplanned repair", failures * costs.unplanned_repair, BLUE),
            ("Disruption", failures * costs.disruption, AMBER),
            ("Unused life", ranking["mean_unused_cycles"] * costs.unused_life_per_cycle, SLATE),
        ]:
            chart.add_bar(name=name, x=values, y=labels, orientation="h",
                          marker_color=color, hovertemplate="%{y}<br>$%{x:,.0f}<extra>%{fullData.name}</extra>")
        chart.update_layout(barmode="stack", legend=dict(orientation="h", y=-.2))
        chart.update_xaxes(title="Mean cost per engine", tickprefix="$")
        chart.update_yaxes(autorange="reversed", showgrid=False)
        show_chart(style_chart(chart, 295), "cost_breakdown")


def main() -> None:
    st.set_page_config(page_title="AeroMaintain", page_icon="✈", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><div class="source">NASA C-MAPSS FD001 · Simulated fleet</div>'
        '<h1>AeroMaintain</h1>'
        '<p>Explore engine health and compare maintenance decisions under limited bay capacity.</p></div>',
        unsafe_allow_html=True,
    )
    missing = [str(path.relative_to(RAW_DIR.parents[1])) for path in FILES if not path.is_file()]
    if missing:
        st.error("Missing local inputs: " + ", ".join(missing))
        st.info("Place the three FD001 files in data/raw, then run the two model setup commands.")
        st.code(".venv/bin/python -m src.predict_rul\n.venv/bin/python -m src.failure_risk")
        st.stop()

    versions = tuple(path.stat().st_mtime_ns for path in FILES)
    scenario = scenario_controls()
    fleet, history, _, _ = load_fleet(versions)
    metrics, events = run_scenario(scenario, versions)
    optimized = metrics.loc[metrics["policy"].eq("lookahead")].iloc[0]
    cards = st.columns(4)
    cards[0].metric("Engine trajectories", f"{fleet['engine_id'].nunique()}")
    cards[1].metric("Active scenario capacity", f"{scenario.bays} bays")
    cards[2].metric("Lookahead cost / engine", f"${optimized['mean_cost']:,.0f}")
    cards[3].metric("Lookahead failures", f"{int(optimized['unplanned_failures'])}")
    settings = f"{scenario.duration} cycles per job · {scenario.risk_threshold:.0%} queue threshold"
    if scenario.service_risk_limit is not None:
        settings += f" · {scenario.service_risk_limit:.0%} service-date risk limit"
    st.caption(f"Active scenario · {settings} · hypothetical costs")

    overview, engine, schedule, policies = st.tabs(
        ["Fleet overview", "Engine health", "Bay schedule", "Policy comparison"]
    )
    with overview:
        fleet_view(history, scenario.risk_threshold)
    with engine:
        engine_view(history, scenario.risk_threshold)
    with schedule:
        schedule_view(events, scenario)
    with policies:
        policy_view(metrics, scenario.costs)
        if scenario.service_risk_limit is not None:
            planned = events.loc[events["policy"].eq(GUARDED_SCHEDULER), "planned_service_risk"]
            exceptions = planned.gt(scenario.service_risk_limit).sum()
            replans = int(metrics.loc[metrics["policy"].eq(GUARDED_SCHEDULER),
                                      "planning_cycles_with_exceptions"].iloc[0])
            st.caption(f"Risk limit · {replans} planning cycles required an exception. "
                       f"{exceptions} completed bookings exceeded the estimated limit when planned.")
    st.caption("Research prototype using simulated engines. Scenario outcomes depend on the displayed assumptions.")


if __name__ == "__main__":
    main()
