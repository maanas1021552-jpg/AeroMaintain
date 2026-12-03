"""AeroMaintain's interactive FD001 simulation dashboard."""

from dataclasses import dataclass
from pathlib import Path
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

MINT = "#B4ED97"
BLUE = "#8BB6FF"
AMBER = "#F8BE74"
SLATE = "#A4B4C3"
GRID = "#283936"
POLICIES = {
    "lookahead": ("Lookahead", MINT),
    GUARDED_SCHEDULER: ("Risk-limited lookahead", AMBER),
    "highest_risk": ("Highest risk first", BLUE),
    "first_come": ("First come", "#A997E8"),
    "fixed_age": ("Fixed age", SLATE),
    "run_to_failure": ("Run to failure", "#B88E96"),
}
PIXEL_PALETTE = {
    MINT: "#58D4C1", BLUE: "#C0D8F6", AMBER: "#FFCD91", SLATE: "#A6AFCD",
    "#A997E8": "#B598ED", "#B88E96": "#E88F91",
}

CSS = """
<style>
.block-container {max-width: 1490px; padding: 3.65rem 2.8rem 3rem;}
header[data-testid="stHeader"] {background: rgba(13,20,27,.95);}
section[data-testid="stSidebar"] {border-right: 1px solid #2c3a39;}
div[data-testid="stMetric"] {
  padding: .85rem 1.1rem; background: #152129; border: 1px solid #2c3c3d;
  border-radius: 14px; font-variant-numeric: tabular-nums;
}
div[data-testid="stMetricValue"] {font-weight: 670; letter-spacing: -.045em;}
button[data-testid^="stBaseButton-primary"] {color: #14251a; font-weight: 710;}
button[data-testid^="stBaseButton-secondary"] {border-color: #486052;}
.hero {
  display: grid; grid-template-columns: 1.65fr 1fr; align-items: center; gap: 2rem;
  background: radial-gradient(ellipse at 95% 25%, #254434 0, transparent 63%),
              linear-gradient(125deg, #192820, #111b24 78%);
  border: 1px solid #394c3c; border-radius: 20px; padding: 1.65rem 2rem;
}
.hero h1 {font-size: clamp(2.25rem, 5vw, 4.25rem); line-height: 1; margin: .48rem 0 .55rem;
          padding: 0; letter-spacing: -.075em; font-weight: 770; color: #f4f8ef;}
.hero p {color: #bccdc1; margin: 0; font-size: 1rem;}
.overline {color: #b4ed97; letter-spacing: .13em; font-size: .69rem;
           text-transform: uppercase; font-weight: 680;}
.process {display: grid; grid-template-columns: 1fr; gap: .45rem; margin: 0; padding: 0;
          list-style: none; color: #e5eedf; font-size: .83rem;}
.process li {display: flex; justify-content: space-between; gap: 1rem; align-items: center;
             padding: .54rem .68rem; border: 1px solid #435748; border-radius: 8px;
             background: rgba(15,29,23,.5);}
.process span {color: #a8c3ac; font-size: .72rem; white-space: nowrap;}
[data-testid="stRadio"] [role="radiogroup"] {gap: .4rem; flex-wrap: wrap;}
[data-testid="stRadio"] [role="radiogroup"] label {
  border: 1px solid #2a3b38; border-radius: 9px; padding: .37rem .65rem;
  background: #172229; margin: 0;
}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
  border-color: #79976c; background: #293a2c;
}
.st-key-demo_2, .st-key-demo_4 {border-radius: 16px; border-color: #38483d;
                           background: linear-gradient(165deg, #1b2828, #141e25 72%);}
.demo-card h3 {font-size: 1.44rem; padding: .25rem 0 .62rem; letter-spacing: -.02em;}
.demo-card .result {display: flex; align-items: center; justify-content: space-between;
                    gap: .8rem; padding: .47rem 0; border-top: 1px solid #37453e;}
.demo-card .result strong {color: #f1f5ee;}
.demo-card .result span {color: #bac6bd; font-size: .87rem; text-align: right;}
.demo-card .preferred strong {color: #b4ed97;}
@media (max-width: 760px) {
  .block-container {padding: 2.7rem 1rem;}
  .hero {grid-template-columns: 1fr; gap: 1.2rem; padding: 1.3rem 1.15rem;}
}
</style>
"""

PIXEL_CSS = """
<style>
[data-testid="stAppViewContainer"], header[data-testid="stHeader"] {background: #17182a;}
section[data-testid="stSidebar"] {background: #242840; border-color: #65618a;}
.st-key-pixel_hangar {
  background: #2c365c; border: 2px solid #8180a9; border-radius: 0;
  box-shadow: 5px 5px 0 #111322; padding: .55rem .7rem;
}
.st-key-pixel_hangar img {image-rendering: pixelated; max-height: 310px; object-fit: contain;}
.pixel-label, .overline, .st-key-pixel_hangar h1 {
  font-family: ui-monospace, monospace; color: #ffcd91;
}
.pixel-label {margin: 0; letter-spacing: .09em; font-size: .76rem;}
.sr-only {
  position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
  overflow: hidden; clip-path: inset(50%); white-space: nowrap;
}
.st-key-demo_2, .st-key-demo_4, div[data-testid="stMetric"] {
  background: #282a43; border: 2px solid #65618a; border-radius: 0;
  box-shadow: 4px 4px 0 #111322;
}
.demo-card h3, [data-testid="stMetricValue"], [data-testid="stMain"] h2 {
  font-family: ui-monospace, monospace;
}
.demo-card .result {border-color: #575574;}
.demo-card .preferred strong {color: #ffcd91;}
[data-testid="stRadio"] [role="radiogroup"] label {
  border-radius: 0; background: #292c45; border-color: #65618a;
}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
  background: #4b4059; border-color: #ffcd91;
}
button[data-testid^="stBaseButton-primary"], button[data-testid^="stBaseButton-secondary"] {
  border-radius: 0; box-shadow: 3px 3px 0 #111322;
}
button[data-testid^="stBaseButton-primary"] {
  background: #ffcd91; border-color: #ffcd91; color: #2b233b;
}
button[data-testid^="stBaseButton-secondary"] {border-color: #a092b8;}
</style>
"""

FILES = (
    RAW_DIR / "train_FD001.txt", RAW_DIR / "test_FD001.txt",
    RAW_DIR / "RUL_FD001.txt", MODEL_PATH, RISK_MODEL_PATH,
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = PROJECT_ROOT / "results/evaluation/policy_metrics.csv"
PIXEL_BANNER = PROJECT_ROOT / "docs/assets/aeromaintain-cinematic-flyby.gif"
VIEWS = ("Demo", "Fleet overview", "Engine health", "Bay schedule", "Policy comparison")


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


def control_values(defaults: Scenario) -> dict:
    return dict(
        control_bays=defaults.bays, control_duration=defaults.duration,
        control_threshold=round(defaults.risk_threshold * 100), control_use_limit=False,
        control_limit=round(DEFAULT_RISK_LIMIT * 100), control_planned=defaults.costs.planned_service,
        control_repair=defaults.costs.unplanned_repair, control_disruption=defaults.costs.disruption,
        control_unused=defaults.costs.unused_life_per_cycle,
    )


def demo_preset(bays: int) -> None:
    defaults = Scenario(bays=bays)
    st.session_state.update(control_values(defaults), active_scenario=defaults, view="Policy comparison")


def scenario_controls() -> Scenario:
    defaults = Scenario()
    for key, value in control_values(defaults).items():
        st.session_state.setdefault(key, value)
    st.sidebar.header("Scenario controls")
    with st.sidebar.form("scenario"):
        bays = st.slider("Service bays", 1, 8, key="control_bays")
        duration = st.slider("Service duration (cycles)", 1, 20, key="control_duration")
        threshold = st.slider("Queue risk threshold", 10, 90, step=5, key="control_threshold",
                              format="%d%%", help="Applied to the two predictive queue rules.")
        use_limit = st.checkbox("Limit risk at service", key="control_use_limit", help=(
            "Add a lookahead policy that minimizes over-limit plans first, then cost."
        ))
        limit = st.slider(
            "Service-date risk limit", 0, 50, step=5, format="%d%%", key="control_limit",
            help="Used only when the service-date risk limit is enabled.",
        )
        with st.expander("Cost assumptions ($)"):
            planned = st.number_input("Planned service", 0, 500_000, step=1_000, key="control_planned")
            repair = st.number_input("Unplanned repair", 0, 500_000, step=1_000, key="control_repair")
            disruption = st.number_input(
                "Disruption per failure", 0, 500_000, step=1_000, key="control_disruption"
            )
            unused = st.number_input("Unused life per cycle", 0, 10_000, step=50, key="control_unused")
        if st.form_submit_button("Run scenario", type="primary", width="stretch"):
            st.session_state["active_scenario"] = Scenario(
                bays, duration, threshold / 100, MaintenanceCosts(planned, repair, disruption, unused),
                limit / 100 if use_limit else None,
            )
            if st.session_state.get("view", "Demo") == "Demo":
                st.session_state["view"] = "Policy comparison"
    st.sidebar.caption("All engines start together. Each planned service occupies one bay.")
    return st.session_state.get("active_scenario", Scenario())


def demo_view() -> None:
    st.subheader("When does planning ahead pay off?")
    st.caption("20 reserved FD001 engines · 10 cycles per service · benchmark cost assumptions")
    recorded = pd.read_csv(BENCHMARK)
    for bay_count, column in zip((2, 4), st.columns(2, gap="medium")):
        policies = recorded.loc[recorded["bays"].eq(bay_count)].set_index("policy")
        contenders = policies.loc[["highest_risk", "lookahead"]].sort_values("mean_cost")
        winner = contenders.index[0]
        with column, st.container(border=True, key=f"demo_{bay_count}"):
            comparisons = []
            for policy, result in contenders.iterrows():
                preferred = " preferred" if policy == winner else ""
                failures = int(result["unplanned_failures"])
                outcome = "failure" if failures == 1 else "failures"
                comparisons.append(
                    f'<div class="result{preferred}"><strong>{POLICIES[policy][0]}</strong>'
                    f'<span>${result["mean_cost"]:,.0f} / engine · {failures} {outcome}</span></div>'
                )
            parts = "".join(comparisons)
            st.markdown(
                f'<div class="demo-card"><div class="overline">{bay_count} service bays</div>'
                f'<h3>{POLICIES[winner][0]} costs less</h3>{parts}</div>',
                unsafe_allow_html=True,
            )
            st.button(f"Run {bay_count}-bay demo", on_click=demo_preset, args=(bay_count,),
                      type="primary" if bay_count == 4 else "secondary", width="stretch")
    st.caption("Demo buttons reset the controls to the benchmark settings. First-come and "
               "highest-risk-first tied at two bays in this replay.")


def style_chart(fig: go.Figure, height: int = 345) -> go.Figure:
    pixel = st.session_state.get("pixel_mode", False)
    grid = "#403e59" if pixel else GRID
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#DDD8EB" if pixel else "#BDC9D3",
                  family="ui-monospace, monospace" if pixel else "system-ui, sans-serif", size=12),
        margin=dict(l=10, r=24, t=14, b=20), height=height,
        hoverlabel=dict(bgcolor="#192936", font_color="#F5FAFD"),
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, automargin=True)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, automargin=True)
    return fig


def chart_color(color: str) -> str:
    if st.session_state.get("pixel_mode", False):
        return PIXEL_PALETTE.get(color, color)
    return color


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
            marker_color=chart_color(MINT),
            hovertemplate="Probability band %{x}<br>Engines %{y}<extra></extra>",
        ))
        distribution.add_vline(x=threshold, line_color=chart_color(AMBER), line_dash="dash")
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
                line=dict(color=chart_color(color), width=2),
                fill="tozeroy" if column == "risk" else None,
                fillcolor="rgba(113,229,199,.10)", name=title,
            ))
            if column == "risk":
                fig.add_hline(y=threshold, line_color=chart_color(AMBER), line_dash="dash")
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
            marker_color=chart_color(POLICIES[picked][1]), showlegend=False,
            hovertemplate=f"ENG {row.engine_id:03d}<br>Start {row.event_cycle}"
                          f"<br>End {available[bay]}{booked_risk}<extra></extra>",
        )
    failed = selected.loc[selected["unplanned_failure"]]
    if not failed.empty:
        names.append("Failure")
        fig.add_scatter(
            x=failed["event_cycle"], y=["Failure"] * len(failed), mode="markers",
            marker=dict(color=chart_color(AMBER), size=10, symbol="x"), showlegend=False,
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
    colors = [chart_color(POLICIES[name][1]) for name in ranking["policy"]]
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
                          marker_color=chart_color(color),
                          hovertemplate="%{y}<br>$%{x:,.0f}<extra>%{fullData.name}</extra>")
        chart.update_layout(barmode="stack", legend=dict(orientation="h", y=-.2))
        chart.update_xaxes(title="Mean cost per engine", tickprefix="$")
        chart.update_yaxes(autorange="reversed", showgrid=False)
        show_chart(style_chart(chart, 295), "cost_breakdown")


def show_header(pixel: bool) -> None:
    if pixel:
        with st.container(border=True, key="pixel_hangar"):
            st.markdown(
                '<h1 class="sr-only">AeroMaintain</h1>'
                '<p class="pixel-label">NASA C-MAPSS / FD001 · Simulated fleet</p>',
                unsafe_allow_html=True,
            )
            st.image(PIXEL_BANNER, width="stretch")
        return
    st.markdown(
        '<div class="hero">'
        '<div><div class="overline">NASA C-MAPSS / FD001</div><h1>AeroMaintain</h1>'
        '<p>Fleet maintenance planning for simulated turbofan engines.</p></div>'
        '<ol class="process" aria-label="Maintenance decision pipeline">'
        '<li>Sensor readings <span>Operating data</span></li>'
        '<li>Failure risk <span>20-cycle horizon</span></li>'
        '<li>Bay reservations <span>Rolling schedule</span></li></ol></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="AeroMaintain", page_icon="✈", layout="wide",
                       initial_sidebar_state="expanded")
    pixel = st.sidebar.toggle("Pixel mode", key="pixel_mode",
                              help="Show the cinematic pixel-art flyby and arcade palette.")
    st.markdown(CSS + (PIXEL_CSS if pixel else ""), unsafe_allow_html=True)
    show_header(pixel)
    missing = [str(path.relative_to(RAW_DIR.parents[1])) for path in FILES if not path.is_file()]
    if missing:
        st.error("Missing local inputs: " + ", ".join(missing))
        st.info("Place the three FD001 files in data/raw, then run the two model setup commands.")
        st.code(".venv/bin/python -m src.predict_rul\n.venv/bin/python -m src.failure_risk")
        st.stop()

    versions = tuple(path.stat().st_mtime_ns for path in FILES)
    scenario = scenario_controls()
    view = st.radio("Dashboard view", VIEWS, horizontal=True, label_visibility="collapsed", key="view")
    if view == "Demo":
        demo_view()
        return

    fleet, history, _, _ = load_fleet(versions)
    metrics, events = run_scenario(scenario, versions)
    lowest_cost = metrics.loc[metrics["mean_cost"].idxmin()]
    cards = st.columns(4)
    cards[0].metric("Simulated engines", f"{fleet['engine_id'].nunique()}")
    cards[1].metric("Service capacity", f"{scenario.bays} {'bay' if scenario.bays == 1 else 'bays'}")
    cards[2].metric("Lowest cost / engine", f"${lowest_cost['mean_cost']:,.0f}",
                    help=POLICIES[lowest_cost["policy"]][0])
    cards[3].metric("Fewest unplanned failures", f"{int(metrics['unplanned_failures'].min())}")
    settings = f"{scenario.duration} cycles per job · {scenario.risk_threshold:.0%} queue threshold"
    if scenario.service_risk_limit is not None:
        settings += f" · {scenario.service_risk_limit:.0%} service-date risk limit"
    st.caption(f"Active scenario · {settings} · hypothetical costs")

    if view == "Fleet overview":
        fleet_view(history, scenario.risk_threshold)
    elif view == "Engine health":
        engine_view(history, scenario.risk_threshold)
    elif view == "Bay schedule":
        schedule_view(events, scenario)
    else:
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
