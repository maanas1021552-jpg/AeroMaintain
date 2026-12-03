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

MINT = "#58D4C1"
BLUE = "#C0D8F6"
AMBER = "#FFCD91"
SLATE = "#A6AFCD"
GRID = "#494460"
CHART_INK = "#F5EEF9"
POLICIES = {
    "lookahead": ("Lookahead", MINT),
    GUARDED_SCHEDULER: ("Risk-limited lookahead", AMBER),
    "highest_risk": ("Highest risk first", BLUE),
    "first_come": ("First come", "#B598ED"),
    "fixed_age": ("Fixed age", SLATE),
    "run_to_failure": ("Run to failure", "#E88F91"),
}
CSS = """
<style>
.block-container {max-width: 1490px; padding: 3.65rem 2.8rem 3rem;}
header[data-testid="stHeader"] {background: #17182a;}
section[data-testid="stSidebar"] {border-right: 2px solid #65618a;}
section[data-testid="stSidebar"] h2, [data-testid="stMain"] h2,
.demo-card h3, div[data-testid="stMetricValue"] {font-family: ui-monospace, monospace;}
.st-key-pixel_hangar {
  background: #242845; border: 2px solid #8180a9; border-radius: 0;
  box-shadow: 5px 5px 0 #111322; padding: .55rem .7rem;
}
.st-key-pixel_hangar img {image-rendering: pixelated; max-height: 310px; object-fit: contain;}
.sr-only {
  position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
  overflow: hidden; clip-path: inset(50%); white-space: nowrap;
}
.overline {
  color: #ffcd91; font: 700 .69rem ui-monospace, monospace;
  letter-spacing: .12em; text-transform: uppercase;
}
.st-key-demo_2, .st-key-demo_4, [class*="st-key-plot_panel_"], [data-testid="stForm"],
div[data-testid="stMetric"], [data-testid="stExpander"] details,
[data-testid="stDataFrame"] {
  border: 2px solid #65618a; border-radius: 0;
  background: #282a43; box-shadow: 4px 4px 0 #111322;
}
div[data-testid="stMetric"] {padding: .85rem 1.1rem; font-variant-numeric: tabular-nums;}
div[data-testid="stMetricValue"] {font-weight: 690; letter-spacing: -.035em;}
.demo-card h3 {font-size: 1.35rem; padding: .25rem 0 .62rem;}
.demo-card .result {
  display: flex; align-items: center; justify-content: space-between; gap: .8rem;
  padding: .47rem 0; border-top: 1px dashed #73739b;
}
.demo-card .result span {color: #d1c8e0; font-size: .87rem; text-align: right;}
.demo-card .preferred strong {color: #ffcd91;}
.pixel-heading {
  display: flex; align-items: center; gap: .65em;
  font: 700 1.3rem ui-monospace, monospace; margin: 0 0 .55rem;
}
.pixel-heading::before {
  content: ""; width: 6px; height: 6px; flex: 0 0 6px; margin: 0 4px;
  background: #fff3cc;
  box-shadow: -4px 0 #ffcd91, 4px 0 #ffcd91, 0 -4px #ffcd91, 0 4px #ffcd91;
}
[data-testid="stRadio"] [role="radiogroup"] {gap: .4rem; flex-wrap: wrap;}
[data-testid="stRadio"] [role="radiogroup"] label {
  border: 1px solid #65618a; border-radius: 0; background: #292c45;
  padding: .38rem .65rem; margin: 0;
}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
  background: #4b4059; border-color: #ffcd91;
}
button[data-testid^="stBaseButton"], [data-baseweb="select"] > div,
[data-baseweb="input"] {border-radius: 0;}
button[data-testid^="stBaseButton-primary"], button[data-testid^="stBaseButton-secondary"] {
  box-shadow: 3px 3px 0 #111322;
}
button[data-testid^="stBaseButton-primary"] {
  background: #ffcd91; border-color: #ffcd91; color: #2b233b; font-weight: 700;
}
button[data-testid^="stBaseButton-secondary"] {border-color: #a092b8;}

[data-testid="stElementContainer"][data-stale="true"]:has([data-testid="stPlotlyChart"]) {
  opacity: 1;
}

@media (prefers-reduced-motion: no-preference) {
  [class*="st-key-view_entry_"] {
    animation: pixel-shutter 620ms steps(8, end) both;
  }
  [data-testid="stRadio"] [role="radiogroup"] label:active {
    translate: 0 3px;
    border-color: #ffcd91;
  }
  @supports ((animation-timeline: view()) and (animation-range: entry)) {
    :is(.st-key-demo_2, .st-key-demo_4, [class*="st-key-plot_panel_"]) {
      position: relative;
      view-timeline: --panel-burst block;
    }
    :is(.st-key-demo_2, .st-key-demo_4, [class*="st-key-plot_panel_"])::before,
    :is(.st-key-demo_2, .st-key-demo_4, [class*="st-key-plot_panel_"])::after {
      content: "";
      position: absolute;
      z-index: 2;
      pointer-events: none;
      top: -4px;
      width: 9px;
      height: 9px;
      opacity: 0;
      background: #fff9df;
      animation: pixel-corner-burst auto steps(5, end) both;
      animation-timeline: --panel-burst;
    }
    :is(.st-key-demo_2, .st-key-demo_4, [class*="st-key-plot_panel_"])::before {
      left: 25px;
      animation-range: entry 6% entry 67%;
    }
    :is(.st-key-demo_2, .st-key-demo_4, [class*="st-key-plot_panel_"])::after {
      right: 25px;
      transform: scaleX(-1);
      animation-range: entry 23% entry 90%;
    }
  }
}
@keyframes pixel-shutter {
  from {clip-path: inset(0 0 88% 0);}
  85%  {clip-path: inset(0 0 0 0);}
  to   {clip-path: none;}
}
@keyframes pixel-corner-burst {
  from {
    opacity: 0;
    box-shadow: 0 0 #ffcd91, 0 0 #ffe4a9, 0 0 #faadc4, 0 0 #d795ef,
                0 0 #b598ed, 0 0 #8edfff, 0 0 #ff996d, 0 0 #fff3cc;
  }
  28% {
    opacity: 1;
    box-shadow: -8px 0 #ffcd91, 0 -8px #ffe4a9, 9px 0 #faadc4, 0 9px #d795ef,
                15px -8px #b598ed, 18px 8px #8edfff, -9px 9px #ff996d, 10px 16px #fff3cc;
  }
  62% {opacity: .85;}
  to {
    opacity: 0;
    box-shadow: -20px 0 #ffcd91, 0 -31px #ffe4a9, 28px 0 #faadc4, 0 23px #d795ef,
                38px -22px #b598ed, 53px 19px #8edfff, -19px 23px #ff996d, 23px 35px #fff3cc;
  }
}

@media (max-width: 760px) {
  .block-container {padding: 2.7rem 1rem;}
}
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


def panel_heading(title: str) -> None:
    st.markdown(f'<h2 class="pixel-heading">{title}</h2>', unsafe_allow_html=True)


def demo_view() -> None:
    panel_heading("When does planning ahead pay off?")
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
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=CHART_INK, family="ui-monospace, monospace", size=12),
        margin=dict(l=10, r=24, t=14, b=20), height=height,
        hoverlabel=dict(bgcolor="#192936", font_color="#F5FAFD"),
        transition=dict(duration=0),
        legend=dict(font=dict(color=CHART_INK), itemclick=False, itemdoubleclick=False),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont_color=CHART_INK, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont_color=CHART_INK, automargin=True)
    return fig


def show_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, theme=None, key=key,
                    config={"displayModeBar": False, "scrollZoom": False})


def fleet_view(history: pd.DataFrame, threshold: float) -> None:
    cycle = st.slider("Fleet observation cycle", 1, int(history["cycle"].max()), 180)
    snapshot = history.loc[history["cycle"].eq(cycle)].sort_values("risk", ascending=False)
    left, right = st.columns([1.35, 1], gap="medium")
    with left, st.container(border=True, key="plot_panel_fleet"):
        panel_heading("Fleet risk ranking")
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
    with right, st.container(border=True, key="plot_panel_risk"):
        panel_heading("Risk distribution")
        st.caption(f"{len(snapshot)} operating · {snapshot['risk'].ge(threshold).sum()} at or above the queue threshold")
        distribution = go.Figure(go.Histogram(
            x=snapshot["risk"], xbins=dict(start=0, end=1.01, size=.1),
            marker_color=MINT,
            hovertemplate="Probability band %{x}<br>Engines %{y}<extra></extra>",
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
        with panel, st.container(border=True, key=f"plot_panel_{column}"):
            panel_heading(title)
            fig = go.Figure(go.Scatter(
                x=visible["cycle"], y=visible[column], mode="lines",
                line=dict(color=color, width=2),
                fill="tozeroy" if column == "risk" else None,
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
        with panel, st.container(border=True, key=f"plot_panel_{chart_key}"):
            panel_heading(title)
            values = ranking[field]
            text = [f"${value:,.0f}" if chart_key == "cost" else f"{value:d}" for value in values]
            fig = go.Figure(go.Bar(
                x=values, y=labels, orientation="h", marker_color=colors,
                text=text, textposition="outside", outsidetextfont=dict(color=CHART_INK),
                cliponaxis=False, hoverinfo="skip",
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
    with st.expander("Cost breakdown"), st.container(key="plot_panel_breakdown"):
        failures = ranking["unplanned_failures"] / ranking["engines"]
        chart = go.Figure()
        for name, values, color in [
            ("Planned service", (1 - failures) * costs.planned_service, MINT),
            ("Unplanned repair", failures * costs.unplanned_repair, BLUE),
            ("Disruption", failures * costs.disruption, AMBER),
            ("Unused life", ranking["mean_unused_cycles"] * costs.unused_life_per_cycle, SLATE),
        ]:
            chart.add_bar(name=name, x=values, y=labels, orientation="h",
                          marker_color=color,
                          hovertemplate="%{y}<br>$%{x:,.0f}<extra>%{fullData.name}</extra>")
        chart.update_layout(barmode="stack", legend=dict(orientation="h", y=-.2))
        chart.update_xaxes(title="Mean cost per engine", tickprefix="$")
        chart.update_yaxes(autorange="reversed", showgrid=False)
        show_chart(style_chart(chart, 295), "cost_breakdown")


def show_header() -> None:
    with st.container(border=True, key="pixel_hangar"):
        st.markdown(
            '<h1 class="sr-only">AeroMaintain</h1>'
            '<p class="sr-only">NASA C-MAPSS / FD001 · Simulated fleet</p>',
            unsafe_allow_html=True,
        )
        st.image(PIXEL_BANNER, width="stretch")


def main() -> None:
    st.set_page_config(page_title="AeroMaintain", page_icon="✈", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    show_header()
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
        with st.container(key="view_entry_demo"):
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

    with st.container(key=f"view_entry_{VIEWS.index(view)}"):
        if view == "Fleet overview":
            fleet_view(history, scenario.risk_threshold)
        elif view == "Engine health":
            engine_view(history, scenario.risk_threshold)
        elif view == "Bay schedule":
            with st.container(border=True, key="plot_panel_bays"):
                panel_heading("Service bay timeline")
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
