# Multilevel Queue Scheduling Simulator (Streamlit)
# Foreground — Round Robin, Background — FCFS
# Shows starvation and fixes it with aging (promotion after wait threshold)
#
# How to run:
#   pip install streamlit pandas matplotlib numpy
#   streamlit run app.py
#
# Author: ChatGPT (GPT‑5 Thinking)

import random
from dataclasses import dataclass, field
from typing import List, Deque, Tuple, Optional, Dict
from collections import deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# -----------------------------
# Data model
# -----------------------------

@dataclass
class Process:
    pid: str
    arrival: int
    burst: int
    queue: str  # 'FG' (foreground) or 'BG' (background)
    remaining: int = field(init=False)
    start_time: Optional[int] = None
    completion: Optional[int] = None
    last_enqueued_time: Optional[int] = None  # for waiting tracking
    total_wait: int = 0
    response_time: Optional[int] = None

    def __post_init__(self):
        self.remaining = self.burst


@dataclass
class GanttSlice:
    pid: str
    q: str
    start: int
    end: int


@dataclass
class SimResult:
    slices: List[GanttSlice]
    table: pd.DataFrame
    total_time: int
    starvation_seen: bool


# -----------------------------
# Simulation core
# -----------------------------

def simulate_mlq(
    processes: List[Process],
    quantum: int = 3,
    enable_aging: bool = False,
    aging_threshold: int = 20,
) -> SimResult:
    """Simulate Multilevel Queue Scheduling.

    Rules:
      - Foreground (FG) uses preemptive Round Robin with time quantum.
      - Background (BG) uses FCFS but is preempted immediately when an FG process arrives.
      - If aging enabled: BG processes that have waited >= aging_threshold are promoted to FG.
    """
    # Deep copy-like re-instantiation to avoid mutating original list
    procs = [Process(p.pid, p.arrival, p.burst, p.queue) for p in processes]

    time = 0
    fg: Deque[Process] = deque()
    bg: Deque[Process] = deque()

    # pending arrivals sorted by arrival
    pending: Deque[Process] = deque(sorted(procs, key=lambda x: x.arrival))

    slices: List[GanttSlice] = []
    starvation_seen = False

    # helper to enqueue arrivals up to current time
    def enqueue_new_arrivals(up_to_time: int):
        nonlocal pending, fg, bg
        while pending and pending[0].arrival <= up_to_time:
            p = pending.popleft()
            target_q = fg if p.queue == 'FG' else bg
            target_q.append(p)
            p.last_enqueued_time = p.arrival

    def promote_aging(waiting_queues: Tuple[Deque[Process], Deque[Process]]):
        nonlocal fg, bg, time
        if not enable_aging:
            return
        # Only background processes can be promoted.
        # We measure waiting as (current time - last_enqueued_time) for processes not running.
        survivors = deque()
        while bg:
            p = bg.popleft()
            waited = time - (p.last_enqueued_time or time)
            if waited >= aging_threshold:
                # promote
                p.total_wait += waited
                p.last_enqueued_time = time
                fg.append(p)
            else:
                survivors.append(p)
        bg = survivors

    def advance_idle(to_time: int):
        nonlocal time
        # Jump time forward when nothing is ready
        if to_time > time:
            time = to_time

    # main loop
    while True:
        # bring in arrivals at current time
        enqueue_new_arrivals(time)
        promote_aging((fg, bg))

        # if nothing ready, jump to next arrival
        if not fg and not bg:
            if not pending:
                break  # done
            advance_idle(pending[0].arrival)
            enqueue_new_arrivals(time)
            promote_aging((fg, bg))
            if not fg and not bg:
                continue

        # pick which queue to run: FG has absolute priority
        current_q = 'FG' if fg else 'BG'
        if current_q == 'FG':
            p = fg.popleft()
            if p.start_time is None:
                p.start_time = time
                p.response_time = time - p.arrival
            # run for a time slice
            run_for = min(quantum, p.remaining)

            # But new arrivals might come during slice; we still let FG continue its slice
            # because RR is time-sliced; arrivals will be queued for next decision point.
            start = time
            end = time + run_for

            # During this slice, background wait accumulates. We'll handle aging on next loop.
            p.remaining -= run_for
            time = end
            slices.append(GanttSlice(p.pid, 'FG', start, end))

            # enqueue arrivals that happened during run
            enqueue_new_arrivals(time)
            # if not finished, requeue to end of FG
            if p.remaining > 0:
                p.last_enqueued_time = time
                fg.append(p)
            else:
                p.completion = time
        else:
            # BG selected, but must be preempted if any FG arrives.
            p = bg.popleft()
            if p.start_time is None:
                p.start_time = time
                p.response_time = time - p.arrival
            # Determine next FG arrival time
            next_fg_arrival = None
            for q in list(pending):
                if q.queue == 'FG':
                    next_fg_arrival = q.arrival
                    break
            # Run until completion or until next FG arrival (whichever first)
            if next_fg_arrival is None or time + p.remaining <= next_fg_arrival:
                # will complete before any FG arrives
                start = time
                end = time + p.remaining
                p.remaining = 0
                time = end
                slices.append(GanttSlice(p.pid, 'BG', start, end))
                p.completion = time
            else:
                # preempt at next FG arrival
                run_for = max(0, next_fg_arrival - time)
                if run_for == 0:
                    # immediate preemption (pure starvation sign)
                    starvation_seen = True
                start = time
                end = time + run_for
                p.remaining -= run_for
                time = end
                if run_for > 0:
                    slices.append(GanttSlice(p.pid, 'BG', start, end))
                # arrivals come right now
                enqueue_new_arrivals(time)
                # put BG process back to head or tail? FCFS implies continue when back, but preemption breaks FCFS.
                # We'll requeue at the FRONT to preserve FCFS order across preemptions.
                p.last_enqueued_time = time
                bg.appendleft(p)

        # After each run step, apply aging again
        promote_aging((fg, bg))

    # finalize metrics
    records = []
    for p in sorted(procs, key=lambda x: int(x.pid[1:]) if x.pid[0].lower() == 'p' else x.pid):
        turnaround = (p.completion - p.arrival) if p.completion is not None else None
        waiting = (turnaround - p.burst) if turnaround is not None else None
        records.append(
            {
                'PID': p.pid,
                'Queue': p.queue,
                'Arrival': p.arrival,
                'Burst': p.burst,
                'Start': p.start_time,
                'Completion': p.completion,
                'Turnaround': turnaround,
                'Waiting': waiting,
                'Response': p.response_time,
            }
        )

    df = pd.DataFrame(records)
    total_time = 0 if not slices else max(s.end for s in slices)

    # Starvation heuristic: any BG process with extremely long waiting compared to burst
    if not starvation_seen:
        for _, r in df.iterrows():
            if r['Queue'] == 'BG' and r['Waiting'] is not None and r['Waiting'] > 3 * r['Burst']:
                starvation_seen = True
                break

    return SimResult(slices=slices, table=df, total_time=total_time, starvation_seen=starvation_seen)


# -----------------------------
# Scenario generation helpers
# -----------------------------

def generate_processes(
    n_fg: int,
    n_bg: int,
    seed: int,
    arrival_max: int,
    burst_range_fg=(2, 12),
    burst_range_bg=(8, 25),
) -> List[Process]:
    random.seed(seed)
    procs: List[Process] = []

    # Foreground: shorter bursts, earlier arrivals
    for i in range(1, n_fg + 1):
        arrival = random.randint(0, max(1, arrival_max // 2))
        burst = random.randint(*burst_range_fg)
        procs.append(Process(f"F{i}", arrival, burst, 'FG'))
    # Background: longer bursts, entire arrival window
    for i in range(1, n_bg + 1):
        arrival = random.randint(0, arrival_max)
        burst = random.randint(*burst_range_bg)
        procs.append(Process(f"B{i}", arrival, burst, 'BG'))

    # Sort just for display consistency; simulation re-sorts by arrival internally
    return sorted(procs, key=lambda p: (p.arrival, p.queue != 'FG'))


def starvation_demo(seed: int = 7) -> List[Process]:
    # Construct a scenario where many FG jobs keep arriving to starve BG jobs
    random.seed(seed)
    procs: List[Process] = []
    # A few long BG jobs arriving early
    for i in range(1, 4):
        procs.append(Process(f"B{i}", arrival=0, burst=40, queue='BG'))
    # A steady stream of short FG jobs arriving every few ticks
    t = 0
    for j in range(1, 18):
        procs.append(Process(f"F{j}", arrival=t, burst=random.randint(2, 6), queue='FG'))
        t += random.randint(1, 3)
    return sorted(procs, key=lambda p: (p.arrival, p.queue != 'FG'))


# -----------------------------
# Visualization
# -----------------------------

def plot_gantt(slices: List[GanttSlice], title: str):
    if not slices:
        st.info("No execution slices to plot.")
        return

    # Build lanes per PID in order of first appearance
    order: List[str] = []
    first_seen: Dict[str, int] = {}
    for s in slices:
        if s.pid not in first_seen:
            first_seen[s.pid] = s.start
    order = [pid for pid, _ in sorted(first_seen.items(), key=lambda kv: (kv[1], kv[0]))]

    fig, ax = plt.subplots(figsize=(10, 0.4 * len(order) + 2))

    y_ticks = []
    y_labels = []

    for idx, pid in enumerate(order):
        y = idx * 10
        y_ticks.append(y + 4)
        y_labels.append(pid)
        # collect slices for this pid
        for s in slices:
            if s.pid == pid:
                width = s.end - s.start
                if width <= 0:
                    continue
                ax.broken_barh([(s.start, width)], (y, 8), facecolors=("tab:blue" if s.q == 'FG' else "tab:orange"), edgecolors='black', linewidth=0.5)

    ax.set_xlabel('Time')
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_title(title)
    ax.grid(True, axis='x', linestyle='--', alpha=0.4)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='tab:blue', edgecolor='black', label='Foreground (RR)'),
                       Patch(facecolor='tab:orange', edgecolor='black', label='Background (FCFS)')]
    ax.legend(handles=legend_elements, loc='upper right')
    st.pyplot(fig)


def metrics_cards(df: pd.DataFrame):
    if df.empty:
        return
    avg_wait = df['Waiting'].mean()
    avg_turn = df['Turnaround'].mean()
    avg_resp = df['Response'].mean()

    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Waiting", f"{avg_wait:.2f}")
    c2.metric("Avg Turnaround", f"{avg_turn:.2f}")
    c3.metric("Avg Response", f"{avg_resp:.2f}")


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title="Multilevel Queue Scheduling Simulator", layout="wide")

st.title("📊 Multilevel Queue Scheduling Simulator")
st.caption("Foreground — Round Robin • Background — FCFS • With starvation demo and aging fix")

with st.sidebar:
    st.header("⚙ Controls")
    mode = st.radio("Scenario", ["Random", "Starvation Demo"], help="Pick a random workload or a crafted starvation scenario")
    seed = st.number_input("Random Seed", min_value=0, max_value=10_000, value=42, step=1)
    quantum = st.slider("Foreground Quantum", min_value=1, max_value=10, value=3)
    enable_aging = st.checkbox("Enable Aging (promotion)", value=False)
    aging_threshold = st.slider("Aging Threshold (wait time)", min_value=1, max_value=100, value=20)

    st.divider()
    if mode == "Random":
        n_fg = st.slider("# Foreground processes", 0, 20, 6)
        n_bg = st.slider("# Background processes", 0, 20, 5)
        arrival_max = st.slider("Max arrival time", 0, 60, 30)
    else:
        st.info("In Starvation Demo, a stream of foreground jobs starves long background jobs.")

    st.divider()
    st.subheader("Run")
    run_btn = st.button("▶ Simulate")

# Prepare processes
if mode == "Random":
    processes = generate_processes(n_fg=n_fg, n_bg=n_bg, seed=seed, arrival_max=arrival_max)
else:
    processes = starvation_demo(seed=seed)

with st.expander("📦 Process Set (input)", expanded=False):
    st.dataframe(pd.DataFrame([{ 'PID': p.pid, 'Queue': p.queue, 'Arrival': p.arrival, 'Burst': p.burst } for p in processes]))

if run_btn:
    colA, colB = st.columns(2)

    # Baseline (no aging) for comparison
    with colA:
        st.subheader("Without Aging")
        res_no_aging = simulate_mlq(processes, quantum=quantum, enable_aging=False, aging_threshold=aging_threshold)
        plot_gantt(res_no_aging.slices, title="Execution Timeline — No Aging")
        metrics_cards(res_no_aging.table)
        st.dataframe(res_no_aging.table)
        if res_no_aging.starvation_seen:
            st.error("Starvation detected: background processes experienced very long waits or were repeatedly preempted.")
        else:
            st.success("No starvation observed in this run.")

    # With aging
    with colB:
        st.subheader("With Aging Enabled")
        res_aging = simulate_mlq(processes, quantum=quantum, enable_aging=True, aging_threshold=aging_threshold)
        plot_gantt(res_aging.slices, title="Execution Timeline — With Aging")
        metrics_cards(res_aging.table)
        st.dataframe(res_aging.table)
        if res_aging.starvation_seen:
            st.warning("Starvation signals still present — consider reducing the aging threshold.")
        else:
            st.success("Aging prevented starvation in this run.")

    # Summary comparison
    st.divider()
    st.subheader("📈 Summary Comparison")
    comp = pd.DataFrame({
        'Metric': ['Avg Waiting', 'Avg Turnaround', 'Avg Response', 'Makespan'],
        'No Aging': [res_no_aging.table['Waiting'].mean(), res_no_aging.table['Turnaround'].mean(), res_no_aging.table['Response'].mean(), res_no_aging.total_time],
        'With Aging': [res_aging.table['Waiting'].mean(), res_aging.table['Turnaround'].mean(), res_aging.table['Response'].mean(), res_aging.total_time],
    })
    st.dataframe(comp)
else:
    st.info("Configure parameters on the left, then click *Simulate*.")