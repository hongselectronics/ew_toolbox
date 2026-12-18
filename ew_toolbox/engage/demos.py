"""The engagement model's worked example: train a jamming policy, compare it, and fly the demo scenario."""

from __future__ import annotations

from .agent import QAgent, always, demo_scenario, evaluate, rule_of_thumb, test_set
from .model import BARRAGE, SILENT, SPOT, Engagement


def run_engage(episodes: int = 300, seed: int = 1, n_test: int = 20, plots: bool = True, log=None):
    """Train, score every policy on unseen scenarios, and fly the demo scenario with the learned policy."""
    agent = QAgent(seed=seed)
    if log:
        log(f"Training on {episodes} random scenarios...")
    curve = agent.train(episodes)
    tests = test_set(n_test)
    policies = {"always silent": always(SILENT), "always barrage": always(BARRAGE), "always spot": always(SPOT),
                "jam once tracked": rule_of_thumb, "learned": agent.policy}
    if log:
        log(f"Scoring {len(policies)} policies on {n_test} scenarios, 3 flights each...")
    scores = {name: evaluate(p, tests, (0, 1, 2)) for name, p in policies.items()}
    eng = Engagement(demo_scenario())
    flights = {name: eng.run(policies[name], 0) for name in ("always barrage", "learned")}
    sc = eng.sc
    lines = [f"Aircraft ({sc.rcs_m2:g} m^2, {sc.speed_ms:g} m/s) with a {sc.jammer.erp_dbw:g} dBW noise jammer against three "
             f"search-and-track radars",
             f"burn-through against one radar: {sc.jammer.burn_through_km(sc.radars[0], sc.rcs_m2, sc.jammer.barrage_hz):.1f} km "
             f"with barrage noise, {sc.jammer.burn_through_km(sc.radars[0], sc.rcs_m2, sc.jammer.spot_hz):.1f} km with spot noise",
             f"mean cost per flight on {n_test} unseen scenarios (a second tracked by one radar costs 1):"]
    lines += [f"  {name:18s} {v:7.1f}" for name, v in scores.items()]
    best_fixed = min(v for k, v in scores.items() if k != "learned")
    lines.append(f"learned after {episodes} flights: {scores['learned'] / best_fixed * 100:.0f} % of the best other policy's cost")
    lines.append("what it learned (states it met at least 20 times):")
    lines += agent.table_lines()
    lines.append("demo scenario: " + ", ".join(f"{name} cost {h.total:.0f} ({h.tracked_s:.0f} radar-seconds tracked)"
                                               for name, h in flights.items()))
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        from . import plots as ep
        fig = plt.figure(figsize=(15, 8.6), facecolor="white")
        gs = fig.add_gridspec(3, 2, width_ratios=[1.75, 1], height_ratios=[1.25, 0.62, 1.0], hspace=0.42, wspace=0.2)
        h = flights["learned"]
        ep.plot_flight_map(eng, h, ax=fig.add_subplot(gs[0, 0]),
                           title=f"Learned policy on the demo scenario: cost {h.total:.0f}, "
                                 f"{h.tracked_s:.0f} radar-seconds tracked")
        ep.plot_timeline(eng, h, ax=fig.add_subplot(gs[1, 0]))
        hb = flights["always barrage"]
        ep.plot_flight_map(eng, hb, ax=fig.add_subplot(gs[2, 0]), legend=False,
                           title=f"Always barrage, same scenario: cost {hb.total:.0f}, {hb.tracked_s:.0f} radar-seconds "
                                 f"tracked")
        ep.plot_scores(scores, ax=fig.add_subplot(gs[0, 1]))
        ep.plot_training(curve, scores, ax=fig.add_subplot(gs[1:, 1]))
        figs["engage"] = fig
    return lines, figs, dict(agent=agent, curve=curve, scores=scores, engagement=eng, flights=flights)
