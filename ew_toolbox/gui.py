"""Tkinter GUI for EW calculators and plotting."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from .calculators import burn_through_range, hop_overlap_fraction, radar_horizon_m
from .plots import plot_js_sweep, sweep_js_vs_range


class EwToolboxApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EW Toolbox")
        self.geometry("620x420")

        self.vars = {
            "jammer_eirp_dbw": tk.StringVar(value="55"),
            "radar_eirp_dbw": tk.StringVar(value="70"),
            "target_rcs_m2": tk.StringVar(value="3"),
            "frequency_hz": tk.StringVar(value="10000000000"),
            "jr_range_m": tk.StringVar(value="80000"),
            "radar_height_m": tk.StringVar(value="10"),
            "target_height_m": tk.StringVar(value="1000"),
            "jammer_bw_hz": tk.StringVar(value="25000000"),
            "hop_set_bw_hz": tk.StringVar(value="100000000"),
        }

        frm = ttk.Frame(self, padding=12)
        frm.pack(fill="both", expand=True)

        fields = [
            ("jammer_eirp_dbw", "Jammer EIRP (dBW)"),
            ("radar_eirp_dbw", "Radar EIRP (dBW)"),
            ("target_rcs_m2", "Target RCS (m²)"),
            ("frequency_hz", "Frequency (Hz)"),
            ("jr_range_m", "Jammer-to-radar range (m)"),
            ("radar_height_m", "Radar height (m)"),
            ("target_height_m", "Target height (m)"),
            ("jammer_bw_hz", "Jammer BW (Hz)"),
            ("hop_set_bw_hz", "Hop set BW (Hz)"),
        ]
        for i, (key, label) in enumerate(fields):
            ttk.Label(frm, text=label).grid(row=i, column=0, sticky="w", pady=3)
            ttk.Entry(frm, textvariable=self.vars[key], width=26).grid(
                row=i, column=1, sticky="ew", pady=3
            )

        row = len(fields)
        ttk.Button(frm, text="Compute Burn-Through", command=self.on_compute_bt).grid(
            row=row, column=0, pady=10, sticky="ew"
        )
        ttk.Button(frm, text="Plot J/S Sweep", command=self.on_plot_js).grid(
            row=row, column=1, pady=10, sticky="ew"
        )

        ttk.Button(frm, text="Compute Horizon", command=self.on_compute_horizon).grid(
            row=row + 1, column=0, pady=2, sticky="ew"
        )
        ttk.Button(frm, text="Compute Hop Overlap", command=self.on_compute_hop).grid(
            row=row + 1, column=1, pady=2, sticky="ew"
        )

        self.output = tk.Text(frm, height=9)
        self.output.grid(row=row + 2, column=0, columnspan=2, sticky="nsew", pady=8)
        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(row + 2, weight=1)

    def _val(self, key: str) -> float:
        try:
            return float(self.vars[key].get())
        except ValueError as exc:
            raise ValueError(f"{key} must be numeric") from exc

    def on_compute_bt(self):
        try:
            bt_m = burn_through_range(
                self._val("jammer_eirp_dbw"),
                self._val("radar_eirp_dbw"),
                self._val("target_rcs_m2"),
                self._val("frequency_hz"),
                self._val("jr_range_m"),
            )
            self.output.insert("end", f"Burn-through range: {bt_m/1000:.2f} km\n")
        except Exception as exc:
            messagebox.showerror("Calculation error", str(exc))

    def on_plot_js(self):
        try:
            sweep = sweep_js_vs_range(
                self._val("jammer_eirp_dbw"),
                self._val("radar_eirp_dbw"),
                self._val("target_rcs_m2"),
                self._val("frequency_hz"),
                self._val("jr_range_m"),
                1_000,
                220_000,
            )
            fig = plot_js_sweep(sweep)
            fig.show()
            self.output.insert("end", "Displayed J/S sweep plot.\n")
        except Exception as exc:
            messagebox.showerror("Plot error", str(exc))

    def on_compute_horizon(self):
        try:
            r = radar_horizon_m(self._val("radar_height_m"), self._val("target_height_m"))
            self.output.insert("end", f"Radar horizon: {r/1000:.2f} km\n")
        except Exception as exc:
            messagebox.showerror("Calculation error", str(exc))

    def on_compute_hop(self):
        try:
            frac = hop_overlap_fraction(self._val("jammer_bw_hz"), self._val("hop_set_bw_hz"))
            self.output.insert("end", f"Hop overlap: {frac*100:.2f}%\n")
        except Exception as exc:
            messagebox.showerror("Calculation error", str(exc))


def main():
    EwToolboxApp().mainloop()


if __name__ == "__main__":
    main()
