from __future__ import annotations

from pathlib import Path

from d1.analysis.plots import plot_oom_regime_policy_bars, plot_selective_scaling_summary


def main() -> None:
    plot_oom_regime_policy_bars(Path("figures/followup_oom_regime_policy_bars.png"))
    plot_selective_scaling_summary(Path("figures/followup_selective_scaling_summary.png"))


if __name__ == "__main__":
    main()
