"""
Life expectancy ARIMA modeling for calendar-year and birth-cohort data.

Usage (PowerShell):
  python life_expectancy_arima.py --sex Male --setting calendar
  python life_expectancy_arima.py --sex Female --setting combined --cohort-weight 0.5
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import warnings

import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise SystemExit(
        "Missing dependency 'matplotlib'. Install it with: pip install matplotlib"
    ) from exc

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise SystemExit(
        "Missing dependency 'statsmodels'. Install it with: pip install statsmodels"
    ) from exc


BASE_DIR = Path(__file__).resolve().parent
CALENDAR_FILE = BASE_DIR / "Life_expectancy_calendar_year.xlsx"
BIRTH_FILE = BASE_DIR / "Life_expectancy_year_of_birth.xlsx"
ACTUAL_FILE = BASE_DIR / "female-and-male-life-expectancyUS.xlsx"


@dataclass(frozen=True)
class Settings:
    sex: str
    start_year: int = 1900
    end_year: int = 2001
    train_end_year: int = 1990
    forecast_end_year: int = 2023
    cohort_weight: float = 0.5
    max_p: int = 3
    max_d: int = 2
    max_q: int = 3
    criterion: str = "aic"


def load_calendar_data(sex: str) -> pd.DataFrame:
    # Load calendar-year life expectancy data for a sex.
    df = pd.read_excel(CALENDAR_FILE, sheet_name=sex)
    df = df.rename(columns={"Year": "Year"})
    return df


def load_birth_data(sex: str) -> pd.DataFrame:
    # Load birth-cohort life expectancy data for a sex.
    df = pd.read_excel(BIRTH_FILE, sheet_name=sex)
    df = df.rename(columns={"Year_of_Birth": "Year"})
    return df


def build_series(
    setting: str,
    sex: str,
    age_col: str,
    settings: Settings,
) -> pd.Series:
    # Build a time series by setting/sex/age, optionally combining cohorts.
    calendar = load_calendar_data(sex)
    calendar = calendar[(calendar["Year"] >= settings.start_year) & (calendar["Year"] <= settings.end_year)]
    calendar = calendar[["Year", age_col]].set_index("Year").sort_index()
    calendar.index = pd.to_datetime(calendar.index.astype(str), format="%Y")
    calendar = calendar.asfreq("YS")

    if setting == "calendar":
        return calendar[age_col]

    if setting != "combined":
        raise ValueError("setting must be 'calendar' or 'combined'")

    birth = load_birth_data(sex)
    birth = birth[(birth["Year"] >= settings.start_year) & (birth["Year"] <= settings.end_year)]
    birth = birth[["Year", age_col]].set_index("Year").sort_index()
    birth.index = pd.to_datetime(birth.index.astype(str), format="%Y")
    birth = birth.asfreq("YS")

    combined = calendar.join(birth, how="left", lsuffix="_calendar", rsuffix="_birth")
    weight = settings.cohort_weight
    combined_value = combined[f"{age_col}_calendar"].copy()
    mask = combined[f"{age_col}_birth"].notna()
    combined_value.loc[mask] = (
        (1 - weight) * combined.loc[mask, f"{age_col}_calendar"]
        + weight * combined.loc[mask, f"{age_col}_birth"]
    )
    return combined_value.rename(age_col)


def normalize_series_index(series: pd.Series) -> pd.Series:
    # Ensure datetime index, yearly frequency, and no missing years.
    if not isinstance(series.index, pd.DatetimeIndex):
        series.index = pd.to_datetime(series.index)
    series = series.sort_index()
    # Ensure a complete yearly range and reassign a fixed frequency index.
    expected = pd.date_range(series.index.min(), series.index.max(), freq="YS")
    if len(expected) != len(series):
        raise ValueError(
            "Series contains missing years after aligning to yearly frequency. "
            "Check input data or adjust the interpolation strategy."
        )
    series.index = expected
    return series


def select_arima_order(
    series: pd.Series,
    settings: Settings,
    criterion: str,
) -> tuple[int, int, int]:
    # Grid-search ARIMA orders by AIC/BIC on normalized data.
    best_order = None
    best_score = float("inf")
    series = normalize_series_index(series)
    criterion = criterion.lower()
    if criterion not in {"aic", "bic"}:
        raise ValueError("criterion must be 'aic' or 'bic'")

    for p in range(settings.max_p + 1):
        for d in range(settings.max_d + 1):
            for q in range(settings.max_q + 1):
                if p == d == q == 0:
                    continue
                try:
                    model = ARIMA(
                        series,
                        order=(p, d, q),
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        fitted = model.fit()
                except Exception:
                    continue
                score = fitted.aic if criterion == "aic" else fitted.bic
                if score < best_score:
                    best_score = score
                    best_order = (p, d, q)

    if best_order is None:
        raise RuntimeError("Failed to fit any ARIMA model. Try a smaller order range.")

    return best_order


def fit_and_forecast(
    series: pd.Series,
    settings: Settings,
    criterion: str | None = None,
) -> pd.DataFrame:
    # Fit ARIMA on train split and return forecast + metadata.
    series = normalize_series_index(series)
    train_end = pd.Timestamp(f"{settings.train_end_year}-01-01")
    train = series.loc[:train_end]
    test = series.loc[train_end + pd.offsets.YearBegin(1):]
    train = normalize_series_index(train)

    selected_criterion = (criterion or settings.criterion).lower()
    if selected_criterion == "both":
        raise ValueError("criterion must be 'aic' or 'bic' for model fitting")
    order = select_arima_order(train, settings, selected_criterion)
    model = ARIMA(
        train,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = model.fit()

    forecast_end = pd.Timestamp(f"{settings.forecast_end_year}-01-01")
    if forecast_end <= train.index.max():
        raise ValueError("forecast_end_year must be after train_end_year.")
    steps = (forecast_end.year - train.index.max().year)
    forecast = fitted.get_forecast(steps=steps).summary_frame()

    forecast_index = pd.date_range(
        train.index.max() + pd.offsets.YearBegin(1),
        periods=steps,
        freq="YS",
    )
    forecast = forecast.set_index(forecast_index)

    actual = series.loc[forecast.index.intersection(series.index)]
    result = pd.DataFrame(
        {
            "actual": actual,
            "forecast": forecast["mean"],
            "lower_95": forecast["mean_ci_lower"],
            "upper_95": forecast["mean_ci_upper"],
            "stderr": forecast["mean_se"],
        },
        index=forecast.index,
    )
    result.attrs["order"] = order
    result.attrs["aic"] = fitted.aic
    result.attrs["bic"] = fitted.bic
    result.attrs["criterion"] = selected_criterion
    result.attrs["train"] = train
    result.attrs["test"] = test
    result.attrs["params"] = fitted.params
    return result


def plot_forecast(
    series: pd.Series,
    result: pd.DataFrame,
    setting: str,
    sex: str,
    age_col: str,
    output_dir: Path,
    show_plots: bool,
    name_suffix: str = "",
    info_lines: list[str] | None = None,
) -> None:
    # Save forecast and stderr plots for a series/result.
    output_dir.mkdir(parents=True, exist_ok=True)
    train = result.attrs["train"]
    test = result.attrs["test"]
    base_age = 0
    if age_col.lower().startswith("age_"):
        try:
            base_age = int(age_col.split("_", maxsplit=1)[1])
        except (IndexError, ValueError):
            base_age = 0

    display_train = train
    display_test = test
    display_result = result
    if base_age > 0:
        display_train = train + base_age
        display_test = test + base_age
        display_result = result.copy()
        display_result["forecast"] = display_result["forecast"] + base_age
        display_result["lower_95"] = display_result["lower_95"] + base_age
        display_result["upper_95"] = display_result["upper_95"] + base_age
    age_label = age_col.replace("_", " ")
    if base_age == 0:
        y_label = "Life expectancy at birth (years)"
    else:
        y_label = "Expected age at death (years)"

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(display_train.index, display_train.values, label="Train (historical)", color="#1f77b4")
    ax.plot(display_test.index, display_test.values, label="Test (historical)", color="#2ca02c")
    ax.plot(display_result.index, display_result["forecast"], label="Forecast", color="#ff7f0e")
    ax.fill_between(
        display_result.index,
        display_result["lower_95"],
        display_result["upper_95"],
        color="#ff7f0e",
        alpha=0.2,
        label="95% CI",
    )
    ax.set_title(
        f"{setting.capitalize()} | {sex} | {age_label} | "
        f"Forecast to {result.index.max().year}"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(y_label)
    ax.legend()
    ax.grid(True, alpha=0.3)
    if info_lines:
        info = list(info_lines)
        if base_age > 0:
            info.append(f"Plotted as age {base_age} + remaining years")
        add_info_box(ax, info)

    filename = f"{setting}_{sex}_{age_col}{name_suffix}.png".lower()
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=150)
    if show_plots:
        plt.show(block=False)
    else:
        plt.close(fig)

    stderr_fig, stderr_ax = plt.subplots(figsize=(10, 4))
    stderr_ax.plot(result.index, result["stderr"], color="#9467bd", label="Forecast Std. Error")
    stderr_ax.set_title(f"{setting.capitalize()} | {sex} | {age_label} | Forecast Std. Error")
    stderr_ax.set_xlabel("Year")
    stderr_ax.set_ylabel("Std. error (years)")
    stderr_ax.grid(True, alpha=0.3)
    stderr_ax.legend()
    if info_lines:
        add_info_box(stderr_ax, info_lines)
    stderr_name = f"{setting}_{sex}_{age_col}_stderr{name_suffix}.png".lower()
    stderr_fig.tight_layout()
    stderr_fig.savefig(output_dir / stderr_name, dpi=150)
    if show_plots:
        plt.show(block=False)
    else:
        plt.close(stderr_fig)


def build_arima_latex(order: tuple[int, int, int]) -> str:
    # Create a LaTeX string for the ARIMA model structure.
    p, d, q = order
    phi_terms = " + ".join([f"\\phi_{{{i}}} L^{i}" for i in range(1, p + 1)]) or "0"
    theta_terms = " + ".join([f"\\theta_{{{i}}} L^{i}" for i in range(1, q + 1)]) or "0"
    diff_term = f"(1 - L)^{d}" if d > 0 else "1"
    return (
        "\\mathrm{ARIMA}(%d,%d,%d):\\; (1 - %s) %s y_t = c + (1 + %s) \\varepsilon_t"
        % (p, d, q, phi_terms, diff_term, theta_terms)
    )


def params_to_latex_lines(params: pd.Series) -> list[str]:
    # Convert fitted ARIMA parameters into LaTeX lines.
    lines: list[str] = []
    for name, value in params.items():
        if name.startswith("ar.L"):
            lag = name.split("L")[-1]
            lines.append(f"\\phi_{{{lag}}}={value:.2f}")
        elif name.startswith("ma.L"):
            lag = name.split("L")[-1]
            lines.append(f"\\theta_{{{lag}}}={value:.2f}")
        elif name in {"const", "intercept", "drift"}:
            lines.append(f"c={value:.2f}")
        elif name == "sigma2":
            lines.append(f"\\sigma^2={value:.2f}")
        else:
            safe_name = name.replace("_", "\\_")
            lines.append(f"\\mathrm{{{safe_name}}}={value:.2f}")
    return lines


def add_info_box(
    ax: plt.Axes,
    info_lines: list[str],
    x: float = 0.72,
    y: float = 0.98,
) -> None:
    # Draw a small text box with metadata on a plot.
    if not info_lines:
        return
    text = "\n".join(info_lines)
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black"),
    )


def save_formula_image(
    lines: list[str],
    output_path: Path,
    info_lines: list[str] | None = None,
) -> None:
    # Render LaTeX formula lines into a saved image.
    cleaned = [line for line in lines if line.strip()]
    height = max(1.6, 0.45 * len(cleaned))
    fig = plt.figure(figsize=(11, height))
    ax = fig.add_subplot(111)
    ax.axis("off")
    if info_lines:
        add_info_box(ax, info_lines, x=0.7, y=0.85)
    if cleaned:
        top, bottom = (0.95, 0.05)
        step = (top - bottom) / max(1, len(cleaned) - 1)
        y = top
        for line in cleaned:
            ax.text(0.01, y, f"${line}$", fontsize=14, va="center")
            y -= step
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def criterion_suffix(criterion: str, include_aic: bool = False) -> str:
    # Compute filename suffix based on selection criterion.
    label = criterion.lower()
    if label not in {"aic", "bic"}:
        return ""
    if label == "aic" and not include_aic:
        return ""
    return f"_{label}"


def run_for_setting(
    setting: str,
    settings: Settings,
    plots: bool,
    output_dir: Path,
    show_plots: bool,
) -> None:
    # Run model fitting/plotting for each age column in a setting.
    use_both = settings.criterion.lower() == "both"
    formula_lines_map: dict[str, list[str]] = {"aic": [], "bic": []} if use_both else {settings.criterion.lower(): []}
    for age_col in ["Age_0", "Age_65"]:
        series = build_series(setting, settings.sex, age_col, settings)
        criteria = ["aic", "bic"] if use_both else [settings.criterion.lower()]
        for criterion in criteria:
            result = fit_and_forecast(series, settings, criterion=criterion)
            order = result.attrs["order"]
            aic = result.attrs["aic"]
            bic = result.attrs["bic"]
            print(
                f"{setting} | {settings.sex} | {age_col} | ARIMA{order} | "
                f"AIC={aic:.2f} | BIC={bic:.2f} | selected by {criterion.upper()}"
            )
            print(result.head(5))
            print()
            if plots:
                suffix = criterion_suffix(criterion, include_aic=use_both)
                info_lines = [f"Criterion: {criterion.upper()}"]
                plot_forecast(
                    series,
                    result,
                    setting,
                    settings.sex,
                    age_col,
                    output_dir,
                    show_plots=show_plots,
                    name_suffix=suffix,
                    info_lines=info_lines,
                )
            latex = build_arima_latex(order)
            params_latex_lines = params_to_latex_lines(result.attrs["params"])
#        print(f"LaTeX formula ({age_col}): {latex}")
            age_label = age_col.replace("_", "\\_")
            formula_lines_map[criterion].append(f"\\mathrm{{{age_label}}}: {latex}")
            formula_lines_map[criterion].append("\\mathrm{params}:")
            formula_lines_map[criterion].extend(params_latex_lines)

    for criterion, lines in formula_lines_map.items():
        suffix = criterion_suffix(criterion, include_aic=use_both)
        formula_name = f"{setting}_{settings.sex}_formula{suffix}.png".lower()
        info_lines = [
            f"Setting: {setting.capitalize()}",
            f"Sex: {settings.sex}",
            f"Criterion: {criterion.upper()}",
        ]
        save_formula_image(lines, output_dir / formula_name, info_lines=info_lines)


def run_for_sex(
    setting: str,
    settings: Settings,
    plots: bool,
    output_dir: Path,
    show_plots: bool,
) -> None:
    # Wrapper to run a single sex for a setting.
    run_for_setting(setting, settings, plots, output_dir, show_plots)


def compare_to_actual(
    setting: str,
    settings: Settings,
    output_dir: Path,
    start_year: int,
    end_year: int,
    criterion: str,
    include_aic_suffix: bool,
) -> pd.DataFrame:
    # Compare forecasts to actual data and save CSV.
    output_dir.mkdir(parents=True, exist_ok=True)
    actual = pd.read_excel(ACTUAL_FILE, sheet_name="US")
    actual = actual[
        (actual["Year"] >= start_year)
        & (actual["Year"] <= end_year)
    ].copy()
    actual = actual.rename(
        columns={
            "Life expectancy - Sex: male": "actual_male",
            "Life expectancy - Sex: female": "actual_female",
        }
    )

    forecast_data = {}
    for sex in ["Male", "Female"]:
        series = build_series(setting, sex, "Age_0", settings)
        result = fit_and_forecast(series, settings, criterion=criterion)
        forecast_subset = result.loc[f"{start_year}-01-01":]
        forecast_subset = forecast_subset[forecast_subset.index.year <= end_year]
        forecast_data[f"forecast_{sex.lower()}"] = forecast_subset["forecast"]
        forecast_data[f"lower_95_{sex.lower()}"] = forecast_subset["lower_95"]
        forecast_data[f"upper_95_{sex.lower()}"] = forecast_subset["upper_95"]

    forecast_df = pd.DataFrame(forecast_data)
    forecast_df["Year"] = forecast_df.index.year
    forecast_df = forecast_df.reset_index(drop=True)

    comparison = actual.merge(forecast_df, on="Year", how="left")
    suffix = criterion_suffix(criterion, include_aic=include_aic_suffix)
    comparison_path = output_dir / f"{setting}_model_vs_actual_{start_year}_{end_year}{suffix}.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"Model vs actual ({start_year}-{end_year}) | {criterion.upper()}:")
    print(comparison)
    return comparison


def plot_model_vs_actual(
    csv_path: Path,
    output_path: Path,
    show_plots: bool,
    info_lines: list[str] | None = None,
) -> None:
    # Plot actual vs forecasted life expectancy from a CSV.
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["Year"], df["actual_male"], label="Actual Male", color="#1f77b4")
    ax.plot(df["Year"], df["forecast_male"], label="Forecast Male", color="#ff7f0e")
    if "lower_95_male" in df.columns and "upper_95_male" in df.columns:
        ax.fill_between(
            df["Year"],
            df["lower_95_male"],
            df["upper_95_male"],
            color="#ff7f0e",
            alpha=0.2,
            label="Male 95% CI",
        )
    ax.plot(df["Year"], df["actual_female"], label="Actual Female", color="#2ca02c")
    ax.plot(df["Year"], df["forecast_female"], label="Forecast Female", color="#d62728")
    if "lower_95_female" in df.columns and "upper_95_female" in df.columns:
        ax.fill_between(
            df["Year"],
            df["lower_95_female"],
            df["upper_95_female"],
            facecolor="none",
            edgecolor="#d62728",
            hatch="///",
            linewidth=0.0,
            label="Female 95% CI",
        )
    title_years = [part for part in output_path.stem.split("_") if part.isdigit()]
    if len(title_years) >= 2:
        ax.set_title(f"Model vs Actual Life Expectancy ({title_years[-2]}–{title_years[-1]})")
    else:
        ax.set_title("Model vs Actual Life Expectancy")
    ax.set_xlabel("Year")
    ax.set_ylabel("Life expectancy at birth")
    ax.grid(True, alpha=0.3)
    ax.legend()
    if info_lines:
        add_info_box(ax, info_lines)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    if show_plots:
        plt.show(block=False)
    else:
        plt.close(fig)


def parse_args() -> tuple[list[Settings], str, bool, Path, bool, bool]:
    # Parse CLI arguments into settings and runtime flags.
    parser = argparse.ArgumentParser(description="ARIMA model for life expectancy.")
    parser.add_argument("--sex", choices=["Male", "Female", "Both"], default="Both")
    parser.add_argument("--setting", choices=["calendar", "combined"], default="calendar")
    parser.add_argument("--train-end-year", type=int, default=1990)
    parser.add_argument("--forecast-end-year", type=int, default=2023)
    parser.add_argument("--cohort-weight", type=float, default=0.5)
    parser.add_argument("--max-p", type=int, default=3)
    parser.add_argument("--max-d", type=int, default=2)
    parser.add_argument("--max-q", type=int, default=3)
    parser.add_argument("--criterion", choices=["aic", "bic", "both"], default="both")
    parser.add_argument("--plots", action="store_true", help="Save forecast plots")
    parser.add_argument("--no-show-plots", action="store_true", help="Do not display plots")
    parser.add_argument("--output-dir", default="plots", help="Directory for plots")
    parser.add_argument("--no-compare-actual", action="store_true", help="Skip comparison table output")
    args = parser.parse_args()

    sexes = ["Male", "Female"] if args.sex == "Both" else [args.sex]
    settings_list = [
        Settings(
            sex=sex,
            train_end_year=args.train_end_year,
            forecast_end_year=args.forecast_end_year,
            cohort_weight=args.cohort_weight,
            max_p=args.max_p,
            max_d=args.max_d,
            max_q=args.max_q,
            criterion=args.criterion,
        )
        for sex in sexes
    ]
    return (
        settings_list,
        args.setting,
        args.plots,
        Path(args.output_dir),
        (not args.no_compare_actual),
        (not args.no_show_plots),
    )


def main() -> None:
    # Entry point: run forecasts, plots, and comparisons.
    settings_list, setting, plots, output_dir, compare_actual, show_plots = parse_args()
    if not plots:
        plots = True
    for settings in settings_list:
        run_for_sex(setting, settings, plots, output_dir, show_plots)
    if compare_actual:
        use_both = settings_list[0].criterion.lower() == "both"
        criteria = ["aic", "bic"] if use_both else [settings_list[0].criterion.lower()]
        # Use Male settings for calendar ranges (same for both sexes).
        for criterion in criteria:
            suffix = criterion_suffix(criterion, include_aic=use_both)
            compare_to_actual(
                setting,
                settings_list[0],
                output_dir,
                2002,
                settings_list[0].forecast_end_year,
                criterion=criterion,
                include_aic_suffix=use_both,
            )
            csv_path = output_dir / (
                f"{setting}_model_vs_actual_2002_{settings_list[0].forecast_end_year}{suffix}.csv"
            )
            plot_path = output_dir / (
                f"{setting}_model_vs_actual_2002_{settings_list[0].forecast_end_year}{suffix}.png"
            )
            plot_model_vs_actual(
                csv_path,
                plot_path,
                show_plots=show_plots,
                info_lines=[f"Criterion: {criterion.upper()}"],
            )

            compare_to_actual(
                setting,
                settings_list[0],
                output_dir,
                settings_list[0].start_year,
                settings_list[0].forecast_end_year,
                criterion=criterion,
                include_aic_suffix=use_both,
            )
            csv_path = output_dir / (
                f"{setting}_model_vs_actual_{settings_list[0].start_year}_"
                f"{settings_list[0].forecast_end_year}{suffix}.csv"
            )
            plot_path = output_dir / (
                f"{setting}_model_vs_actual_{settings_list[0].start_year}_"
                f"{settings_list[0].forecast_end_year}{suffix}.png"
            )
            plot_model_vs_actual(
                csv_path,
                plot_path,
                show_plots=show_plots,
                info_lines=[f"Criterion: {criterion.upper()}"],
            )


if __name__ == "__main__":
    main()
