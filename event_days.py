"""District-day influence for a calendar defined after inspecting residuals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from calendar_sensitivity import panel, score_blocks

# Festival opening dates and parade Sundays. The sources are listed in README.md.
LANDS = ("2018-08-10", "2019-08-09", "2021-10-29", "2022-08-05",
         "2023-08-11", "2024-08-09", "2025-08-08")
PRIDE = ("2018-06-24", "2019-06-30", "2022-06-26", "2023-06-25", "2024-06-30", "2025-06-29")
TERMS = ["year_2025", "month_4", "month_8", "weekday_4"]


def fit(x, y, alpha=.0382):
    """Fixed-dispersion log-link NB2 Fisher scoring."""
    a = x.to_numpy(dtype=float)
    b = np.zeros(a.shape[1])
    b[0] = np.log(y.mean())
    for _ in range(100):
        mu = np.exp(a @ b)
        var = mu*(1+alpha*mu)
        step = np.linalg.solve(a.T @ ((mu*mu/var)[:, None]*a), a.T @ ((y-mu)*mu/var))
        if np.max(np.abs(step)) < 1e-10:
            return pd.Series(np.exp(b), index=x.columns), mu, (y-mu)/np.sqrt(var)
        b += step
    raise ValueError("NB2 mean did not converge")


def check_categories(path, date, district, count):
    cols = ["Incident Date", "Incident Year", "Incident ID", "Report Type Description",
            "Police District", "Incident Category"]
    records = pd.read_csv(path, usecols=cols)
    period = records[records["Incident Year"].between(2018, 2025)]
    first = period.drop_duplicates("Incident ID")
    group = first[(first["Incident Date"] == date.strftime("%Y/%m/%d")) &
                  first["Police District"].eq(district) &
                  first["Report Type Description"].isin(["Initial", "Vehicle Initial", "Coplogic Initial"])]
    if len(group) != count:
        raise ValueError("Report IDs do not match the fitted cell")
    all_rows = period[period["Incident ID"].isin(group["Incident ID"])]
    print("Larceny Theft, first row vs any category among the same IDs",
          group["Incident Category"].eq("Larceny Theft").sum(),
          all_rows[all_rows["Incident Category"].eq("Larceny Theft")]["Incident ID"].nunique())


def run(path):
    _, wide = panel(path)
    dates = wide.index.repeat(len(wide.columns))
    districts = np.tile(wide.columns, len(wide))
    y = wide.to_numpy().ravel().astype(float)
    cols = dict(district=districts, year=dates.year, month=dates.month, weekday=dates.weekday)
    x = pd.get_dummies(pd.DataFrame(cols), columns=list(cols), drop_first=True, dtype=float)
    x.insert(0, "const", 1.)
    ratios, mu, pearson = fit(x, y)
    if ratios[TERMS].round(5).to_dict() != score_blocks(wide, draws=0):
        raise ValueError("Baseline ratios disagree with block analysis")
    outside = [d for start in LANDS for d in pd.date_range(start, periods=3)]
    flags = pd.DataFrame(dict(
        lands=(districts == "Richmond") & dates.isin(outside),
        parade=(districts == "Tenderloin") & dates.isin(pd.to_datetime(PRIDE))))
    if list(flags.sum()) != [21, 6]:
        raise ValueError("Calendar does not line up with the district panel")
    top = np.argsort(-pearson, kind="stable")[:10]
    print(pd.DataFrame(dict(date=dates, district=districts, reports=y.astype(int),
                            expected=mu, residual=pearson)).iloc[top].round(3).to_string(index=False))
    print("Among top ten", flags.iloc[top].sum().to_dict())
    i = top[0]
    nearby = dates[i] + pd.to_timedelta([k*7 for k in range(-4, 5) if k], unit="D")
    print("Same district, four matched weekdays before and after", wide.loc[nearby, districts[i]].mean())
    if path is not None:
        check_categories(path, dates[i], districts[i], y[i])
    else:
        print("Category breakdown skipped. It requires the original extract.")
    adjusted = fit(pd.concat([x, flags], axis=1), y)[0]
    comparisons = {"all": ratios, "two indicators": adjusted}
    for name, omit in [("10 cells", np.isin(np.arange(len(y)), top)),
                       ("10 city dates", dates.isin(dates[top])),
                       ("27 calendar cells", flags.any(axis=1).to_numpy())]:
        comparisons["omit "+name] = fit(x.loc[~omit], y[~omit])[0]
    print(pd.DataFrame(comparisons).T[TERMS].round(6).to_string())
    # Segments use their own year effects and the same references for month and weekday.
    for lo, hi in ((2018, 2019), (2020, 2021), (2022, 2025)):
        use = (dates.year >= lo) & (dates.year <= hi)
        sub = x.loc[use].drop(columns=[c for c in x if c.startswith("year_") and
                                       not lo < int(c[5:]) <= hi])
        print(lo, hi, "April/January", round(fit(sub, y[use])[0].month_4, 5))
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path,
                        help="Optional original CSV for record-level verification")
    run(parser.parse_args().input)
