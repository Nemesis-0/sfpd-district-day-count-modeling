"""Calendar composition and date-block sensitivity for the 2026-07-22 SFPD extract."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def panel(path):
    cols = ["Incident Date", "Incident Year", "Incident ID", "Police District",
            "Report Type Description"]
    data = pd.read_csv(path, usecols=cols)
    count = (len(data), data["Incident ID"].nunique())
    rows = data.loc[data["Incident Year"].between(2018, 2025)].drop_duplicates("Incident ID")
    rows = rows[rows["Report Type Description"].isin(
        ["Initial", "Vehicle Initial", "Coplogic Initial"])].copy()
    rows["date"] = pd.to_datetime(rows["Incident Date"], format="%Y/%m/%d")
    dates = pd.date_range("2018-01-01", "2025-12-31", name="date")
    total = rows.groupby("date").size().reindex(dates, fill_value=0)
    city = rows[~rows["Police District"].fillna("").isin(["", "Out of SF"])]
    wide = city.groupby(["date", "Police District"]).size().unstack(fill_value=0)
    wide = wide.reindex(dates, fill_value=0).sort_index(axis=1)
    if (count != (1048600, 869759) or total.sum() != 709510 or
            wide.shape != (2922, 10) or wide.to_numpy().sum() != 697486):
        raise ValueError("Snapshot differs from the study population")
    return total, wide


def score_blocks(wide, alpha=.0382, draws=9999):
    # Refit the NB2 mean at fixed dispersion. One score vector per calendar day.
    dates = wide.index
    y = wide.to_numpy().ravel().astype(float)
    x = pd.DataFrame(dict(district=np.tile(wide.columns, len(dates)),
                          year=dates.year.repeat(10), month=dates.month.repeat(10),
                          weekday=dates.weekday.repeat(10)))
    x = pd.get_dummies(x, columns=list(x), drop_first=True, dtype=float)
    x.insert(0, "const", 1.)
    labels = ["year_2025", "month_4", "month_8", "weekday_4"]
    selected = [x.columns.get_loc(s) for s in labels]
    x = x.to_numpy()
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(y.mean())
    for _ in range(100):
        mu = np.exp(x @ beta)
        scores = ((y - mu)/(1 + alpha*mu))[:, None]*x
        info = x.T @ ((mu/(1 + alpha*mu))[:, None]*x)
        step = np.linalg.solve(info, scores.sum(0))
        if abs(step).max() < 1e-10:
            break
        beta += step
    else:
        raise RuntimeError("NB2 scoring failed to converge")
    influence = np.linalg.solve(info, scores.reshape(len(dates), 10, -1).sum(1).T).T
    if not draws:
        return dict(zip(labels, np.exp(beta[selected]).round(5).tolist()))
    rng = np.random.default_rng(724)
    for length in (14, 28, 56):
        # Adjacent blocks start Jan 1, 2018. Include the short final block.
        blocks = np.add.reduceat(influence[:, selected], np.arange(0, len(dates), length))
        signs = rng.choice([-1., 1.], size=(draws, len(blocks)))
        perturb = signs @ blocks
        ratio = np.exp(beta[selected])
        ci = np.exp(beta[selected] + np.quantile(perturb, [.025, .975], axis=0))
        print(length, "days", len(blocks), "blocks")
        print(pd.DataFrame(dict(ratio=ratio, lower=ci[0], upper=ci[1]), index=labels).round(4))


def main(path):
    totals, wide = panel(path)
    for tag, daily in [("all reports", totals), ("city", wide.sum(axis=1))]:
        for excluded in [(), (2020, 2023)] + [(y,) for y in range(2018, 2026)]:
            sub = daily[~daily.index.year.isin(excluded)]
            rates = sub.groupby(sub.index.month).mean()
            print(tag, "omit", excluded, "min month", rates.idxmin(), round(rates.min(), 2),
                  "April", round(rates[4], 2), "December", round(rates[12], 2))
    for dropped in [(2020,), (2023,), (2020,2023)]:
        print("Adjusted, excluding",dropped,score_blocks(wide[~wide.index.year.isin(dropped)], draws=0))
    score_blocks(wide)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path,
                        default=Path("sfpd_incidents_2018_present_2026-07-22.csv"))
    main(parser.parse_args().input)
