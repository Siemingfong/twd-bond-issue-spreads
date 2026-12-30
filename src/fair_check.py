"""Coupons of new issues against the TPEx fair yield, and the matched gap with the rating used by the TPEx at issuance.

  PRIVATE_DATA=/path python3 src/fair_check.py     # writes results/tab_fair.tex

These inputs are not openly licensed and are not in this repository. The folder PRIVATE_DATA (default: private/) must contain
- fair/bndcrvpx_YYYYMMDD.csv: daily fair prices from the TPEx website;
- trade_vs_fair.csv: outright trades with the columns date, code and error_bp (trade yield minus the fair yield of the previous trading day).
- Fair yield at issue: the first published one, at most 14 days after the issue date.
- Rating at issuance: the curve that the TPEx used for the bond on that day.
"""
import csv
import io
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import guarantee_gap as g

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = Path(os.environ.get("PRIVATE_DATA", ROOT / "private"))


def fair():
    rows = []
    for p in sorted((PRIVATE / "fair").glob("bndcrvpx_*.csv")):
        b = p.read_bytes()
        for r in csv.reader(io.StringIO(b.decode("utf-8-sig" if b[:3] == b"\xef\xbb\xbf" else "cp950", "replace"))):
            c = [x.strip().strip('="') for x in r]
            if len(c) >= 7 and re.fullmatch(r"[A-Z][A-Z0-9]{5}", c[0]):
                rows.append((p.stem[-8:], c[0], c[4], c[6]))
    f = pd.DataFrame(rows, columns=["date", "BondCode", "curve", "fair"])
    f["date"], f["fair"] = pd.to_datetime(f.date), pd.to_numeric(f.fair, errors="coerce") * 100
    return f.dropna()


d, _ = g.load()
F = fair()
print("fair price files", F.date.nunique(), F.date.min().date(), F.date.max().date())
d = d[d.day >= F.date.min()]
x = d.merge(F[F.BondCode.isin(d.BondCode)], on="BondCode")
x = x[(x.date - x.day).dt.days.between(0, 14)].sort_values("date").drop_duplicates("BondCode")
x["diff"] = x.y - x.fair
S, U, B = x[x.type == "Bank-guaranteed"], x[(x.type == "Unsecured") & (x.kind == "corporate")], x[(x.type == "Unsecured") & (x.kind == "bank")]
G = x[x.type == "Guaranteed, subordinated"]
big = U.groupby("issuer").size().nlargest(5).index
print("guaranteed", len(S), "of", (d.type == "Bank-guaranteed").sum(), "| unsecured corporate", len(U), "| same day", round(((x.date - x.day).dt.days == 0).mean(), 3))
print("rating at issuance equals current rating:", {n: f"{(z.curve == z.rating).sum()}/{len(z)}" for n, z in (("S", S), ("U", U))})


def row(name, r):
    s = g.summary(r)
    print(name, {k: round(float(v), 2) for k, v in s.items()})
    return re.sub(r"(?<![\w.])-(?=\d)", "$-$", f"{name} & {s['n']} & {s['issuers']} & {s['median']:.1f} & [{s['lo']:.1f}, {s['hi']:.1f}] & {s['mean']:.1f} & {100 * s['positive']:.0f}\\% \\\\")


at = lambda z: z.assign(rating=z.curve)
rows = ["\\multicolumn{7}{l}{\\emph{Panel A. Coupon minus the fair yield at issuance}}\\\\", row("Senior guaranteed bonds", S), row("Unsecured corporate bonds", U), row("\\quad without the five largest issuers", U[~U.issuer.isin(big)]),
        row("Senior bank debentures", B), row("Guaranteed subordinated bonds", G), "\\addlinespace",
        "\\multicolumn{7}{l}{\\emph{Panel B. Coupon minus matched unsecured corporate bonds, rating at issuance}}\\\\",
        row("Within 30 days", g.match(at(S), at(U))), row("Within 90 days", g.match(at(S), at(U), 90))]
(ROOT / "results/tab_fair.tex").write_text("\n".join(rows) + "\n")
print("median by year", {y: (len(z), round(z["diff"].median(), 1), round(U[U.day.dt.year == y]["diff"].median(), 1)) for y, z in S.groupby(S.day.dt.year)})

c = pd.concat([S, U]).assign(sec=lambda x: (x.type == "Bank-guaranteed") * 1.0, month=lambda x: x.day.dt.strftime("%Y%m"), years=lambda x: x.tenor.round().astype(int))
for name, z, y, num, cat in (("difference, month", c, "diff", ["sec"], ["month"]), ("difference, all effects", c, "diff", ["sec", "amort", "lamt"], ["curve", "years", "month"]),
                             ("difference, all effects, without five largest", c[~c.issuer.isin(big)], "diff", ["sec", "amort", "lamt"], ["curve", "years", "month"]),
                             ("coupon, rating at issuance", c, "y", ["sec", "amort", "lamt"], ["curve", "years", "month"])):
    r = g.ols(z.assign(y=z[y]), num, cat)
    print(name, tuple(np.round(r[0]["sec"], 1).tolist()), "n", r[1], "issuers", r[2])

q = g.ols(c.assign(y=c["diff"], con=c.sec * c.construction, non=c.sec * ~c.construction), ["con", "non", "amort", "lamt"], ["curve", "years", "month"])[0]
print("difference, all effects: construction", tuple(np.round(q["con"], 1).tolist()), "other", tuple(np.round(q["non"], 1).tolist()))
print("medians: construction", round(S[S.construction]["diff"].median(), 1), "other", round(S[~S.construction]["diff"].median(), 1))

w = pd.concat([S, U, B]).assign(y=lambda v: v["diff"], sec=lambda v: (v.type == "Bank-guaranteed") * 1.0, deb=lambda v: ((v.type == "Unsecured") & (v.kind == "bank")) * 1.0,
                               month=lambda v: v.day.dt.strftime("%Y%m"), years=lambda v: v.tenor.round().astype(int))
q = g.ols(w, ["sec", "deb", "amort", "lamt"], ["curve", "years", "month"])[0]
print("difference, three classes against unsecured corporate bonds:", {k: tuple(np.round(q[k], 1).tolist()) for k in ("sec", "deb")})

# Guaranteed bonds without a fair yield near issuance, and why Panel B has more bonds than the matching with current ratings
miss = d[(d.type == "Bank-guaranteed") & ~d.BondCode.isin(S.BondCode)]
print("no fair yield:", len(miss), miss.groupby("issuer").size().to_dict(), miss.GuaranteeDescription.tolist())
cur = g.match(*(d0 for d0 in (lambda a: (a[a.type == "Bank-guaranteed"], a[(a.type == "Unsecured") & (a.kind == "corporate")]))(g.load()[0])))
iss = g.match(at(S), at(U))
gone, new = set(cur.code) - set(iss.code), set(iss.code) - set(cur.code)
print("matched with current ratings", len(cur), "| at issuance", len(iss), "| both", len(set(cur.code) & set(iss.code)), "| lost", len(gone), "of which no fair yield", len(gone - set(S.BondCode)), "| gained", len(new))
print("median absolute difference from the fair yield:", {n: round(z["diff"].abs().median(), 1) for n, z in (("guaranteed", S), ("unsecured", U), ("without five largest", U[~U.issuer.isin(big)]))})

# Deviation by year of issue: bonds, issuers, median and quartiles
def by_year(q):
    v = q["diff"]
    return [str(len(q)), str(q.issuer.nunique()), f"{v.median():.1f}", f"[{v.quantile(.25):.1f}, {v.quantile(.75):.1f}]"]
rows = [re.sub(r"(?<![\w.])-(?=\d)", "$-$", " & ".join([str(y)] + by_year(S[S.day.dt.year == y]) + by_year(U[U.day.dt.year == y])) + " \\\\") for y in range(2022, 2027)]
print("\n".join(rows))
(ROOT / "results/tab_year.tex").write_text("\n".join(rows) + "\n")

# Out of time: add the median deviation of guaranteed bonds issued in 2022 to 2024 to the fair yield of later issues
add = S[S.day < "2025"]["diff"].median()
print("add-on from", (S.day < "2025").sum(), "bonds of", S[S.day < "2025"].issuer.nunique(), "issuers:", round(add, 1))
rng, rows = np.random.default_rng(1), []
for name, z in (("Guaranteed", S), ("Unsecured", U)):
    for y in (2025, 2026):
        q = z[z.day.dt.year == y]
        gain = (q["diff"] - add).abs() - q["diff"].abs()
        by = [gain[q.issuer == i].to_numpy() for i in q.issuer.unique()]
        lo, hi = np.percentile([np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(5000)], [2.5, 97.5])
        cells = [f"{name}, {y}", len(q), len(by), f"{q['diff'].abs().mean():.1f}", f"{(q['diff'] - add).abs().mean():.1f}", f"{gain.mean():.1f}", f"[{lo:.1f}, {hi:.1f}]", f"{(q['diff'] - add).median():.1f}"]
        rows.append(re.sub(r"(?<![\w.])-(?=\d)", "$-$", " & ".join(map(str, cells)) + " \\\\"))
        print(rows[-1])
(ROOT / "results/tab_oos.tex").write_text("\n".join(rows) + "\n")
z = S.sort_values("day")
r = pd.DataFrame([(t.day.year, abs(t.diff), abs(t.diff - z[z.day < t.day.replace(day=1)]["diff"].median())) for t in z[z.day >= "2023"].itertuples()], columns=["year", "official", "adjusted"])
print("add-on updated every month from all earlier issues, mean absolute error:", r.groupby("year").mean().round(1).to_dict("index"))
# Size of the deviation in money, bond by bond at par with annual coupons, repayment at maturity
price = lambda c, y, n: sum(c / (1 + y) ** k for k in range(1, n + 1)) + (1 + y) ** -n
effect = [price(t.y / 1e4, (t.y - t.diff) / 1e4, max(1, round(t.tenor))) - 1 for t in S.itertuples()]
print("official price above par: at the median deviation, 5 years", round(100 * (price(.0196, .0196 - S["diff"].median() / 1e4, 5) - 1), 2), "% | sum over", len(S), "bonds, NT$bn", round((np.array(effect) * S.amount).sum() / 1e9, 2), "of", round(S.amount.sum() / 1e9, 1), "| amount-weighted deviation", round((S["diff"] * S.amount).sum() / S.amount.sum(), 1))

# Do bonds of one issuer, issued on different dates, share a component? Correlation of residuals, against random permutations
z = c[c.sec == 1].assign(quarter=lambda v: v.day.dt.to_period("Q").astype(str), year=lambda v: v.day.dt.year.astype(str))
same = (z.issuer.to_numpy()[:, None] == z.issuer.to_numpy()) & (z.day.to_numpy()[:, None] != z.day.to_numpy())
for time in ("year", "quarter"):
    X = np.column_stack([np.ones(len(z)), z.tenor, z.lamt, z.amort] + [(z[k] == v).to_numpy(float) for k in ("curve", time) for v in sorted(z[k].unique())[1:]])
    e = z["diff"].to_numpy() - X @ np.linalg.lstsq(X, z["diff"].to_numpy(), rcond=None)[0]
    corr, rng = lambda v: (np.outer(v, v) * same).sum() / same.sum() / v.var(), np.random.default_rng(1)
    null = np.percentile([corr(rng.permutation(e)) for _ in range(3000)], [2.5, 97.5]).round(2)
    print("same issuer, effects for", time, "| pairs", same.sum() // 2, "| correlation", round(corr(e), 2), "| permutation interval", null.tolist())

t = pd.read_csv(PRIVATE / "trade_vs_fair.csv", parse_dates=["date"]).merge(d[d.type == "Bank-guaranteed"][["BondCode", "issuer", "day"]], left_on="code", right_on="BondCode")
t = t[(t.date - t.day).dt.days >= 30]
w = t.groupby(["code", "issuer"]).error_bp.mean().reset_index(name="diff")
print("trades 30 days or more after issue:", len(t), "| by bond", {k: round(float(v), 2) for k, v in g.summary(w).items()})
