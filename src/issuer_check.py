"""Do the size, leverage and profitability of the issuer explain the gaps?

  PRIVATE_DATA=/path python3 src/issuer_check.py     # writes results/tab_issuer.tex; also runs fair_check.py

Input: mops/*.csv in the folder PRIVATE_DATA, balance sheets and income statements of listed and OTC companies outside finance for the fourth quarters of 2020 to 2025,
downloaded by hand from the Market Observation Post System (not redistributed). Each bond gets the accounts of the year before issuance.
"""
import re

import numpy as np
import pandas as pd

from fair_check import PRIVATE, ROOT, g, x as fairs

num = lambda s: pd.to_numeric(s.str.replace(",", ""), errors="coerce")
files = [pd.read_csv(p, encoding="cp950", dtype=str) for p in sorted((PRIVATE / "mops").glob("*.csv"))]
b, inc = (pd.concat([f for f in files if c in f]) for c in ("資產總計", "稅前淨利（淨損）"))
assert set(b["季別"]) == set(inc["季別"]) == {"4"}
inc = pd.DataFrame(dict(IssuerCode=inc["公司代號"].str.strip(), fy=inc["年度"].astype(int) + 1911, profit=num(inc["稅前淨利（淨損）"]) / 1e6)).drop_duplicates(["IssuerCode", "fy"])
b = pd.DataFrame(dict(IssuerCode=b["公司代號"].str.strip(), fy=b["年度"].astype(int) + 1911, assets=num(b["資產總計"]) / 1e6, lev=100 * num(b["負債總計"]) / num(b["資產總計"]),
                      equity=num(b["歸屬於母公司業主之權益合計"]).fillna(num(b["權益總計"])) / 1e6))
b = b.drop_duplicates(["IssuerCode", "fy"]).merge(inc, on=["IssuerCode", "fy"], how="left").assign(roa=lambda x: 100 * x.profit / x.assets)
d, _ = g.load()


def add(x, lag=0):
    """lag=1: for issues before April the accounts of the year before last, since the latest are not yet published."""
    x = x.assign(IssuerCode=x.IssuerCode.astype(str).str.strip(), fy=x.day.dt.year - 1 - lag * (x.day.dt.month < 4))
    return x.merge(b, on=["IssuerCode", "fy"], how="left").assign(size=lambda v: np.log(v.assets))


pool = lambda *z: pd.concat(z).assign(sec=lambda x: (x.type == "Bank-guaranteed") * 1.0, month=lambda x: x.day.dt.strftime("%Y%m"),
                                     quarter=lambda x: x.day.dt.to_period("Q").astype(str), years=lambda x: x.tenor.round().astype(int))
S = add(d[d.type == "Bank-guaranteed"]).assign(bank=lambda x: x.GuaranteeDescription.map(g.bank))
allU = add(d[(d.type == "Unsecured") & (d.kind == "corporate")])
U, B = allU[allU.assets.notna() & allU.roa.notna()], d[(d.type == "Unsecured") & (d.kind == "bank")].assign(bank=lambda x: x.issuer)
print("with accounts: guaranteed", (S.assets.notna() & S.roa.notna()).sum(), "of", len(S), "| unsecured", len(U), "of", len(allU), "issuers", U.issuer.nunique())
for n, z in (("guaranteed", S), ("unsecured", U)):
    print(n, "assets, NT$bn", z.assets.quantile([0, .25, .5, .75, 1]).round(1).tolist(), "leverage", round(z.lev.median(), 1), "return on assets", round(z.roa.median(), 1), "losses", (z.roa < 0).sum())
print("guaranteed bonds whose issuer is smaller than every unsecured issuer:", (S.assets < U.assets.min()).sum())

ms, ml, mr = S["size"].mean(), S.lev.mean(), S.roa.mean()
center = lambda x: x.assign(size=x["size"] - ms, lev=(x.lev - ml) / 10, roa=x.roa - mr)  # leverage in units of 10 percentage points
corp, byb = ["rating", "years", "month"], ["bank", "years", "month"]
K = S[S.bank.isin(B.bank)]
own = pool(K, B[B.bank.isin(K.bank)].assign(size=ms, lev=ml, roa=mr))
c = pool(S, U)
near = c[c.assets.between(U.assets.min(), S.assets.max())]
rows = []


def row(name, x, terms, cat):
    r = g.ols(center(x), terms + ["amort", "lamt"], cat)
    print(name, {t: tuple(np.round(r[0][t], 1).tolist()) for t in terms}, "n", r[1], "issuers", r[2], "guaranteed", int(x.sec.sum()))
    cell = [f"{r[0][t][0]:.1f} ({r[0][t][1]:.1f})" if t in terms else "" for t in ("sec", "size", "lev", "roa")]
    rows.append(re.sub(r"(?<![\w.])-(?=\d)", "$-$", " & ".join([name, *cell, str(int(x.sec.sum())), str(r[1])]) + " \\\\"))


head = lambda s: rows.append("\\multicolumn{7}{l}{\\emph{" + s + "}}\\\\")
head("Panel A. Against unsecured corporate bonds")
row("No issuer controls", c, ["sec"], corp)
row("Issuer controls", c, ["sec", "size", "lev", "roa"], corp)
row("Same, issuers of overlapping size", near, ["sec", "size", "lev", "roa"], corp)
rows.append("\\addlinespace"); head("Panel B. Guaranteed bonds only")
only = pool(S)
row("Coupon, effects for rating", only, ["size", "lev", "roa"], ["rating", "years", "quarter"])
row("Coupon, effects for guarantor", only[only.bank.notna()], ["size", "lev", "roa"], ["bank", "years", "quarter"])
row("Coupon minus fair yield", only.merge(fairs[["BondCode", "diff"]], on="BondCode").assign(y=lambda x: x["diff"]), ["size", "lev", "roa"], ["rating", "years", "quarter"])
(ROOT / "results/tab_issuer.tex").write_text("\n".join(rows) + "\n")

print("overlap: NT$bn", round(near.assets.min(), 1), round(near.assets.max(), 1), "issuers", near[near.sec == 1].issuer.nunique(), near[near.sec == 0].issuer.nunique(), "bonds", int(near.sec.sum()), int((1 - near.sec).sum()))
print("correlation of the guarantee with log assets", round(np.corrcoef(c.sec, c["size"])[0, 1], 2))
f = c.merge(fairs[["BondCode", "diff"]], on="BondCode").assign(y=lambda x: x["diff"])
row("fair yield, no issuer controls", f, ["sec"], corp)
row("fair yield, issuer controls", f, ["sec", "size", "lev", "roa"], corp)
for v in ("assets", "lev", "roa"):
    for high in (False, True):
        row(f"guarantor's debentures, issuers with {v} above median: {high}", own[(own.sec == 0) | ((own[v] > S[v].median()) == high)], ["sec"], byb)
L = add(d[d.type == "Bank-guaranteed"], 1).assign(bank=lambda x: x.GuaranteeDescription.map(g.bank))
V = add(d[(d.type == "Unsecured") & (d.kind == "corporate")], 1)
row("published accounts only, corporate", pool(L[L.assets.notna()], V[V.assets.notna()]), ["sec", "size", "lev", "roa"], corp)
row("published accounts only, guaranteed bonds", pool(L[L.assets.notna()]), ["size", "lev", "roa"], ["rating", "years", "quarter"])
# The limit for insurers: corporate bonds of one company up to 10 percent of its equity
cap, size = S.equity / 10, S.amount / 1e9
print("10 percent of equity, NT$bn, median", round(cap.median(), 2), "| relative to the issue, median", round((cap / size).median(), 2), "| below the issue", (cap < size).sum(), "| below half of it", (cap < size / 2).sum(), "of", len(S))
own_debt = S.assign(o=pd.to_numeric(S.OutstandingAmount, errors="coerce") / 1e9, cap=cap).sort_values("day").groupby("issuer").agg(o=("o", "sum"), cap=("cap", "last"))
print("relative to all senior guaranteed bonds of the issuer outstanding, median", round((own_debt.cap / own_debt.o).median(), 2))
