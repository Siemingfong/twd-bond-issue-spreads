"""Coupons of bank-guaranteed and unsecured New Taiwan dollar bonds with the same rating.

  python3 src/guarantee_gap.py                 # tables and figure in results/
  python3 src/guarantee_gap.py --out paper

Input: data/issuance/*.json, the TPEx issuance files (Open Government Data License, data.gov.tw 11405 and 11404).
Nothing is downloaded.

- Rating: the bond's own rating; otherwise the guarantor's (guaranteed), the issuer's (senior unsecured), or the
  issuer's lowered by one notch (subordinated). This is the published TPEx rule.
- Match: every guaranteed bond against the average of all unsecured corporate bonds with the same notch, a tenor within
  0.5 years and an issue date within N days. Bootstrap intervals resample issuers of guaranteed bonds.
"""
import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/issuance"
FILES = {"bond_ISSBD4_data": "corporate", "bond_ISSBD3_data": "bank"}
NOTCHES = ["twAAA", "twAA+", "twAA", "twAA-", "twA+", "twA", "twA-", "twBBB+", "twBBB"]
TYPES = {"2": "Unsecured", "1": "Bank-guaranteed", "5": "Subordinated"}
CUTS = ("2023-01-01", "2024-01-01", "2025-01-01")


def notch(x):
    """National-scale rating on the TRC scale; Fitch AA(twn) becomes twAA. None if not a national rating of twBBB or above."""
    x = str(x).strip()
    if x.endswith("(twn)"):
        x = "tw" + x[:-5].strip()
    return x if x in NOTCHES else None


def rating(bond, issuer, guarantor, code):
    own = notch(bond)
    if own:
        return own
    r = notch(guarantor if code == "1" else issuer)
    if r and code == "5":
        k = NOTCHES.index(r) + 1
        r = NOTCHES[k] if k < len(NOTCHES) else None
    return r


def load():
    d = pd.concat([pd.DataFrame(json.loads((DATA / f"{f}.json").read_bytes())).assign(kind=k) for f, k in FILES.items()])
    steps = [("Distinct bonds", len(d := d.drop_duplicates("BondCode", keep="last").copy()))]
    day = lambda c: pd.to_datetime(d[c], errors="coerce", format="%Y%m%d")
    d["day"], d["maturity"], d["option"], asof = day("IssueDate"), day("MaturityDate"), day("PutOptionDate"), day("Date").max()
    d["y"] = pd.to_numeric(d.CouponRate, errors="coerce") * 100                      # basis points
    d["tenor"] = (pd.to_numeric(d.TenorYear, errors="coerce").fillna(0) + pd.to_numeric(d.TenorMonth, errors="coerce").fillna(0) / 12)
    d["amount"] = pd.to_numeric(d.IssueAmount, errors="coerce")
    d["lamt"], d["amort"] = np.log(d.amount), (d.PrincipalRepayment == "2") * 1.0
    d["issuer"], d["type"] = d.IssuerName.str.strip(), d.Guaranteed.map(TYPES)
    d["rating"] = [rating(*r) for r in zip(d.BondRating, d.IssuerRating, d.GuarantorRating, d.Guaranteed)]
    d["life"] = d.IssuerName.str.contains("壽")
    keep = [("with a maturity date", d.maturity.notna()),
            ("fixed positive coupon in New Taiwan dollars", (d.y > 0) & (d.InterestBasis == "1") & (d.Currency == "1")),
            ("issued by the data date", d.day.notna() & (d.day <= asof)),
            ("no repayment date before maturity unless amortizing", ~((d.option < d.maturity) & (d.amort == 0))),
            ("guarantee type and rating of twBBB or above known", d.type.notna() & d.rating.notna() & (d.amount > 0))]
    ok = pd.Series(True, index=d.index)
    for name, k in keep:
        ok &= k
        steps.append((name, int(ok.sum())))
    return d[ok].reset_index(drop=True), steps


def match(S, U, days=30, size=None, amort=False, tenor=0.5):
    """One row per matched bond in S: the difference from the mean coupon of its matches in U (other issuers only)."""
    out = []
    for a in S.itertuples():
        z = U[(U.rating == a.rating) & ((U.tenor - a.tenor).abs() <= tenor) & ((U.day - a.day).abs().dt.days <= days)
              & (U.issuer != a.issuer)]
        if size:
            z = z[(z.lamt - a.lamt).abs() <= np.log(size)]
        if amort:
            z = z[z.amort == a.amort]
        if len(z):
            out.append((a.BondCode, a.issuer, a.day, a.y - z.y.mean(), len(z), a.tenor - z.tenor.mean(), (a.day - z.day.mean()).days))
    return pd.DataFrame(out, columns=["code", "issuer", "day", "diff", "controls", "d_tenor", "d_days"])


def summary(r, n_boot=2000):
    by = [g.to_numpy() for _, g in r.groupby("issuer")["diff"]]
    rng = np.random.default_rng(1)
    b = [np.median(np.concatenate([by[i] for i in rng.integers(len(by), size=len(by))])) for _ in range(n_boot)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(n=len(r), issuers=len(by), median=r["diff"].median(), lo=lo, hi=hi, mean=r["diff"].mean(),
                positive=(r["diff"] > 0).mean(), p=stats.wilcoxon([g.mean() for g in by]).pvalue)


def ols(x, num, cat):
    """Coefficients with issuer-clustered (CR1) standard errors, bonds, issuers, adjusted R2."""
    cols = [np.ones(len(x))] + [x[c].to_numpy(float) for c in num]
    for c in cat:
        v = x[c].astype(str)
        cols += [(v == lv).to_numpy(float) for lv in sorted(v.unique())[1:]]
    X, y = np.column_stack(cols), x.y.to_numpy(float)
    P = np.linalg.pinv(X.T @ X)
    b = P @ X.T @ y
    e, k, n = y - X @ b, np.linalg.matrix_rank(X), len(y)
    g = pd.factorize(x.issuer)[0]
    G = g.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, g, X * e[:, None])
    var = np.diag(P @ S.T @ S @ P) * G / (G - 1) * (n - 1) / (n - k)
    return {c: (b[i + 1], np.sqrt(var[i + 1])) for i, c in enumerate(num)}, n, G, 1 - e @ e / (n - k) / y.var(ddof=1)


def twins(S):
    """Pairs of guaranteed bonds of one issuer, issued on one day with one tenor and repayment type, whose guarantors
    have different ratings. Difference = coupon of the lower-rated guarantor minus the higher-rated one."""
    out = []
    for (issuer, day, tenor, amort), g in S.groupby(["issuer", "day", "tenor", "amort"]):
        for a, b in combinations(g.itertuples(), 2):
            ka, kb = NOTCHES.index(a.rating), NOTCHES.index(b.rating)
            if ka != kb:
                hi, lo = (a, b) if ka < kb else (b, a)
                out.append((issuer, day, tenor, hi.rating, lo.rating, abs(ka - kb), lo.y - hi.y))
    return pd.DataFrame(out, columns=["issuer", "day", "tenor", "high", "low", "notches", "diff"])


def persistence(r, cut, n_perm=5000):
    """Spearman correlation across issuers of the mean gap before (two or more issue dates) and after a cutoff."""
    d = r.groupby(["issuer", "day"], as_index=False)["diff"].mean()
    a, b = d[d.day < cut].groupby("issuer")["diff"].agg(["mean", "size"]), d[d.day >= cut].groupby("issuer")["diff"].mean()
    m = a[a["size"] >= 2].join(b.rename("later"), how="inner")
    x, y = (stats.rankdata(m[c]) for c in ("mean", "later"))
    rho, rng = np.corrcoef(x, y)[0, 1], np.random.default_rng(0)
    p = (sum(abs(np.corrcoef(rng.permutation(x), y)[0, 1]) >= abs(rho) - 1e-12 for _ in range(n_perm)) + 1) / (n_perm + 1)
    return len(m), rho, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results")
    out = ROOT / ap.parse_args().out
    out.mkdir(exist_ok=True)

    def write(name, lines):
        lines = [re.sub(r"(?<![\w.])-(?=\d)", "$-$", x) for x in lines]
        (out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"--- {name}", *lines, sep="\n")

    d, steps = load()
    print(*steps, sep="\n")
    print("issuers", d.issuer.nunique(), "| issue dates", d.day.min().date(), d.day.max().date())
    S = d[d.type == "Bank-guaranteed"]
    U = d[(d.type == "Unsecured") & (d.kind == "corporate")]
    B = d[(d.type == "Unsecured") & (d.kind == "bank")]
    print("guaranteed with issuer rating", int(S.IssuerRating.map(notch).notna().sum()), "| first issue", S.day.min().date(),
          "| life insurers", int(S.life.sum()), sorted(S[S.life].issuer.unique()))

    rows = []
    for t in TYPES.values():
        for g in ("All", "twAAA", "twAA", "twA", "twBBB"):
            x = d[(d.type == t) & ((g == "All") | (d.rating.str.rstrip("+-") == g))]
            if len(x):
                rows.append(f"{t if g == 'All' else ''} & {g} & {len(x)} & {x.issuer.nunique()} & {x.y.median() / 100:.2f} & "
                            f"{x.tenor.median():.0f} & {x.amount.median() / 1e9:.1f} & {x.day.dt.year.median():.0f} \\\\")
        rows.append("\\addlinespace")
    write("tab_desc.tex", rows[:-1])

    big = U.groupby("issuer").size().nlargest(5).index
    print("five largest unsecured issuers", list(big))
    base = match(S, U)
    specs = [("Within 30 days (baseline)", base), ("Within 7 days", match(S, U, 7)), ("Within 90 days", match(S, U, 90)),
             ("Similar size and same repayment", match(S, U, size=2, amort=True)),
             ("Excluding five largest unsecured issuers", match(S, U[~U.issuer.isin(big)])),
             ("Excluding life insurers", match(S[~S.life], U[~U.life])), ("Issued in 2026", match(S[S.day >= "2026"], U)),
             ("Issued before 2026", match(S[S.day < "2026"], U)), ("Controls: senior bank debentures", match(S, B))]
    rows = []
    for name, r in specs:
        s = summary(r)
        rows.append(f"{name} & {s['n']} & {s['issuers']} & {s['median']:.1f} & [{s['lo']:.1f}, {s['hi']:.1f}] & {s['mean']:.1f} & "
                    f"{100 * s['positive']:.0f}\\% & " + ("$<$0.001" if s["p"] < 0.001 else f"{s['p']:.3f}") + " \\\\")
    write("tab_match.tex", rows)
    print("baseline: largest tenor difference %.2f years, mean date difference %.1f days, median controls %d" %
          (base.d_tenor.abs().max(), base.d_days.mean(), base.controls.median()))

    c = pd.concat([S, U]).assign(sec=lambda x: (x.type == "Bank-guaranteed") * 1.0, month=lambda x: x.day.dt.strftime("%Y%m"),
                                 years=lambda x: x.tenor.round().astype(int))
    fe = ["rating", "years", "month"]
    res = [ols(c, ["sec"], fe), ols(c, ["sec", "amort", "lamt"], fe), ols(c[~c.life], ["sec", "amort", "lamt"], fe),
           ols(c[~c.life & (c.day >= "2022")], ["sec", "amort", "lamt"], fe)]
    rows = []
    for v, name in (("sec", "Bank-guaranteed"), ("amort", "Amortizing"), ("lamt", "Log issue size")):
        rows.append(f"{name} & " + " & ".join(f"{r[0][v][0]:.1f}" if v in r[0] else "" for r in res) + " \\\\")
        rows.append(" & " + " & ".join(f"({r[0][v][1]:.1f})" if v in r[0] else "" for r in res) + " \\\\")
    rows += ["\\midrule", "Bonds & " + " & ".join(str(r[1]) for r in res) + " \\\\",
             "Issuers & " + " & ".join(str(r[2]) for r in res) + " \\\\",
             "Adjusted $R^2$ & " + " & ".join(f"{r[3]:.2f}" for r in res) + " \\\\"]
    write("tab_reg.tex", rows)

    print("coupon change per notch down, tenor and month effects, excluding life insurers")
    for name, x in (("unsecured corporate", U), ("guaranteed", S)):
        x = x[~x.life].assign(k=lambda v: v.rating.map(NOTCHES.index), month=lambda v: v.day.dt.strftime("%Y%m"),
                              years=lambda v: v.tenor.round().astype(int))
        (b, se), n, _, _ = (lambda r: (r[0]["k"], *r[1:]))(ols(x, ["k"], ["years", "month"]))
        print(f"  {name}: {b:.1f} ({se:.1f}), n={n}")

    t = twins(S)
    e = t.groupby(["issuer", "day", "tenor"]).agg(pairs=("diff", "size"), high=("high", lambda v: min(v, key=NOTCHES.index)),
                                                  low=("low", lambda v: max(v, key=NOTCHES.index)), max_diff=("diff", lambda v: v.abs().max()))
    print("same issuer, day and tenor, different guarantor rating:", len(t), "pairs,", len(e), "issue dates,", t.issuer.nunique(), "issuers;",
          "equal coupons in", int((t["diff"] == 0).sum()), "pairs; notches apart", t.notches.describe()[["min", "50%", "max"]].tolist())
    print(e.to_string())

    m = match(U, U)
    rows = []
    for cut in CUTS:
        n, rho, p = persistence(m, cut)
        h, z = 1.96 / np.sqrt(n - 3), np.arctanh(rho)
        rows.append(f"{cut[:4]} & {n} & {rho:.2f} & [{np.tanh(z - h):.2f}, {np.tanh(z + h):.2f}] & {p:.3f} & "
                    f"{np.tanh((1.96 + 0.8416) / np.sqrt(n - 3)):.2f} \\\\")
    write("tab_persist.tex", rows)
    print("unsecured corporate bonds with peers", len(m), "issuers", m.issuer.nunique())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), sharex=True)
    bins = np.arange(-40, 86, 5)
    for a, r, col, title in ((ax[0], base, "#D55E00", "(a) Controls: unsecured corporate bonds"),
                             (ax[1], specs[-1][1], "#0072B2", "(b) Controls: senior bank debentures")):
        a.hist(r["diff"], bins=bins, color=col, alpha=.75)
        a.axvline(0, color="black", lw=.8)
        a.axvline(r["diff"].median(), color="black", lw=1, ls="--")
        a.set(xlabel="Coupon difference (bp)", ylabel="Guaranteed bonds")
        a.set_title(title, fontsize=9)
        print("outside figure", title[:3], int(((r["diff"] < -40) | (r["diff"] > 85)).sum()))
    fig.tight_layout()
    fig.savefig(out / "fig_gap.pdf")


if __name__ == "__main__":
    main()
