"""Coupons of bank-guaranteed and unsecured New Taiwan dollar bonds with the same rating.

  python3 src/guarantee_gap.py                 # tables and figure in results/
  python3 src/guarantee_gap.py --out paper

Input: data/issuance/*.json, the TPEx issuance files (Open Government Data License, data.gov.tw 11405 and 11404).
Nothing is downloaded.

- Rating: the bond's own rating; otherwise the guarantor's (guaranteed) or the issuer's (unsecured), lowered by
  one notch if the bond is subordinated. This is the published TPEx rule.
- Seniority: the file has one code for guarantee and seniority, so a guaranteed subordinated bond looks like any other
  guaranteed bond. data/seniority_corrections.csv lists the bonds found to be subordinated, with sources.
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
TYPES = {"2": "Unsecured", "1": "Bank-guaranteed", "5": "Subordinated", "1s": "Guaranteed, subordinated"}   # 1s: see corrections

BANKS = {"合作金庫": "合庫", "華南": "華南銀行", "全國農業金庫": "農業金庫", "兆豐": "兆豐銀行", "第一商業": "第一銀行", "中小企業": "臺企銀",
         "臺灣銀行": "臺銀", "彰化": "彰銀", "永豐": "永豐銀行", "遠東": "遠東銀", "上海": "上海商銀", "土地": "土地銀行", "元大": "元大銀行",
         "高雄": "高雄銀", "玉山": "玉山銀行"}                       # guarantee description -> issuer name in the debenture file


UNDERWRITERS = ["合作金庫", "兆豐", "華南", "第一金", "臺銀", "彰化", "臺灣土地", "永豐", "台中銀", "玉山", "富邦", "元大", "群益", "凱基", "元富",
                "國泰", "中國信託", "統一", "台新"]                                     # one name per group; other names form one group
STATE = ["合作金庫", "兆豐", "華南", "第一金", "臺銀", "彰化", "臺灣土地"]                    # groups of the large state-linked banks


def bank(text):
    """Guarantor named in a guarantee description, if it has senior debentures in the file."""
    hit = [v for k, v in BANKS.items() if k in str(text)]
    return hit[0] if len(hit) == 1 else None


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
    r = notch(guarantor if code in ("1", "1s") else issuer)
    if r and code in ("5", "1s"):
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
    sub = d.BondCode.isin(pd.read_csv(ROOT / "data/seniority_corrections.csv").code)
    d["code"] = d.Guaranteed.mask(sub, d.Guaranteed.map({"1": "1s", "2": "5"}))
    d["issuer"], d["type"] = d.IssuerName.str.strip(), d.code.map(TYPES)
    d["rating"] = [rating(*r) for r in zip(d.BondRating, d.IssuerRating, d.GuarantorRating, d.code)]
    d["construction"] = d.issuer.isin(pd.read_csv(ROOT / "data/construction_issuers.csv").issuer)
    d["house"] = d.Underwriter.fillna("").map(lambda t: next((k for k in UNDERWRITERS if k in t), "other"))
    d["interest"] = d.GuaranteeDescription.str.contains("利息|從屬")                    # text names interest or accessory debts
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


def match(S, U, days=30, size=None, amort=False, tenor=0.5, same="rating"):
    """One row per matched bond in S: the difference from the mean coupon of its matches in U (other issuers only).
    same: the column that must be equal, "rating" or "bank" (the guarantor of S is the issuer of U)."""
    out = []
    for a in S.itertuples():
        z = U[(U[same] == getattr(a, same)) & ((U.tenor - a.tenor).abs() <= tenor) & ((U.day - a.day).abs().dt.days <= days)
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


def ols(x, num, cat, cluster="issuer"):
    """Coefficients with clustered (CR1) standard errors, bonds, issuers, adjusted R2."""
    cols = [np.ones(len(x))] + [x[c].to_numpy(float) for c in num]
    for c in cat:
        v = x[c].astype(str)
        cols += [(v == lv).to_numpy(float) for lv in sorted(v.unique())[1:]]
    X, y = np.column_stack(cols), x.y.to_numpy(float)
    P = np.linalg.pinv(X.T @ X)
    b = P @ X.T @ y
    e, k, n = y - X @ b, np.linalg.matrix_rank(X), len(y)
    g = pd.factorize(x[cluster])[0]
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
    S, B = S.assign(bank=S.GuaranteeDescription.map(bank)), B.assign(bank=B.issuer)
    print("guaranteed with own rating", int(S.BondRating.map(notch).notna().sum()), "| with issuer rating",
          int(S.IssuerRating.map(notch).notna().sum()), "| first issue", S.day.min().date())

    rows = []
    label = d.type.mask((d.type == "Unsecured") & (d.kind == "corporate"), "Unsecured corporate").mask(
        (d.type == "Unsecured") & (d.kind == "bank"), "Senior bank debentures")
    for t in ("Unsecured corporate", "Senior bank debentures", *list(TYPES.values())[1:]):
        for g in ("All", "twAAA", "twAA", "twA", "twBBB"):
            x = d[(label == t) & ((g == "All") | (d.rating.str.rstrip("+-") == g))]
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
             ("\\quad within 90 days", match(S, U, 90, size=2, amort=True)),
             ("Excluding five largest unsecured issuers", match(S, U[~U.issuer.isin(big)])),
             ("\\quad within 90 days ", match(S, U[~U.issuer.isin(big)], 90)),
             ("Guarantee text names interest", match(S[S.interest], U)), ("Issued in 2026", match(S[S.day >= "2026"], U)),
             ("Issued before 2026", match(S[S.day < "2026"], U)), ("Controls: senior bank debentures", match(S, B))]
    rows = []
    for name, r in specs:
        s = summary(r)
        rows.append(f"{name} & {s['n']} & {s['issuers']} & {s['median']:.1f} & [{s['lo']:.1f}, {s['hi']:.1f}] & {s['mean']:.1f} & "
                    f"{100 * s['positive']:.0f}\\% & " + ("$<$0.001" if s["p"] < 0.001 else f"{s['p']:.3f}") + " \\\\")
    write("tab_match.tex", rows)
    few = specs[5][1].code
    print("bonds matched without the five largest, gap to all controls:", {k: round(float(v), 1) for k, v in summary(base[base.code.isin(few)]).items()})
    raw = d.assign(rating=[rating(*r) for r in zip(d.BondRating, d.IssuerRating, d.GuarantorRating, d.Guaranteed)])
    raw = match(raw[raw.Guaranteed == "1"], raw[(raw.Guaranteed == "2") & (raw.kind == "corporate")])
    print("seniority as coded in the file:", {k: round(float(v), 1) for k, v in summary(raw).items()})
    print("baseline: largest tenor difference %.2f years, mean date difference %.1f days, median controls %d" %
          (base.d_tenor.abs().max(), base.d_days.mean(), base.controls.median()))

    K = S[S.bank.isin(B.bank)]
    print("guarantor identified and with senior debentures:", len(K), "of", len(S), "| rating differs from the debenture file:",
          sum(x.rating not in set(B[B.bank == x.bank].rating) for x in K.itertuples()))
    rows = []
    for days in (30, 90, 180):
        x = match(K, B, days, same="bank")
        v, nb = summary(x), K.set_index("BondCode").bank[x.code].nunique()
        rows.append(f"Within {days} days & {v['n']} & {v['issuers']} & {nb} & {v['median']:.1f} & [{v['lo']:.1f}, {v['hi']:.1f}] & {v['mean']:.1f} & "
                    f"{100 * v['positive']:.0f}\\% \\\\")
    write("tab_bank.tex", rows)

    def panel(*x):
        return pd.concat(x).assign(sec=lambda x: (x.type == "Bank-guaranteed") * 1.0, month=lambda x: x.day.dt.strftime("%Y%m"),
                                   years=lambda x: x.tenor.round().astype(int), ym=lambda x: x.years.astype(str) + "/" + x.month,
                                   rq=lambda x: x.rating + x.day.dt.to_period("Q").astype(str))
    k = panel(K, B[B.bank.isin(K.bank)])
    for num in (["sec"], ["sec", "amort", "lamt"]):
        x = ols(k, num, ["bank", "years", "month"])
        print("bank, tenor and month effects:", {n: tuple(np.round(v, 1).tolist()) for n, v in x[0].items()}, "n", x[1])

    x = ols(k, ["sec"], ["bank", "years", "month"], "bank")
    print("same, clustered by bank:", tuple(np.round(x[0]["sec"], 1).tolist()), "banks", x[2])

    c, ctl = panel(S, U), ["amort", "lamt"]
    fe = ["rating", "years", "month"]

    # Construction companies against other issuers of guaranteed bonds
    print("construction:", int(S.construction.sum()), "of", len(S), "guaranteed bonds,", S[S.construction].issuer.nunique(), "issuers | unsecured", int(U.construction.sum()))
    split = lambda x: x.assign(con=x.sec * x.construction, non=x.sec * ~x.construction)
    est = lambda v: f"{v[0]:.1f} & ({v[1]:.1f})"
    groups, rows = ((S[S.construction], K[K.construction]), (S[~S.construction], K[~K.construction])), []
    for name, days in (("Matched, corporate bonds, 30 days", 30), ("Matched, corporate bonds, 90 days", 90)):
        v = [summary(match(a, U, days)) for a, _ in groups]
        rows.append(f"{name} & " + " & ".join(f"{q['median']:.1f} & [{q['lo']:.1f}, {q['hi']:.1f}] & {q['n']}" for q in v) + " \\\\")
    v = [ols(panel(a, U), ["sec", *ctl], fe)[0]["sec"] for a, _ in groups]
    rows.append("Regression, corporate bonds & " + " & ".join(f"{est(q)} & {len(a)}" for q, (a, _) in zip(v, groups)) + " \\\\")
    v = [ols(panel(b, B[B.bank.isin(b.bank)]), ["sec", *ctl], ["bank", "years", "month"])[0]["sec"] for _, b in groups]
    rows.append("Regression, debentures of the guarantor & " + " & ".join(f"{est(q)} & {len(b)}" for q, (_, b) in zip(v, groups)) + " \\\\")
    write("tab_sector.tex", rows)
    for name, x, f in (("corporate bonds", c, fe), ("debentures of the guarantor", k, ["bank", "years", "month"])):
        q = ols(split(x), ["sec", "con", *ctl], f)[0]
        print(f"construction minus other, {name}:", tuple(np.round(q["con"], 1).tolist()))
    q = ols(split(panel(S)), ["con", *ctl], fe)[0]
    print("construction minus other, guaranteed bonds only:", tuple(np.round(q["con"], 1).tolist()))
    both = set(c.month[(c.sec == 1) & c.construction]) & set(c.month[(c.sec == 1) & ~c.construction])
    x = split(c[c.month.isin(both)])
    q = ols(x, ["sec", "con", *ctl], fe)[0]
    print("same, only the", len(both), "months with both groups:", tuple(np.round(q["con"], 1).tolist()), "guaranteed bonds", int(x.sec.sum()))

    # Does it matter whether the guarantee text names interest?
    for name, x, f in (("corporate bonds", c, fe), ("debentures of the guarantor", k, ["bank", "years", "month"])):
        q = ols(x.assign(names=x.sec * x.interest), ["sec", "names", *ctl], f)[0]
        print(f"guarantee text names interest minus other, {name}:", tuple(np.round(q["names"], 1).tolist()), int((x.sec * x.interest).sum()))

    q = ols(split(c).assign(names=c.sec * c.interest, sec26=c.sec * (c.day >= "2026")), ["sec", "names", "con", "sec26", *ctl], fe)[0]
    print("guarantee text names interest, with effects for construction and 2026:", tuple(np.round(q["names"], 1).tolist()))
    q = ols(S.assign(names=S.interest * 1.0, con=S.construction * 1.0, quarter=S.day.dt.to_period("Q").astype(str), years=S.tenor.round().astype(int)), ["names", "con", *ctl], ["rating", "years", "quarter"])[0]
    print("guarantee text names interest, guaranteed bonds only:", tuple(np.round(q["names"], 1).tolist()))

    # Three classes in one regression: how much of the gap to debentures do unsecured corporate bonds show as well?
    x = panel(S, B, U).assign(deb=lambda v: (v.kind == "bank") * 1.0)
    x["cor"] = 1 - x.sec - x.deb
    rows = []
    for name, z in (("All debentures", x), ("Debentures of guaranteeing banks", x[(x.deb == 0) | x.issuer.isin(S.bank)]), ("All debentures, issues since 2022", x[x.day >= "2022"])):
        q, n = ols(z, ["sec", "deb", *ctl], fe)[:2]
        w = ols(z, ["sec", "cor", *ctl], fe)[0]
        rows.append(f"{name} & " + " & ".join(f"{v[0]:.1f} ({v[1]:.1f})" for v in (w["sec"], q["sec"], w["cor"])) + f" & {int(z.deb.sum())} & {n} \\\\")
        print("three classes:", rows[-1])
    (out / "tab_class.tex").write_text("\n".join(rows) + "\n")

    # 2026: guaranteed bonds and bank debentures against corporate bonds, issues since 2022
    x = panel(S, B, U)
    x = x[x.day >= "2022"].assign(deb=lambda v: (v.kind == "bank") * 1.0)
    x = x.assign(sec26=x.sec * (x.day >= "2026"), deb26=x.deb * (x.day >= "2026"))
    q = ols(x, ["sec", "deb", "sec26", "deb26", *ctl], fe)
    print("since 2022, against corporate bonds:", {n: tuple(np.round(q[0][n], 1).tolist()) for n in ("sec", "deb", "sec26", "deb26")}, "n", q[1],
          "| 2026 issues", int(x.sec26.sum()), int(x.deb26.sum()))
    x = k.assign(sec26=k.sec * (k.day >= "2026"))
    q = ols(x, ["sec", "sec26", *ctl], ["bank", "years", "month"])[0]
    print("against debentures of the guarantor, change in 2026:", tuple(np.round(q["sec26"], 1).tolist()))
    for cut in ("2023-09-20", "2024-09-20", "2025-09-20"):
        q = ols(split(c).assign(post=c.sec * (c.day >= cut), conpost=c.sec * c.construction * (c.day >= cut)), ["sec", "con", "post", "conpost", *ctl], fe)[0]
        print("extra change for construction after", cut, tuple(np.round(q["conpost"], 1).tolist()))
    lead = [ols(c[lambda x: ~((x.sec == 1) & (x.GuaranteeDescription.str[:6] == b))], ["sec", *ctl], fe)[0]["sec"][0]
            for b in S.GuaranteeDescription.str[:6].unique()]
    print("leaving out one guarantor at a time: %.1f to %.1f" % (min(lead), max(lead)))
    print("underwriter in a state-linked bank group:", int(S.house.isin(STATE).sum()), "of", len(S), "| unsecured", int(U.house.isin(STATE).sum()), "of", len(U))
    print("with underwriter effects:", tuple(np.round(ols(c, ["sec", *ctl], [*fe, "house"])[0]["sec"], 1).tolist()))
    left = pd.to_numeric(S.OutstandingAmount) / 1e9
    print("outstanding, NT$ billion: %.0f, construction %.0f" % (left.sum(), left[S.construction].sum()))
    res = [ols(c, ["sec"], fe), ols(c, ["sec", *ctl], fe), ols(c, ["sec", *ctl], ["ym", "rq"]), ols(c[c.amount <= 2e9], ["sec", *ctl], fe),
           ols(c[~c.issuer.isin(big)], ["sec", *ctl], fe)]
    for name, key in (("rating", c.rating.str.rstrip("+-")), ("year", c.day.dt.year.astype(str))):
        lv = sorted(key[c.sec == 1].unique())
        x = ols(c.assign(**{f"g{v}": c.sec * (key == v) for v in lv}), [f"g{v}" for v in lv] + ctl, fe)[0]
        print("gap by", name, {v: (*np.round(x[f"g{v}"], 1).tolist(), int((c.sec * (key == v)).sum())) for v in lv})
    rows = []
    for v, name in (("sec", "Bank-guaranteed"), ("amort", "Amortizing"), ("lamt", "Log issue size")):
        rows.append(f"{name} & " + " & ".join(f"{r[0][v][0]:.1f}" if v in r[0] else "" for r in res) + " \\\\")
        rows.append(" & " + " & ".join(f"({r[0][v][1]:.1f})" if v in r[0] else "" for r in res) + " \\\\")
    rows += ["\\midrule", "Bonds & " + " & ".join(str(r[1]) for r in res) + " \\\\",
             "Issuers & " + " & ".join(str(r[2]) for r in res) + " \\\\",
             "Adjusted $R^2$ & " + " & ".join(f"{r[3]:.2f}" for r in res) + " \\\\"]
    write("tab_reg.tex", rows)

    print("coupon change per notch down, tenor and month effects")
    for name, x in (("unsecured corporate", U), ("guaranteed", S)):
        x = x.assign(k=lambda v: v.rating.map(NOTCHES.index), month=lambda v: v.day.dt.strftime("%Y%m"),
                              years=lambda v: v.tenor.round().astype(int))
        (b, se), n, _, _ = (lambda r: (r[0]["k"], *r[1:]))(ols(x, ["k"], ["years", "month"]))
        print(f"  {name}: {b:.1f} ({se:.1f}), n={n}")

    # Guaranteed subordinated bonds against unsecured bonds with the rating of the guarantor (not lowered by a notch)
    G = d[d.code == "1s"]
    G = G.assign(own=G.BondRating.map(notch), rating=[rating(*r, "1") for r in zip(G.BondRating, G.IssuerRating, G.GuarantorRating)])
    print("guaranteed subordinated: with own rating", int(G.own.notna().sum()), "| equal to the guarantor's", int((G.own == G.GuarantorRating.map(notch)).sum()))
    x = match(G, U, 180, tenor=1)
    print("gap to unsecured, 180 days, tenor within a year:", len(x), "bonds, median", round(x["diff"].median(), 1), x.groupby("issuer")["diff"].agg(["size", "median"]).round(1).to_dict("index"))

    x = match(d[d.code == "1s"], U, 180, tenor=1)
    print("the same with the rating lowered by one notch, as in the TPEx rule:", len(x), "bonds, median", round(x["diff"].median(), 1))

    t = twins(S)
    e = t.groupby(["issuer", "day", "tenor"]).agg(pairs=("diff", "size"), high=("high", lambda v: min(v, key=NOTCHES.index)),
                                                  low=("low", lambda v: max(v, key=NOTCHES.index)), max_diff=("diff", lambda v: v.abs().max()))
    print("same issuer, day and tenor, different guarantor rating:", len(t), "pairs,", len(e), "issue dates,", t.issuer.nunique(), "issuers;",
          "equal coupons in", int((t["diff"] == 0).sum()), "pairs; notches apart", t.notches.describe()[["min", "50%", "max"]].tolist())
    print(e.to_string())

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
