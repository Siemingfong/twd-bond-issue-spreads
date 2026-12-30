import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import guarantee_gap as g


def bonds(rows):
    d = pd.DataFrame(rows, columns=["BondCode", "issuer", "day", "tenor", "rating", "y", "amount", "amort"])
    d["day"], d["lamt"] = pd.to_datetime(d.day), np.log(d.amount)
    return d


class Rating(unittest.TestCase):
    def test_notch(self):
        self.assertEqual(g.notch(" AA-(twn)"), "twAA-")
        self.assertEqual(g.notch("twA+"), "twA+")
        self.assertIsNone(g.notch("A3"))
        self.assertIsNone(g.notch("twBB+"))

    def test_source(self):
        self.assertEqual(g.rating("twA", "twAAA", "twAA", "1"), "twA")       # own rating first
        self.assertEqual(g.rating("", "twA", "twAA", "1"), "twAA")           # guarantor
        self.assertEqual(g.rating("", "twA", "twAA", "2"), "twA")            # issuer
        self.assertEqual(g.rating("", "twA", "", "5"), "twA-")               # one notch lower
        self.assertEqual(g.rating("", "twAAA", "twAA", "1s"), "twAA-")       # guaranteed and subordinated
        self.assertIsNone(g.rating("", "twBBB", "", "5"))
        self.assertIsNone(g.rating("", "twA", "", "1"))                      # issuer rating is not used for guaranteed


class Construction(unittest.TestCase):
    def test_list(self):
        d, _ = g.load()
        names = set(pd.read_csv(g.DATA.parent / "construction_issuers.csv").issuer)
        self.assertEqual(names - set(d[d.type == "Bank-guaranteed"].issuer), set())       # every name matches the data
        self.assertFalse(d[(d.type == "Unsecured") & (d.kind == "corporate")].construction.any())


class Match(unittest.TestCase):
    S = bonds([("S", "a", "2024-01-31", 5, "twAA", 200, 1e9, 0)])

    def test_rules(self):
        U = bonds([("1", "b", "2024-01-31", 5, "twAA", 180, 1e9, 0), ("2", "c", "2024-03-01", 5.5, "twAA", 190, 5e9, 1),
                   ("3", "b", "2024-03-02", 5, "twAA", 100, 1e9, 0), ("4", "b", "2024-01-31", 5.6, "twAA", 100, 1e9, 0),
                   ("5", "b", "2024-01-31", 5, "twAA+", 100, 1e9, 0), ("6", "a", "2024-01-31", 5, "twAA", 100, 1e9, 0)])
        r = g.match(self.S, U)
        self.assertEqual((r["diff"][0], r.controls[0]), (15, 2))
        self.assertEqual(g.match(self.S, U, size=2)["diff"][0], 20)
        self.assertEqual(g.match(self.S, U, amort=True)["diff"][0], 20)

    def test_same_bank(self):
        U = bonds([("1", "x", "2024-01-31", 5, "twA", 170, 1e9, 0), ("2", "y", "2024-01-31", 5, "twAA", 190, 1e9, 0)]).assign(bank=["x", "y"])
        self.assertEqual(g.match(self.S.assign(bank="x"), U, same="bank")["diff"].tolist(), [30])
        self.assertEqual(g.bank("由第一商業銀行股份有限公司保證"), "第一銀行")
        self.assertEqual(g.bank("臺灣中小企業銀行股份有限公司"), "臺企銀")
        self.assertIsNone(g.bank("666000000"))

    def test_no_match(self):
        self.assertEqual(len(g.match(self.S, self.S)), 0)


class Other(unittest.TestCase):
    def test_twins(self):
        S = bonds([("1", "a", "2024-01-31", 5, "twAAA", 200, 1e9, 0), ("2", "a", "2024-01-31", 5, "twAA", 203, 1e9, 0),
                   ("3", "a", "2024-01-31", 7, "twA", 230, 1e9, 0), ("4", "a", "2024-01-31", 5, "twAA", 203, 1e9, 0)])
        t = g.twins(S)
        self.assertEqual(list(t["diff"]), [3, 3])
        self.assertEqual(set(t.notches), {2})

    def test_ols(self):
        rng = np.random.default_rng(0)
        x = pd.DataFrame({"a": rng.normal(size=400), "c": rng.integers(0, 3, 400), "issuer": rng.integers(0, 40, 400)})
        x["y"] = 5 * x.a + 10 * x.c + rng.normal(size=400)
        b, n, G, r2 = g.ols(x, ["a"], ["c"])
        self.assertAlmostEqual(b["a"][0], 5, delta=0.2)
        self.assertTrue(0.03 < b["a"][1] < 0.08)
        self.assertEqual((n, G), (400, 40))
        self.assertGreater(r2, 0.9)

    def test_data(self):
        d, steps = g.load()
        self.assertEqual(steps[0][1], 1497)
        self.assertEqual(steps[-1][1], len(d))
        self.assertTrue(d.BondCode.is_unique and d.y.gt(0).all() and d.rating.isin(g.NOTCHES).all())
        fix = pd.read_csv(g.ROOT / "data/seniority_corrections.csv")
        self.assertTrue(fix.code.is_unique and fix.code.isin(d.BondCode).all())
        self.assertEqual(d[d.code.isin(["1s"])].shape[0], 26)
        check = pd.read_csv(g.ROOT / "data/seniority_check.csv")
        self.assertEqual(set(check.code), set(d[d.code == "1"].BondCode))     # every senior guaranteed bond was checked
        self.assertTrue(check.seniority.eq("senior").all() and check.source.notna().all())
        text = d.GuaranteeDescription.str.contains("次順位")
        self.assertFalse((text & d.code.isin(["1", "2"])).any())              # no subordinated text left in the senior groups


if __name__ == "__main__":
    unittest.main()
