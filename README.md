# Bank guarantees in the New Taiwan dollar bond market

Data and code for a comparison of coupons on bank-guaranteed and unsecured New Taiwan dollar corporate bonds with the same credit rating. Everything runs from the data in this repository; nothing is downloaded.

This is research code, not investment advice.

## Main results

- Senior guaranteed bonds pay a median of 11.7 basis points more than unsecured corporate bonds with the same rating notch and tenor issued within 30 days (77 bonds, 95% interval 7.5 to 16.3). Regressions give 10 to 12 basis points.
- When issue size and repayment type are also matched, only 9 bonds remain and the gap (5.0) is not significant.
- The official guarantee code does not flag guaranteed bonds that are also subordinated. 26 such bonds are identified and excluded.

**Correction, 30 December 2026.** The first version treated those 26 bonds as senior and reported 12.5 basis points (84 bonds) and regression estimates of 35 to 39. It also compared tranches with different guarantors using 20 pairs; 10 remain. The analysis of persistence was removed.

## Reproduce

Python 3.10 or later. Run from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

Write the tables and the figure to `results/` (about 10 seconds):

```bash
python3 src/guarantee_gap.py
```

Run the tests:

```bash
python3 -m unittest discover -s tests
```

## Method

Each bond gets a national-scale rating: its own rating if it has one, otherwise the guarantor's rating (guaranteed bonds) or the issuer's rating (unsecured bonds), lowered by one notch if the bond is subordinated. This follows the published rule of the Taipei Exchange (TPEx). Each senior guaranteed bond is then compared with the average coupon of all unsecured corporate bonds of other issuers with the same notch, a tenor within half a year and a close issue date.

## Data

`data/issuance/` holds the TPEx issuance files of 29 December 2026 for corporate bonds ([data.gov.tw 11405](https://data.gov.tw/dataset/11405)) and bank debentures ([data.gov.tw 11404](https://data.gov.tw/dataset/11404)).

`data/seniority_corrections.csv` lists 28 bonds whose seniority is not visible in the official code (26 guaranteed, 2 unsecured), with the basis and source of each correction. Three are inferred from an earlier issue of the same issuer.

## Limitations

- Ratings are those of December 2026, not those at issuance.
- Guaranteed bonds of non-financial issuers were not checked one by one for subordination.
- Matured bonds are not in the sample.
- The coupon is used as the issue yield, which assumes issuance at par.

## License

Code: MIT, see [LICENSE](LICENSE). The MIT license does not cover the data. The files in `data/issuance/` are published by the Taipei Exchange under the [Open Government Data License, version 1.0](https://data.gov.tw/license) (政府資料開放授權條款－第1版) and are redistributed unmodified with attribution.
