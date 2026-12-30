# Bank guarantees in the New Taiwan dollar bond market

Data and code for a comparison of coupons on bank-guaranteed and unsecured New Taiwan dollar corporate bonds with the same credit rating. Everything runs from the data in this repository; nothing is downloaded.

This is research code, not investment advice.

## Main results

- Guaranteed bonds pay a median of 12.5 basis points more than unsecured corporate bonds with the same rating notch and tenor issued within 30 days (84 bonds, 95% interval 9.0 to 18.7).
- When one issuer sold bonds of the same tenor on the same day with guarantors of different ratings, the coupons were identical in 17 of 20 pairs.
- Whether issuer differences among unsecured bonds persist over time is inconclusive (19 to 26 issuers per test).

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

Each bond gets a national-scale rating: its own rating if it has one, otherwise the guarantor's rating (guaranteed bonds), the issuer's rating (senior unsecured bonds), or the issuer's rating lowered by one notch (subordinated bonds). This follows the published rule of the Taipei Exchange (TPEx). Each guaranteed bond is then compared with the average coupon of all unsecured corporate bonds of other issuers with the same notch, a tenor within half a year and a close issue date.

## Data

`data/issuance/` holds the TPEx issuance files of 29 December 2026 for corporate bonds ([data.gov.tw 11405](https://data.gov.tw/dataset/11405)) and bank debentures ([data.gov.tw 11404](https://data.gov.tw/dataset/11404)).

## Limitations

- Ratings are those of December 2026, not those at issuance.
- Matured bonds are not in the sample.
- The coupon is used as the issue yield, which assumes issuance at par.

## License

Code: MIT, see [LICENSE](LICENSE). The MIT license does not cover the data. The files in `data/issuance/` are published by the Taipei Exchange under the [Open Government Data License, version 1.0](https://data.gov.tw/license) (政府資料開放授權條款－第1版) and are redistributed unmodified with attribution.
