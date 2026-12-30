# Bank guarantees in the New Taiwan dollar bond market

Data and code for a comparison of coupons on bank-guaranteed and unsecured New Taiwan dollar corporate bonds with the same credit rating. The main script runs from the data in this repository; nothing is downloaded. The paper also uses daily fair yields from the TPEx website and annual accounts from the Market Observation Post System. Those files are not openly licensed: the code for them is here, the data are not.

This is research code, not investment advice.

## Main results

- Senior guaranteed bonds pay a median of 11.3 basis points more than unsecured corporate bonds with the same rating notch and tenor issued within 30 days (76 bonds, 95% interval 7.3 to 16.3). Regressions give 10 to 12 basis points.
- They pay about 22 basis points more than senior debentures of the same guaranteeing bank (regression with bank, tenor and month effects, standard error 2.9). Matched within 90 days, the median is 28.0 (22 bonds).
- When issue size and repayment type are also matched, the gap is 5.0 within 30 days (9 bonds, not significant) and 10.3 within 90 days (20 bonds, 95% interval 3.2 to 18.5).
- Without the five largest unsecured issuers as controls, the median is 5.0 within 30 days (21 bonds) and 16.0 within 90 days (47 bonds). The regression without them gives 11.1.
- 94 of the 136 guaranteed bonds are issued by construction companies. Against corporate bonds the regression gap is 13.2 for them and 5.4 (standard error 2.9) for other issuers, but the matched medians are 11.8 and 10.5, so the evidence on the industry is mixed. Against the debentures of the guarantor the gap is 22 for both.
- Unsecured corporate bonds also pay 7 (all debentures) to 11 (debentures of the guaranteeing banks) more than bank debentures of the same rating, so a third to a half of the gap to debentures is not specific to guaranteed bonds.
- The gap to corporate bonds is larger in 2026, but the same holds for senior bank debentures. It is not detectable for guarantors rated twA (10 bonds).
- The guarantee code in the open data files does not flag guaranteed bonds that are also subordinated. 26 such bonds are identified and analyzed separately.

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

Two further scripts need files that are not included. The header of each script lists them. Put them in `private/` (ignored by git) or in the folder named by `PRIVATE_DATA`:

```bash
python3 src/fair_check.py
```

```bash
python3 src/issuer_check.py
```

The first compares coupons with the official fair yields and tests a fixed add-on on later issues, the second adds the size, leverage and profitability of the issuer.

Run the tests:

```bash
python3 -m unittest discover -s tests
```

## Method

Each bond gets a national-scale rating: its own rating if it has one, otherwise the guarantor's rating (guaranteed bonds) or the issuer's rating (unsecured bonds), lowered by one notch if the bond is subordinated. This follows the published rule of the Taipei Exchange (TPEx). Each senior guaranteed bond is then compared with the average coupon of all unsecured corporate bonds of other issuers with the same notch, a tenor within half a year and a close issue date.

## Data

`data/issuance/` holds the TPEx issuance files of 29 December 2026 for corporate bonds ([data.gov.tw 11405](https://data.gov.tw/dataset/11405)) and bank debentures ([data.gov.tw 11404](https://data.gov.tw/dataset/11404)).

`data/seniority_corrections.csv` lists 35 bonds whose seniority is not visible in the code of the open files (26 guaranteed, 9 coded as unsecured). `data/seniority_check.csv` lists the other 136 guaranteed bonds, all titled as ordinary guaranteed bonds. Both files give the source, mostly the list of issue terms published by the Taiwan Depository & Clearing Corporation (TDCC). Seniority is taken from the title of the issue, not from the contracts.

`data/construction_issuers.csv` lists the 26 issuers of guaranteed bonds in the category building materials and construction (建材營造) of the official industry classification of the Taiwan Stock Exchange and the TPEx, checked in December 2026.

## Limitations

- Ratings are those of December 2026, not those at issuance.
- It was not verified that a claim under a guarantee and a senior debenture of the bank rank equally.
- Matured bonds are not in the sample.
- The coupon is used as the issue yield, which assumes issuance at par.

## License

Code: MIT, see [LICENSE](LICENSE). The MIT license does not cover the data. The files in `data/issuance/` are published by the Taipei Exchange under the [Open Government Data License, version 1.0](https://data.gov.tw/license) (政府資料開放授權條款－第1版) and are redistributed unmodified with attribution.
