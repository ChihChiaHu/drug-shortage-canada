# Data

## data/raw (not in git; download yourself)
| File | Where to get it |
|---|---|
| shortages_all.csv | Run `python run_all.py --pull` (needs a free account on healthproductshortages.ca; set HPS_EMAIL and HPS_PASSWORD, or type them when asked) |
| dpd/ | Health Canada Drug Product Database extract: download allfiles.zip, allfiles_ia.zip, allfiles_ap.zip and allfiles_dr.zip from https://www.canada.ca/en/health-canada/services/drugs-health-products/drug-products/drug-product-database/what-data-extract-drug-product-database.html and unzip all of them into one folder named dpd |
| formulary-coverage-data-tool-data-table-en.xlsx | CIHI Pharmaceutical Data Tool, formulary coverage data table: https://www.cihi.ca/en/pharmaceutical-data-tool |

## data/processed (in git)
| File | What it is |
|---|---|
| shortages_clean.csv | 23,758 cleaned shortage reports with point-in-time features (pipeline step 3) |
| model_data.csv | Modelling table shared by RQ1, RQ2 and RQ3 (pipeline step 4) |
| shortage_rate_by_atc.csv | Products with a shortage by ATC level 1 |
| annotation_annotator_1.xlsx, annotation_annotator_2.xlsx | Independent labels of 100 "Other" comments (Zijuan, Ruhanshi) |
| rq4_adjudication.xlsx, rq4_consensus.xlsx | Decisions on the 20 disagreements and the final labels |
