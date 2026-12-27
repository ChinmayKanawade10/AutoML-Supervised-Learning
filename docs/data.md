# Data

Nine tables from Kaggle. They cover numbers, two classes and several classes as target. The files are in [`data/`](../data). They keep their own licences, the MIT licence of this repo covers the code only.

I did not write down the Kaggle pages at the time. The sources below were looked up afterwards by comparing size and content.

| File | Rows, columns | Target | Original source | Licence stated there |
|---|---|---|---|---|
| `powerplant_energy_data.csv` | 9568, 5 | `energy_output`, a number | [Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294), Tüfekci and Kaya, UCI | CC BY 4.0 |
| `kidney_disease.csv` | 400, 26 | `classification`, 2 classes | [Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336), Rubini, Soundarapandian and Eswaran, UCI | CC BY 4.0 |
| `wine_quality_data.csv` | 1143, 12 | `quality`, 6 classes | Part of [Wine Quality](https://archive.ics.uci.edu/dataset/186), Cortez and others, UCI | CC BY 4.0 |
| `breast_cancer_data.csv` | 569, 6 | `diagnosis`, 2 classes, 0 is malignant | Breast Cancer Wisconsin (Diagnostic), the first five features. All rows equal the copy in scikit-learn | not checked |
| `stroke_data.csv` | 5110, 12 | `stroke`, 2 classes | [Stroke Prediction](https://www.kaggle.com/fedesoriano/stroke-prediction-dataset), Kaggle | not checked |
| `Zboson_decay_data.csv` | 20000, 12 | `class`, 2 classes | Probably the electron and muon selections of [CERN Open Data 545](https://opendata.cern.ch/record/545) | CC0 |
| `manufacturing_quality_data.csv` | 3957, 6 | `Quality Rating`, a number | Kaggle, page not found | unknown |
| `ph_data.csv` | 653, 4 | `label`, pH 0 to 14 | Kaggle, page not found | unknown |
| `audiA1_price_data.csv` | 471, 16 | `Price(£)`, a number | Kaggle, page not found. The links in it lead to autotrader.co.uk | unknown |

## Split

Every run keeps 20% of the rows aside at random, for classes with the same share of each class. The results use five such splits, with the seeds 0 to 4. Repeated rows are removed before the split, so that no row is in both parts.

## Known problems

- **Audi:** `PPY`, `MileageRank`, `PriceRank`, `PPYRank` and `Score` look like they were computed from the finished listings. `PriceRank` alone nearly gives the price. They are left out of the results.
- **Z boson:** `Run`, `Event` and the unnamed row number say when a collision was recorded, and that separates the classes better than the measured particles do. They are left out of the results.
- **Stroke:** 249 of 5110 people had a stroke. Accuracy says almost nothing here.
- **Manufacturing:** A [paper](https://www.informatica.si/index.php/informatica/article/view/9322/6541) that uses data of this size with these columns calls it simulated. That would explain why the score is nearly perfect.
- **pH and wine:** 206 of 653 and 125 of 1143 rows are repeated and are removed.
- **Kidney:** 1009 of 10400 cells are empty.
- **Breast cancer:** Kept as `thyroid_cancer_data.csv` in earlier versions. That name was wrong.
