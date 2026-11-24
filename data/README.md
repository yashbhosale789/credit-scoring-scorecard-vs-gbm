# Data: credit-scoring-scorecard-vs-gbm

Data is never committed. Run commands from the repo root.

Main path: Give Me Some Credit (Kaggle, about 150,000 rows). Accept the competition rules first:
https://www.kaggle.com/competitions/GiveMeSomeCredit

```
pip install kaggle        # once, then add your API token from kaggle.com/settings
kaggle competitions download -c GiveMeSomeCredit -p data
```

Unzip into `data/`. Use the labelled training file (`cs-training.csv`, check the name). Target:
`SeriousDlqin2yrs`. LendingClub is a stretch; no source has been checked for it.
