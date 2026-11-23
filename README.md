Run this from the repository root after `pip install -r code/requirements.txt`.

Place the competition files at data/train.csv, data/test.csv, and data/sample_submission.csv.

```bash
python code/reproduce_submission.py --train data/train.csv --test data/test.csv --sample data/sample_submission.csv --out run/submission.csv
```
