# Data

## GoEmotions Dataset

**Source:** https://github.com/google-research/google-research/tree/master/goemotions

**Download:**
```bash
wget https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_1.csv
mv goemotions_1.csv goemotions.csv
```

**Expected Format:**
```
text,emotions,id
"I love this",joy,0
"This is frustrating",annoyance,1
```

**Note:** This file is gitignored due to size. Download locally to run scripts.