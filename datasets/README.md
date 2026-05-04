# Downloaded Datasets

This directory contains datasets for the research project. Data files are NOT
committed to git due to size. Follow the download instructions below.

## Dataset 1: AG News

### Overview
- **Source**: HuggingFace `ag_news`
- **Size**: 120,000 train / 7,600 test
- **Format**: HuggingFace Dataset (Arrow)
- **Task**: 4-class topic classification
- **Labels**: World (0), Sports (1), Business (2), Sci/Tech (3)
- **License**: See dataset card on HuggingFace

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("ag_news")
dataset.save_to_disk("datasets/ag_news")
```

### Loading the Dataset
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/ag_news")
train = dataset['train']
test = dataset['test']
```

### Drift Simulation (from DriftLens paper)
- **Use Case 1**: Train on World, Business, Sport. Drift = Sci/Tech class.
  - Historical: 59,480 train; 5,700 test
  - Data stream: 30,520 no-drift; 31,900 drifted (Sci/Tech)
- **Our extension**: Subtopic reweighting within classes (centroid-preserving drift)

### Sample Data
See `ag_news/samples/sample.json`

---

## Dataset 2: 20 Newsgroups

### Overview
- **Source**: scikit-learn `fetch_20newsgroups` (headers/footers/quotes removed)
- **Size**: 11,314 train / 7,532 test
- **Format**: JSON (one file per split)
- **Task**: 20-class newsgroup topic classification
- **Labels**: 20 newsgroups organized into ~6 macro-categories:
  - Technology: comp.graphics, comp.os.ms-windows.misc, comp.sys.ibm.pc.hardware, comp.sys.mac.hardware, comp.windows.x
  - Sale-Ads: misc.forsale
  - Recreation: rec.autos, rec.motorcycles, rec.sport.baseball, rec.sport.hockey
  - Science: sci.crypt, sci.electronics, sci.med, sci.space
  - Politics: talk.politics.guns, talk.politics.mideast, talk.politics.misc
  - Religion: alt.atheism, soc.religion.christian, talk.religion.misc
- **License**: Public domain

### Download Instructions

**Using scikit-learn:**
```python
from sklearn.datasets import fetch_20newsgroups
import json

for split in ['train', 'test']:
    data = fetch_20newsgroups(subset=split, remove=('headers', 'footers', 'quotes'))
    records = [{"text": data.data[i], "label": int(data.target[i]),
                "label_name": data.target_names[data.target[i]]}
               for i in range(len(data.data))]
    with open(f"datasets/20newsgroups/{split}.json", "w") as f:
        json.dump(records, f)
```

**Using HuggingFace (alternative):**
```python
from datasets import load_dataset
dataset = load_dataset("SetFit/20_newsgroups")
```

### Loading the Dataset
```python
import json
with open("datasets/20newsgroups/train.json") as f:
    train_data = json.load(f)
# Each record: {"text": "...", "label": int, "label_name": "comp.graphics"}
```

### Drift Simulation (from DriftLens paper)
- **Use Case 2**: Train on 5 macro-labels (Technology, Sale-Ads, Politics, Religion, Science). Drift = Recreation macro-label.
  - Historical: 5,080 train; 3,387 test
  - Data stream: 5,560 no-drift; 3,655 drifted
- **Use Case 3** (subtle): Train on 6 labels (5 macro + partial Recreation: baseball+hockey). Drift = rest of Recreation (motorcycles+autos).
  - Historical: 5,744 train; 3,829 test
  - Data stream: 6,304 no-drift; 1,805 drifted
- **Our extension**: Subtopic reweighting within macro-categories (centroid-preserving)

### Sample Data
See `20newsgroups/samples/sample.json`

---

## Notes

- Both datasets are well-established benchmarks used by DriftLens (Greco et al. 2024) and Khaki et al. (2023)
- The hierarchical structure of 20 Newsgroups is particularly useful for testing subtle, centroid-preserving drifts
- AG News provides a cleaner, larger-scale dataset for baseline validation
