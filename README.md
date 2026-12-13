# LekhAI

Nepali spelling and grammar error detection/correction data pipeline.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

1. Check the Hugging Face dataset schema:
```powershell
python prepare_data.py inspect
```

2. Collect clean sentences (`label == 0` in Sumit Aryal's dataset = no error):
```powershell
python prepare_data.py collect --target 20000
```

3. Build `train.parquet`, `val.parquet`, `test.parquet` (`1` = clean/true, `0` = spelling error/false):
```powershell
python prepare_data.py build
```
