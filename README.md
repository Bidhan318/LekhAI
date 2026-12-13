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

2. Collect clean (`label == 1`) sentences:
```powershell
python prepare_data.py collect --target 20000
```

3. Build `train.parquet`, `val.parquet`, `test.parquet` with spelling errors injected into `label == 0`:
```powershell
python prepare_data.py build
```
