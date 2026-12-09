import glob
import json
import pandas as pd

files = sorted(glob.glob("VisDoM/**/*", recursive=True))
data_files = [f for f in files if f.endswith(('.json', '.jsonl', '.csv', '.parquet', '.tsv'))]

print("=== DATA FILES IN VisDoM ===")
for f in data_files:
    print(" -", f)

for f in data_files[:5]:
    print(f"\n=== INSPECTING: {f} ===")
    if f.endswith('.csv'):
        df = pd.read_csv(f)
        print("Columns:", df.columns.tolist())
        print("Shape:", df.shape)
        print("Row 0:", df.iloc[0].to_dict())
    elif f.endswith('.json'):
        with open(f, 'r', encoding='utf-8') as fp:
            data = json.load(fp)
        print("Type:", type(data), "Length:", len(data))
        first_item = data[0] if isinstance(data, list) else next(iter(data.values()))
        print("Sample:", first_item)