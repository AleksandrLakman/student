import pandas as pd
from pathlib import Path

labels = ["доставка", "возврат", "оплата", "спам", "другое"]
rows = []
for l in labels:
    for i in range(100):
        rows.append({"text": f"Тестовый текст про {l} номер {i}", "label": l})

df = pd.DataFrame(rows).sample(frac=1, random_state=42)
Path("data/raw").mkdir(parents=True, exist_ok=True)
df.to_csv("data/raw/dataset.csv", index=False)
print("Датасет создан:", df.shape)
