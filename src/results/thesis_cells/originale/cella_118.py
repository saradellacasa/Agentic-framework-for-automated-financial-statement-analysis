# Existing human-reviewed 30-query dataset: load from the TESI Drive folder,
# or upload it manually if not stored there. No labels are generated here.
import os, json, pandas as pd
from google.colab import files
from io import BytesIO
review_path = "/content/drive/MyDrive/TESI/retrieval_validation_30_reviewed.csv"
if os.path.isfile(review_path):
    reviewed = pd.read_csv(review_path, encoding="utf-8-sig")
else:
    print("Upload retrieval_validation_30_reviewed.csv (30 human-reviewed queries).")
    uploaded_reviewed = files.upload()
    if not uploaded_reviewed:
        raise FileNotFoundError("Human-reviewed validation CSV is required.")
    reviewed = pd.read_csv(BytesIO(next(iter(uploaded_reviewed.values()))), encoding="utf-8-sig")

def _parse_year_list(x):
    return json.loads(x) if isinstance(x, str) else list(x)
def _parse_year_pages(x):
    d = json.loads(x) if isinstance(x, str) else x
    return {int(year): [int(page) for page in pages] for year, pages in d.items()}
reviewed["target_years"] = reviewed["target_years"].map(_parse_year_list)
reviewed["relevant_pages"] = reviewed["relevant_pages"].map(_parse_year_pages)
assert len(reviewed) == 30, "Expected 30 human-reviewed validation queries"
print("Reviewed validation cases:", len(reviewed))
display(reviewed.head())