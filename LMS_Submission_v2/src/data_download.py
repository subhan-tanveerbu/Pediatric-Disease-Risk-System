"""Download the official English DDXPlus release from Figshare.

The dataset is large. Downloading is an explicit user action; this script does
not silently fetch hundreds of MB during installation.
"""
from pathlib import Path
import requests

ARTICLE_ID = "22687585"  # English DDXPlus Figshare article linked by the official site
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"

def download_ddxplus(output_dir="data/raw"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    response = requests.get(API_URL, timeout=60)
    response.raise_for_status()
    article = response.json()
    wanted = {
        "release_evidences.json", "release_conditions.json",
        "release_train_patients.zip", "release_validate_patients.zip",
        "release_test_patients.zip",
    }
    found = {f["name"]: f for f in article.get("files", [])}
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(
            f"Figshare article did not expose expected files: {sorted(missing)}. "
            "Check the official DDXPlus page for the current English release."
        )
    for name in sorted(wanted):
        target = out / name
        if target.exists() and target.stat().st_size > 0:
            print(f"Already present: {target}")
            continue
        info = found[name]
        print(f"Downloading {name} ({info.get('size', 0):,} bytes)...")
        with requests.get(info["download_url"], stream=True, timeout=(30, 300)) as r:
            r.raise_for_status()
            with target.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print(f"Saved: {target}")
    print("Download complete. Review the DDXPlus CC-BY terms and cite the dataset paper.")
    return out

if __name__ == "__main__":
    download_ddxplus()
