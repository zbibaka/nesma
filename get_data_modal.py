"""Download Yaqin's 10 public training datasets from Hugging Face straight into the Modal volume "yaqin-data".

    python -m modal run --detach build/get_data_modal.py            # download, then check (safe to rerun: resumes)
    python -m modal run build/get_data_modal.py --check-only        # only check what is there

Layout: /data/<name>/<files as in the HF repo>. Revisions are pinned, so a rerun gets the same bytes.
JEDDA and the user's own recordings are test data: they must never be put in this volume.
"""
import json

import modal

SETS = {  # name: (repo, revision, files to take, licence)
    "darija_asr": ("abnajlae/darija-asr-corpus", "08c83e65031030af2fe90d5ccf608b117b131c8e", None, "doda MIT, dvoice CC BY 4.0, wiki CC BY-SA 4.0"),
    "scam_single": ("BothBosu/single-agent-scam-conversations", "1debe2743472927cd4ed3bf39e8b0d8234bd5e3f", None, "Apache-2.0"),
    "scam_multi": ("BothBosu/multi-agent-scam-conversation", "709db2b6c37f424c3070f29138abb33971e21ab9", None, "Apache-2.0"),
    "scam_phone": ("shakeleoatmeal/phone-scam-detection-synthetic", "27a1f6d0cf21dda995130d221383900b060dbcc9", None, "MIT"),
    "scam_arabic": ("arabic-safe-messages/arabic-scam-messages", "c269d985f4dea3987d293891cb7291796ce268de", None, "CC BY 4.0"),
    "telecom": ("mballouch/jev-darija-telecom", "2d5de707e8a902b371f5925224f255984c3b34bc", None, "CC BY 4.0"),
    # main holds only a loader script; HF's converted copy has the Arabic part as parquet
    "massive_ar": ("AmazonScience/massive", "ed58ac423a2f4121720918bf5301577edce4ffd3", "ar-SA/*", "CC BY 4.0"),
    "realestate_dz": ("81melody/algerian-realestate-intent", "2d41027f589317b85cf091e01e80c5aa15b7ff15", None, "Apache-2.0"),
    "shop_ar": ("LoayALtyyar/arabic-customer-intent", "92d40b23c91f7504998caf628c7f7b95cc209371", None, "CC BY 4.0"),
    "darija_instruct": ("Lyte/Moroccan-Darija-Instruct-573K", "55637bac7653e56bade40332b37d7398dbc15e5d", "data/*", "CC BY 4.0"),
}
GATED = {"darija_instruct"}  # terms accepted by the owner on the dataset page; needs `hf auth login` on this machine

vol = modal.Volume.from_name("yaqin-data", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.2", "pandas", "pyarrow")
app = modal.App("yaqin-data", image=image, volumes={"/data": vol})


@app.function(timeout=3 * 3600, cpu=2)
def download(name: str) -> str:
    import time

    from huggingface_hub import snapshot_download
    repo, rev, pat, _ = SETS[name]
    for attempt in range(30):  # HF limits anonymous requests per 5 minutes; files already here are skipped
        try:
            snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=pat, local_dir=f"/data/{name}", max_workers=16)
            break
        except Exception as e:  # noqa: BLE001 - any network error: wait, then resume
            if attempt == 29:
                raise
            print(f"{name}: {type(e).__name__}: {str(e)[:150]}; resuming in 60 s", flush=True)
            time.sleep(60)
        finally:
            vol.commit()
    return name


@app.function(timeout=1800)
def fetch(name: str, files: dict[str, tuple[str, str]]) -> str:
    """files: {path: (short-lived link, sha256)}. The Hugging Face token itself never leaves this machine."""
    import hashlib
    import urllib.request
    from pathlib import Path
    for path, (url, sha) in files.items():
        dst = Path("/data") / name / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(url, timeout=600).read()
        assert hashlib.sha256(data).hexdigest() == sha, f"{path}: wrong checksum"
        dst.write_bytes(data)
    vol.commit()
    return name


def links(name: str) -> dict[str, tuple[str, str]]:
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
    repo, rev, pat, _ = SETS[name]
    tree = HfApi().list_repo_tree(repo, repo_type="dataset", revision=rev, recursive=True)
    return {f.path: (get_hf_file_metadata(hf_hub_url(repo, f.path, repo_type="dataset", revision=rev)).location, f.lfs.sha256)
            for f in tree if getattr(f, "lfs", None) and f.path.startswith(pat.rstrip("*"))}


@app.function(timeout=1800, cpu=2)
def check(name: str) -> dict:
    """Every file present with the size HF lists, and every table readable."""
    from pathlib import Path

    import pandas as pd
    from huggingface_hub import HfApi
    repo, rev, pat, licence = SETS[name]
    root = Path("/data") / name
    want = {f.path: f.size for f in HfApi().list_repo_tree(repo, repo_type="dataset", revision=rev, recursive=True)
            if hasattr(f, "size") and (not pat or f.path.startswith(pat.rstrip("*")))}
    have = {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file() and ".cache" not in p.parts}
    bad = [f for f, size in want.items() if have.get(f) != size]
    read = {".csv": pd.read_csv, ".parquet": pd.read_parquet, ".jsonl": lambda p: pd.read_json(p, lines=True), ".json": lambda p: pd.DataFrame(json.loads(p.read_text("utf-8")))}
    tables = {}
    for f in sorted(have):
        p = root / f
        if p.suffix in read and "taxonomy" not in f:
            d = read[p.suffix](p)
            tables[f] = {"rows": len(d), "columns": list(map(str, d.columns)), "first": str(d.iloc[0].to_dict())[:400]}
    return {"name": name, "repo": repo, "revision": rev, "licence": licence, "files": len(want), "mb": round(sum(want.values()) / 1e6, 1),
            "missing_or_wrong_size": len(bad), "examples": bad[:3], "tables": tables}


@app.function()
def save_sources(rows: list[dict]):
    with open("/data/SOURCES.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    vol.commit()


@app.local_entrypoint()
def main(check_only: bool = False, only: str = ""):
    names = only.split(",") if only else list(SETS)
    if not check_only:
        for n in download.map([n for n in names if n not in GATED], order_outputs=False):
            print("downloaded", n, flush=True)
        for n in GATED.intersection(names):
            print("downloaded", fetch.remote(n, links(n)), flush=True)
    rows = list(check.map(names))
    if names == list(SETS):
        save_sources.remote(rows)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False, indent=1))
    assert not any(r["missing_or_wrong_size"] for r in rows), "some files are missing: run again"
    print("ALL OK")
