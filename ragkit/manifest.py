# ragkit/manifest.py
import os, hashlib, json

def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def build_manifest(data_dir: str) -> dict:
    items = []
    for fn in sorted(os.listdir(data_dir)):
        if fn.lower().endswith((".pdf", ".pptx", ".xlsx")):
            p = os.path.join(data_dir, fn)
            try:
                items.append({"file": fn, "sha256": _sha256(p)})
            except Exception:
                pass
    return {"items": items}

def read_manifest(index_dir: str) -> dict | None:
    p = os.path.join(index_dir, "manifest.json")
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def save_manifest(index_dir: str, manifest: dict) -> None:
    os.makedirs(index_dir, exist_ok=True)
    with open(os.path.join(index_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

def manifests_equal(a: dict | None, b: dict | None) -> bool:
    try:
        return bool(a) and bool(b) and a["items"] == b["items"]
    except Exception:
        return False
