"""Загрузка фиксированных ревизий моделей. На сервер уходят только запросы файлов."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import time
import urllib.request

MODELS = {
    "e5": ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
    "ru": ("DiTy/cross-encoder-russian-msmarco", "9029bab08103ad171724b510d312befa5b476293"),
    "mm": (
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "1427fd652930e4ba29e8149678df786c240d8825",
    ),
}
ROOT = Path(__file__).resolve().parent / ".rank-cache"
HASHES = {
    "e5": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    "mm": "5daeca2481a76b5976a2bdc32f0a78532b6716da4f8cd3ff59460ef8d2f359b4",
    "ru": "bfc63666c65953f11502be8f26f633cc47f704c62360117cacb6ec181a4f9ebc",
}


def get_model(key):
    model, rev = MODELS[key]
    folder = ROOT / key
    folder.mkdir(exist_ok=True, parents=True)
    weights = folder / "model.safetensors"
    ready = False
    if weights.exists():
        with weights.open("rb") as f:
            ready = hashlib.file_digest(f, "sha256").hexdigest() == HASHES[key]
    required = [
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "vocab.txt" if key == "ru" else "sentencepiece.bpe.model",
    ]
    if ready and all((folder / f).is_file() for f in required):
        print("cached", key, flush=True)
        return
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{model}/revision/{rev}?blobs=true", timeout=60
    ) as f:
        info = json.load(f)
    files = {f["rfilename"]: f for f in info["siblings"]}
    for name in (
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "sentencepiece.bpe.model",
        "vocab.txt",
        "model.safetensors",
    ):
        if name not in files:
            continue
        path = folder / name
        tmp = path.with_suffix(".partial")
        meta = files[name]
        if path.exists() and path.stat().st_size == meta["size"] and (path != weights or ready):
            continue
        print(key, name, meta["size"], flush=True)
        for retry in range(7):
            try:
                url = f"https://huggingface.co/{model}/resolve/{rev}/{name}"
                start = (
                    tmp.stat().st_size if tmp.exists() and tmp.stat().st_size < meta["size"] else 0
                )
                req = urllib.request.Request(
                    url, headers={"Range": f"bytes={start}-"} if start else {}
                )
                with urllib.request.urlopen(req, timeout=100) as response:
                    with tmp.open("ab" if response.status == 206 and start else "wb") as stream:
                        shutil.copyfileobj(response, stream, 1024 * 256)
                if tmp.stat().st_size != meta["size"]:
                    raise ValueError(f"{tmp}: incomplete")
                if "lfs" in meta:
                    with tmp.open("rb") as f:
                        if hashlib.file_digest(f, "sha256").hexdigest() != meta["lfs"]["sha256"]:
                            raise ValueError(f"{tmp}: sha256")
                tmp.replace(path)
                break
            except Exception as e:
                print(key, e, flush=True)
                if retry == 6:
                    raise
                time.sleep(2**retry)
    print("ready", key, flush=True)


if __name__ == "__main__":
    import sys

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get_model, sys.argv[1:] or MODELS))
