"""Сборка, сравнение и проверка полного ответа и его компактной версии."""

import argparse
import base64
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import pandas as pd

from pack_submission import HEADER, CUTOFF, INDEX_DTYPES, index_format, test_fingerprint
from prepare_v3 import CACHE, ROOT, KEYS
from train_v3 import split_data


def blend(groups, cutoff, weights):
    output = np.zeros(len(groups.keys), dtype="float64")
    for tags, weight in weights.items():
        # Сначала равные веса внутри семейства моделей. Затем устраняем
        # различия в масштабе между семействами в каждой отдельной выдаче.
        family = []
        for tag in tags:
            scores = np.load(CACHE / f"{tag}_{cutoff}.npy")
            if scores.shape != output.shape or not np.isfinite(scores).all():
                raise ValueError(f"{tag}: неверный размер или бесконечные оценки")
            family.append(groups.norm(scores))
        output += weight * groups.norm(np.mean(family, axis=0))
    return output / sum(weights.values())


def validate(cutoff, weights):
    _, va, _, _ = split_data(cutoff)
    scores = blend(va, cutoff, weights)
    return va.report("NDCG@10", scores)


def verify(csv, packed):
    # Сравниваем со всеми парами из sample. При упаковке ещё раз сравниваем с test.
    sample = pd.read_csv(
        ROOT / "sample_submission.csv", usecols=KEYS, dtype=str, keep_default_na=False
    )
    answer = pd.read_csv(
        csv, dtype=dict.fromkeys(KEYS, str), float_precision="round_trip", keep_default_na=False
    )
    if (
        list(answer) != KEYS + ["score"]
        or not answer[KEYS].equals(sample)
        or sample.duplicated().any()
    ):
        raise ValueError("Нарушен состав или порядок пар из шаблона")
    if not np.isfinite(answer.score.to_numpy(float)).all():
        raise ValueError("Ошибка в score")
    header, test_id, encoded = packed.read_text(encoding="ascii").splitlines()
    sorted_rows = answer.sort_values(KEYS).reset_index(drop=True)
    if header != HEADER or test_id != test_fingerprint(sorted_rows):
        raise ValueError("Неверный заголовок или контрольная сумма идентификаторов")
    counts = sorted_rows.groupby("search_id", sort=False).size().to_numpy()
    dtype = INDEX_DTYPES[index_format(counts.max())]
    indices = np.frombuffer(zlib.decompress(base64.b64decode(encoded, validate=True)), dtype=dtype)
    # Строки уже отсортированы по item_id, поэтому стабильный argsort
    # воспроизводит правило при равенстве оценок независимо от кода упаковщика.
    values = sorted_rows.score.to_numpy()
    chunks = np.split(values, counts.cumsum()[:-1])
    expected = np.concatenate([np.argsort(-c, kind="stable")[:CUTOFF] for c in chunks])
    if not np.array_equal(indices, expected):
        raise ValueError("При распаковке обнаружено изменение порядка")
    print(
        "Verified",
        len(answer),
        "pairs",
        len(counts),
        "searches",
        len(indices),
        "positions",
        packed.stat().st_size,
        "bytes",
        hashlib.sha256(packed.read_bytes()).hexdigest(),
    )


def submit(weights):
    _, test, _, _ = split_data(5)
    scores = blend(test, 5, weights)
    template = pd.read_csv(
        ROOT / "sample_submission.csv", usecols=KEYS, dtype=str, keep_default_na=False
    )
    answer = template.merge(
        test.keys[KEYS].assign(score=scores), on=KEYS, how="left", validate="one_to_one"
    )
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        csv = Path(folder) / "submission-v3.csv"
        packed = Path(folder) / "submission-v3-top10.txt"
        answer.to_csv(csv, index=False, float_format="%.12g")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "pack_submission.py"),
                str(csv),
                "--candidates",
                str(ROOT / "test.csv.gz"),
                "--output",
                str(packed),
            ],
            check=True,
        )
        verify(csv, packed)
        csv.replace(ROOT / csv.name)
        packed.replace(ROOT / packed.name)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--verify", action="store_true")
    arg.add_argument("--validate", action="store_true")
    args = arg.parse_args()
    if args.verify:
        verify(ROOT / "submission-v3.csv", ROOT / "submission-v3-top10.txt")
    else:
        from recipe_v3 import WEIGHTS

        if args.validate:
            results = pd.concat([validate(i, WEIGHTS) for i in [3, 2]])
            print(f"NDCG@10 по {len(results)} выдачам: {results.mean():.8f}")
        else:
            submit(WEIGHTS)
