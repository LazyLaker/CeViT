# Read the public PAPILA files, derive bilateral vCDR and generate patient-level cross-validation folds.
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from PIL import Image


def vcdr(image):
    folder = image.parent.parent / "ExpertsSegmentations/Contours"
    with Image.open(image) as im:
        (width, height) = im.size
    ratios = []
    for expert in (1, 2):
        spans = {}
        for structure in ("cup", "disc"):
            path = folder / f"{image.stem}_{structure}_exp{expert}.txt"
            points = np.loadtxt(path)
            if (
                points.ndim != 2
                or points.shape[1] != 2
                or len(points) < 3
                or (not np.isfinite(points).all())
                or (points < 0).any()
                or (points > [width, height]).any()
            ):
                raise ValueError(f"Invalid contour {path}")
            spans[structure] = float(np.ptp(points[:, 1]))
        if not 0 < spans["cup"] < spans["disc"]:
            raise ValueError(f"Invalid vertical spans for {image.name}")
        ratios.append(spans["cup"] / spans["disc"])
    return float(np.mean(ratios))


def prepare(data):
    tables = []
    for side in ["os", "od"]:
        df = pd.read_excel(data / "ClinicalData" / f"patient_data_{side}.xlsx", header=None).iloc[
            3:
        ]
        tables.append(
            {int(str(row.iloc[0]).strip("#")): int(row.iloc[3]) for (_, row) in df.iterrows()}
        )
    if tables[0].keys() != tables[1].keys():
        raise ValueError("Unpaired clinical records")
    cohort = []
    suspects = 0
    for pid in sorted(tables[0]):
        labels = [t[pid] for t in tables]
        if labels == [2, 2]:
            suspects += 1
            continue
        if not set(labels) <= {0, 1}:
            raise ValueError("Unexpected diagnosis")
        eyes = [Path("FundusImages") / f"RET{pid:03d}{side}.jpg" for side in ("OS", "OD")]
        cohort.append(
            dict(
                patient_id=f"PAPILA_{pid:03d}",
                left=eyes[0].as_posix(),
                right=eyes[1].as_posix(),
                glaucoma=labels,
                vcdr=[vcdr(data / e) for e in eyes],
            )
        )
    if len(cohort) != 210 or suspects != 34:
        raise ValueError("Unexpected cohort size")
    seeds = list(range(0, 420, 42))
    y = np.array([x["glaucoma"] for x in cohort])
    splits = {}
    for seed in seeds:
        folds = []
        for tr, te in MultilabelStratifiedKFold(5, shuffle=True, random_state=seed).split(
            np.zeros(len(cohort)), y
        ):
            folds.append(dict(train=sorted(tr.tolist()), test=sorted(te.tolist())))
        assert sorted((i for f in folds for i in f["test"])) == list(range(len(cohort)))
        splits[str(seed)] = folds
    return dict(cohort=cohort, seeds=seeds, splits=splits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/papila"))
    args = parser.parse_args()
    result = prepare(args.data)
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("Different manifest already exists. Choose a new output folder.")
    path.write_text(json.dumps(result, indent=2))
    print(len(result["cohort"]), "patients,", len(result["seeds"]) * 5, "folds")


if __name__ == "__main__":
    main()
