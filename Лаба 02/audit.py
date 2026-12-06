import argparse
import hashlib
import io
import json
import re
from zipfile import ZipFile
from collections import Counter
from pathlib import Path

from PIL import Image

from dataset import load_dataset


def audit_kaggle(path):
    names = re.compile(r"(cat|dog)\.\d+\.jpe?g", re.IGNORECASE)
    files, valid, sizes, signatures = Counter(), Counter(), Counter(), {}
    invalid, duplicates = [], []
    with ZipFile(path) as archive:
        for member in archive.infolist():
            match = names.fullmatch(Path(member.filename).name)
            if not match:
                continue
            label = match.group(1).lower()
            files[label] += 1
            try:
                data = archive.read(member)
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    sizes[f"{image.width}×{image.height}"] += 1
            except (OSError, ValueError) as error:
                invalid.append({"file": member.filename, "error": str(error)})
                continue
            valid[label] += 1
            digest = hashlib.sha256(data).hexdigest()
            if digest in signatures:
                original, original_label = signatures[digest]
                duplicates.append({"first": original, "second": member.filename,
                                   "conflicting_labels": original_label != label})
            else:
                signatures[digest] = member.filename, label
    if not files:
        raise ValueError("Expected labeled cat.N.jpg and dog.N.jpg files in Kaggle train.zip")
    return {"expected_classes": ["cat", "dog"],
            "files_per_class": {label: files[label] for label in ("cat", "dog")},
            "valid_per_class": {label: valid[label] for label in ("cat", "dog")},
            "missing_classes": [label for label in ("cat", "dog") if not valid[label]],
            "sizes": sizes, "invalid_files": invalid, "exact_file_duplicates": duplicates}


def scan(root):
    counts, shapes, digests, splits = Counter(), Counter(), {}, {}
    errors, duplicates, expected = [], [], set()
    directories = [path for path in root.iterdir() if path.is_dir()]
    has_splits = any(path.name.lower() in {"train", "validation", "val", "test"}
                     for path in directories)
    groups = directories if has_splits else [root]
    for group in sorted(groups):
        split = group.name if has_splits else "all"
        splits[split] = Counter()
        for folder in sorted(path for path in group.iterdir() if path.is_dir()):
            expected.add(folder.name)
            for path in sorted(item for item in folder.rglob("*") if item.is_file()):
                relative = path.relative_to(root).as_posix()
                try:
                    with Image.open(path) as image:
                        image.load()
                        shapes[f"{image.width}×{image.height}"] += 1
                except (OSError, ValueError) as error:
                    errors.append({"file": relative, "error": str(error)})
                    continue
                counts[folder.name] += 1
                splits[split][folder.name] += 1
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                original = digests.setdefault(digest, (relative, split, folder.name))
                if original[0] != relative:
                    duplicates.append({"first": original[0], "second": relative,
                                       "across_splits": original[1] != split,
                                       "conflicting_labels": original[2] != folder.name})
    return {"valid_per_class": {name: counts[name] for name in sorted(expected)},
            "splits": splits, "sizes": shapes, "invalid_files": errors,
            "exact_file_duplicates": duplicates}


def audit_cifar10():
    data, class_names = load_dataset()
    seen = {}
    result = {"splits": {}, "duplicate_pairs": []}
    for name, (images, labels) in zip(("train", "test"), data):
        result["splits"][name] = dict(zip(class_names, [0] * len(class_names)))
        for index, (image, label) in enumerate(zip(images, labels.reshape(-1))):
            result["splits"][name][class_names[label]] += 1
            key = hashlib.sha256(image.tobytes()).hexdigest()
            first = seen.setdefault(key, (name, index, int(label)))
            if first[:2] != (name, index):
                result["duplicate_pairs"].append({
                    "first": first[:2], "second": (name, index),
                    "across_splits": first[0] != name, "conflicting_labels": first[2] != int(label),
                })
    result["image_shape"] = list(data[0][0].shape[1:])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--folder", type=Path)
    source.add_argument("--kaggle-zip", type=Path, metavar="TRAIN_ZIP")
    parser.add_argument("--output", type=Path, default=Path("audit.json"))
    args = parser.parse_args()
    if args.kaggle_zip:
        result = audit_kaggle(args.kaggle_zip)
    elif args.folder:
        result = scan(args.folder)
    else:
        result = audit_cifar10()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
