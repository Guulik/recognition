import argparse
import json
from pathlib import Path


def normalize_google(response):
    item, = response["responses"]
    if "error" in item:
        raise ValueError(item["error"].get("message", "Cloud Vision error"))
    return [{"label": label["description"], "score": label["score"]}
            for label in item.get("labelAnnotations", [])]


def normalize_aws(response):
    return [{"label": label["Name"], "score": label["Confidence"] / 100}
            for label in response["Labels"]]


def sets_for(provider_labels, threshold):
    return {item["label"].strip().casefold() for item in provider_labels
            if item["score"] >= threshold}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("google", type=Path)
    parser.add_argument("aws", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    google = normalize_google(json.loads(args.google.read_text(encoding="utf-8")))
    aws = normalize_aws(json.loads(args.aws.read_text(encoding="utf-8")))
    google_tags, aws_tags = (sets_for(labels, args.threshold) for labels in (google, aws))
    print(json.dumps({
        "google": google, "aws": aws,
        "shared_label_strings": sorted(google_tags & aws_tags),
        "google_only": sorted(google_tags - aws_tags), "aws_only": sorted(aws_tags - google_tags),
    }, ensure_ascii=False, indent=2))
