#!/usr/bin/env python3
import json
import argparse

def validate_spans(dataset):
    all_good = True
    error_count = 0

    for item in dataset:
        paragraph = item["paragraph"]
        pid = item["id"]

        for comp in item.get("components", []):
            start, end, span_type = comp["start"], comp["end"], comp["type"]
            expected_span = comp["span"].strip()
            actual_span = paragraph[start:end].strip()

            if expected_span != actual_span:
                all_good = False
                error_count += 1
                print(f"\n❌ Mismatch in {pid} ({span_type}):")
                print(f"  Start: {start}, End: {end}")
                print(f"  Expected span: \"{expected_span}\"")
                print(f"  Actual span:   \"{actual_span}\"")

    if all_good:
        print("\n✅ All spans match perfectly!")
    else:
        print(f"\n⚠️ Found {error_count} mismatches in total.")


def main():
    parser = argparse.ArgumentParser(description="Validate span indices in dataset JSON file.")
    parser.add_argument("json_path", help="Path to the JSON dataset file")
    args = parser.parse_args()

    with open(args.json_path, "r", encoding="utf-8") as f:
        data = json.load(f)


    if isinstance(data, dict):
        for split_name, split_data in data.items():
            print(f"\n--- Checking split: {split_name} ---")
            validate_spans(split_data)
    elif isinstance(data, list):
        validate_spans(data)
    else:
        print("❌ Invalid dataset format. Expected list or dict.")


if __name__ == "__main__":
    main()
