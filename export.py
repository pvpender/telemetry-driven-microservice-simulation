import argparse
import csv
from pathlib import Path

COLUMNS = (
    "record_type", "logging_ts_ns", "operation", "session_id", "trace_id",
    "tin_ns", "tout_ns", "hostname", "eoi", "ess", "duration_ns",
)


def main():
    parser = argparse.ArgumentParser(description="Export all Kieker operation records without application-specific filtering")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delimiter", default=";")
    parser.add_argument("--record-type", default="$0")
    args = parser.parse_args()

    exported = 0
    skipped = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(newline="", encoding="utf-8") as source, args.output.open("w", newline="", encoding="utf-8") as target:
        reader = csv.reader(source, delimiter=args.delimiter)
        writer = csv.writer(target)
        writer.writerow(COLUMNS)
        for row in reader:
            if len(row) != 10 or row[0] != args.record_type:
                skipped += 1
                continue
            (_, logging_ts, operation, session_id, trace_id, tin, tout, hostname, eoi, ess) = row
            try:
                duration_ns = int(tout) - int(tin)
            except ValueError:
                skipped += 1
                continue
            writer.writerow((
                args.record_type, logging_ts, operation, session_id, trace_id,
                tin, tout, hostname, eoi, ess, duration_ns,
            ))
            exported += 1

    print(f"Exported {exported} records to {args.output}; skipped {skipped}")


if __name__ == "__main__":
    main()
