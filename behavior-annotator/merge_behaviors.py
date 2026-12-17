#!/usr/bin/env python3
"""
Replace or add selected behaviors in existing annotation CSVs.

Score only the new or revised behaviors in a second pass, writing to a
separate folder (same video or session folder, so the session_id matches):
    python manual_vid_annotator.py SESSION_FOLDER new_behaviors.json --out ./rescored

List the behaviors to take from that pass in a JSON file:
    {"append_behaviors": ["tail_rattle", "pup_sniff"]}

For each listed behavior, rows already in the original CSV are replaced by the
new ones; behaviors not yet present are added. Unlisted behaviors are left as
they are. Originals are not modified: merged copies go to a new folder that
mirrors the original folder layout. Files are matched by session_id.

If a listed behavior has no rows in the new pass, the original rows are kept
unless --allow-empty-overwrite is given.

Usage
  python merge_behaviors.py ORIGINAL_DIR RESCORED_DIR append_list.json [--out MERGED_DIR]
"""

import argparse
import json
import os
import sys

try:
    import pandas as pd
except ImportError:
    sys.exit("This script needs pandas:  pip install pandas")


ANNOT_SUFFIX = "_annotations.csv"


def find_annotation_csvs(root):
    """Recursively list *_annotations.csv (fallback: *.csv) under root."""
    hits = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(ANNOT_SUFFIX):
                hits.append(os.path.join(dirpath, fn))
    if not hits:  # fallback: any csv
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn.lower().endswith(".csv"):
                    hits.append(os.path.join(dirpath, fn))
    return sorted(hits)


def session_of(df, path):
    """Get a session id from the CSV (session_id column, else filename stem)."""
    if "session_id" in df.columns and len(df) and pd.notna(df["session_id"].iloc[0]):
        return str(df["session_id"].iloc[0])
    base = os.path.basename(path)
    if base.endswith(ANNOT_SUFFIX):
        return base[: -len(ANNOT_SUFFIX)]
    return os.path.splitext(base)[0]


def merge_one(master_df, append_df, append_behaviors, allow_empty_overwrite):
    """Return (merged_df, report dict) for a single session."""
    master_behaviors = set(master_df["behavior"].astype(str))
    if append_df is not None and len(append_df):
        append_present = set(append_df["behavior"].astype(str))
    else:
        append_present = set()

    take_from_append = [b for b in append_behaviors if b in append_present]

    overwritten = [b for b in take_from_append if b in master_behaviors]
    added = [b for b in take_from_append if b not in master_behaviors]
    # listed, but no rows in append:
    no_data = [b for b in append_behaviors if b not in append_present]
    skipped_empty = [b for b in no_data if b in master_behaviors and not allow_empty_overwrite]
    emptied = [b for b in no_data if b in master_behaviors and allow_empty_overwrite]
    # behaviors present in append file but not requested:
    ignored_in_append = sorted(append_present - set(append_behaviors))

    # rows to drop from master: those being replaced, plus (optionally) emptied
    drop_set = set(take_from_append) | set(emptied)
    kept_master = master_df[~master_df["behavior"].astype(str).isin(drop_set)]

    if take_from_append and append_df is not None:
        new_rows = append_df[append_df["behavior"].astype(str).isin(take_from_append)]
        merged = pd.concat([kept_master, new_rows], ignore_index=True)
    else:
        merged = kept_master.copy()

    # tidy: sort by start time if present
    if "start_time_s" in merged.columns:
        merged = merged.sort_values("start_time_s", kind="stable").reset_index(drop=True)

    report = dict(overwritten=overwritten, added=added,
                  skipped_empty=skipped_empty, emptied=emptied,
                  ignored_in_append=ignored_in_append,
                  matched=(append_df is not None))
    return merged, report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Merge/append behaviors into annotation CSVs.")
    ap.add_argument("master_dir", help="folder with the existing (master) CSVs (searched recursively)")
    ap.add_argument("append_dir", help="folder with the re-scored CSVs")
    ap.add_argument("append_list", help="JSON file: {\"append_behaviors\": [...]}")
    ap.add_argument("--out", default=None, help="output folder (default: <master_dir>_merged)")
    ap.add_argument("--allow-empty-overwrite", action="store_true",
                    help="let a listed behavior with no append rows DELETE the master's version")
    args = ap.parse_args(argv)

    with open(args.append_list) as f:
        cfg = json.load(f)
    append_behaviors = [str(b) for b in cfg.get("append_behaviors", [])]
    if not append_behaviors:
        sys.exit('append_list JSON must contain a non-empty "append_behaviors" list.')

    master_dir = os.path.abspath(args.master_dir)
    append_dir = os.path.abspath(args.append_dir)
    out_dir = os.path.abspath(args.out) if args.out else master_dir.rstrip(os.sep) + "_merged"

    print(f"Append behaviors: {append_behaviors}")
    print(f"Master : {master_dir}")
    print(f"Append : {append_dir}")
    print(f"Output : {out_dir}\n")

    # index append files by session id
    append_index = {}
    for p in find_annotation_csvs(append_dir):
        try:
            df = pd.read_csv(p)
        except Exception as e:
            print(f"  ! could not read append file {p}: {e}"); continue
        sid = session_of(df, p)
        if sid in append_index:
            print(f"  ! duplicate append session_id '{sid}'; using first seen.")
        else:
            append_index[sid] = df

    master_files = find_annotation_csvs(master_dir)
    if not master_files:
        sys.exit(f"No annotation CSVs found under {master_dir}")

    n_merged = n_copied = 0
    for mp in master_files:
        master_df = pd.read_csv(mp)
        sid = session_of(master_df, mp)
        append_df = append_index.get(sid)

        merged, rep = merge_one(master_df, append_df, append_behaviors,
                                args.allow_empty_overwrite)

        # preserve subfolder structure under out_dir
        rel = os.path.relpath(mp, master_dir)
        dest = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        merged.to_csv(dest, index=False)

        if rep["matched"]:
            n_merged += 1
            bits = []
            if rep["overwritten"]: bits.append(f"overwrote {rep['overwritten']}")
            if rep["added"]:       bits.append(f"added {rep['added']}")
            if rep["emptied"]:     bits.append(f"emptied {rep['emptied']}")
            if rep["skipped_empty"]:
                bits.append(f"kept (no append data) {rep['skipped_empty']}")
            if rep["ignored_in_append"]:
                bits.append(f"ignored in append {rep['ignored_in_append']}")
            print(f"[{sid}] " + ("; ".join(bits) if bits else "no listed behaviors present"))
        else:
            n_copied += 1
            print(f"[{sid}] no matching append file -> copied unchanged")

    print(f"\nDone. {n_merged} session(s) merged, {n_copied} copied unchanged.")
    print(f"Merged set written to: {out_dir}")


if __name__ == "__main__":
    main()
