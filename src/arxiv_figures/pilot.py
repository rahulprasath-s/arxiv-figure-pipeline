"""Create the small paper manifest used to test the collection pipeline."""
import argparse
import datetime as dt
import re
from pathlib import Path

from .common import write_json


def create_manifest(output, start, end, limit=20, client=None):
    import arxiv
    if start > end or limit <= 0:
        raise ValueError("Invalid date range or paper count")
    if client is None:
        client = arxiv.Client(page_size=min(limit, 100), delay_seconds=3.5, num_retries=3)
    search = arxiv.Search(query=f"submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]",
                          max_results=limit, sort_by=arxiv.SortCriterion.SubmittedDate,
                          sort_order=arxiv.SortOrder.Ascending)
    records = []
    for paper in client.results(search):
        if not start <= paper.published.date() <= end:
            raise ValueError("API result is outside the requested submission window")
        base = re.sub(r"v\d+$", "", paper.get_short_id())
        records.append({"arxiv_id": base, "versioned_id": base + "v1",
                        "title": paper.title, "submitted": paper.published.isoformat(),
                        "categories": paper.categories,
                        "source_url": f"https://arxiv.org/e-print/{base}v1",
                        "screening_status": "not_checked"})
    write_json(output, records)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2026, 7, 1))
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2026, 11, 28))
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    print("Saved papers:", create_manifest(args.output, args.start, args.end, args.limit))
