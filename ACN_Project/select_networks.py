"""Select networks using coverage only; freeze before any model comparison."""
import argparse
import json
from pathlib import Path
from collect import sample_dates, save_json


def rank_networks(by_date):
    dates = [str(d) for d in sample_dates(1)]
    if set(by_date) != set(dates):
        raise ValueError('All five January audit dates required')
    counts = {}
    for date, rows in by_date.items():
        seen = set()
        for row in rows:
            asn, count = int(row['asn']), int(row['eligible'])
            if asn <= 0 or count < 0 or asn in seen:
                raise ValueError('Invalid or duplicate ASN counts')
            seen.add(asn)
            counts.setdefault(asn, {})[date] = count
    ranked = [{'asn':asn, 'minimum_count':min(c.get(d,0) for d in dates),
               'counts':{d:c.get(d,0) for d in dates}} for asn,c in counts.items()]
    return sorted(ranked, key=lambda r:(-r['minimum_count'],r['asn']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,default=Path(__file__).resolve().parent/'extracts/audit')
    args=p.parse_args()
    by_date={str(d):[json.loads(line) for line in (args.audit/f'{d}.jsonl').read_text().splitlines()] for d in sample_dates(1)}
    ranked=rank_networks(by_date)
    chosen=ranked[:5]
    if len(chosen)<5 or chosen[-1]['minimum_count']<200:
        raise SystemExit('Fewer than five networks reach 200 records on every day; review coverage before changing design.')
    selection={'rule':'descending minimum daily eligible count; ascending ASN tie-break',
               'networks':chosen,'held_out_asn':chosen[-1]['asn'],
               'held_out_rule':'fifth coverage-ranked network, chosen before model outcomes',
               'ranking':ranked}
    path=Path(__file__).resolve().parent/'network_selection.json'
    if path.exists() and json.loads(path.read_text())!=selection:
        raise SystemExit('Existing frozen selection differs; do not overwrite silently')
    save_json(path,selection)
    print(json.dumps(selection,indent=2))

if __name__=='__main__': main()
