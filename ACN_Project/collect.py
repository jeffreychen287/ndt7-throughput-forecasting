"""Dry-run by default; collect within a persistent 200 decimal GB project budget."""
import argparse
import calendar
import datetime as dt
import fcntl
import hashlib
import json
import math
import uuid
from pathlib import Path

CAP_BYTES = 200_000_000_000
ROOT = Path(__file__).resolve().parent


def sample_dates(month):
    last = calendar.monthrange(2025, month)[1]
    return [dt.date(2025, month, d) for d in (1, 8, 15, 22, last)]


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def committed_bytes(ledger):
    return sum(j.get('billed_bytes', j['reserved_bytes']) for j in ledger['jobs'].values())


def query_cap(estimate):
    # Round up with a small billing-rounding allowance; total reservations still <= cap.
    mib = 2**20
    return max(10*mib, math.ceil(estimate/mib)*mib + 10*mib)


def main():
    from google.cloud import bigquery as bq
    from google.api_core.exceptions import NotFound
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', required=True, choices=['measurement-lab'])
    p.add_argument('--months', type=int, nargs='+', choices=range(1,13), default=[1])
    p.add_argument('--asns', nargs=5, type=int)
    p.add_argument('--fetch', action='store_true')
    p.add_argument('--upload',action='store_true')
    args = p.parse_args()
    if args.upload and (set(args.months)!={11,12} or set(args.asns or [])!={7922,7018,21928,701,6167}):
        p.error('Upload authorization covers only the five frozen networks on the ten Nov–Dec dates')
    if set(args.months) != {1} and set(args.asns or []) != {7922,7018,21928,701,6167}:
        p.error('Expansion requires the frozen networks')
    if args.asns and len(set(args.asns)) != 5:
        p.error('Five distinct ASNs required')
    client = bq.Client(project=args.project, location='US')
    sql = (ROOT / ('sample.sql' if args.asns else 'audit.sql')).read_text()
    full_sql = sql
    tag = '-'.join(map(str,sorted(args.asns))) if args.asns else 'audit'
    if args.upload:
        tag='upload-'+tag
    dest = ROOT / 'extracts' / tag
    dest.mkdir(parents=True, exist_ok=True)
    ledger_path = ROOT / 'budget_ledger.json'
    # One collector at a time, across all dates, query types and invocations.
    with (ROOT / '.collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not ledger_path.exists() and any((ROOT / 'extracts').glob('*/*.jsonl')):
            raise SystemExit('Saved partitions require their budget ledger before collection')
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {
            'project': args.project, 'cap_bytes': CAP_BYTES, 'jobs': {}}
        if ledger['project'] != args.project or ledger['cap_bytes'] != CAP_BYTES:
            raise SystemExit('Ledger project/cap mismatch; reconcile before proceeding.')
        plans = []
        for month in sorted(set(args.months)) if args.asns else [1]:
            for day in sample_dates(month):
                sql = full_sql if month == 1 or day.day in (1,15) else (ROOT / 'sample_rate.sql').read_text()
                if args.upload:
                    sql=(ROOT.parent/'followup/upload.sql').read_text()
                path = dest / f'{day}.jsonl'
                key = hashlib.sha256((sql+str(day)+tag).encode()).hexdigest()
                entry = ledger['jobs'].get(key)
                if path.exists():
                    if not entry or entry.get('state') != 'complete' or entry.get('output_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
                        raise SystemExit(f'Unverified or changed output: {path}')
                    print(f'{day}: reuse {path}', flush=True)
                    continue
                params = [bq.ScalarQueryParameter('day','DATE',day)]
                if args.asns:
                    params.append(bq.ArrayQueryParameter('asns','INT64',args.asns))
                estimate = client.query(sql, job_config=bq.QueryJobConfig(
                    query_parameters=params, dry_run=True, use_query_cache=False)).total_bytes_processed
                plans.append((key,path,params,estimate,sql))
                print(f'{day}: {estimate} bytes ({estimate/1e9:.6f} GB)',flush=True)
        total = sum(e for _,_,_,e,_ in plans)
        committed = committed_bytes(ledger)
        new_reservations = sum(query_cap(e) for k,_,_,e,_ in plans if k not in ledger['jobs'])
        print(f'Estimate {total/1e9:.6f} GB; committed {committed/1e9:.6f} GB; fixed cap 200 GB',flush=True)
        if not args.fetch:
            return
        january = committed_bytes({'jobs': {k:v for k,v in ledger['jobs'].items() if v['date'].startswith('2025-01-')}})
        if january + sum(query_cap(e) for k,p,_,e,_ in plans if k not in ledger['jobs'] and p.stem.startswith('2025-01-')) > 35_000_000_000:
            raise SystemExit('January 35 GB ceiling exceeded before submission')
        if committed + new_reservations > CAP_BYTES:
            raise SystemExit('Cumulative budget exceeded; no jobs submitted.')
        for key,path,params,estimate,sql in plans:
            if args.upload and key not in ledger['jobs']:
                estimate=client.query(sql,job_config=bq.QueryJobConfig(query_parameters=params,dry_run=True,use_query_cache=False)).total_bytes_processed
                remaining_planned=sum(query_cap(e) for k,_,_,e,_ in plans if k!=key and k not in ledger['jobs'])
                if committed_bytes(ledger)+remaining_planned+query_cap(estimate)>CAP_BYTES:
                    raise SystemExit('Updated remaining upload plan exceeds project balance; stopping')
            if key not in ledger['jobs']:
                ledger['jobs'][key] = {
                    'job_id':'acn_'+uuid.uuid4().hex, 'reserved_bytes':query_cap(estimate),
                    'estimated_bytes':estimate, 'date':path.stem, 'tag':tag,
                    'sql_sha256':hashlib.sha256(sql.encode()).hexdigest(), 'state':'reserved'}
                save_json(ledger_path,ledger)
            entry = ledger['jobs'][key]
            if entry['state'] == 'failed':
                raise SystemExit('Prior job failed; inspect ledger before retrying.')
            try:
                job = client.get_job(entry['job_id'],location='US')
            except NotFound:
                if entry['state'] == 'complete':
                    raise SystemExit('Completed cloud job expired and local output is missing. Restore the saved partition before resuming.')
                # Same saved job ID makes recovery safe after an interrupted submission.
                job = client.query(sql,job_id=entry['job_id'],job_retry=None,job_config=bq.QueryJobConfig(
                    query_parameters=params,maximum_bytes_billed=entry['reserved_bytes']))
            tmp = path.with_suffix('.part')
            try:
                count = 0
                with tmp.open('w') as f:
                    for row in job.result():
                        f.write(json.dumps(dict(row),default=str)+'\n')
                        count += 1
                job.reload()
                if job.total_bytes_billed is None:
                    raise RuntimeError('Missing billed-byte accounting; reservation retained')
                entry.update(billed_bytes=job.total_bytes_billed,
                             processed_bytes=job.total_bytes_processed,
                             rows=count, output_sha256=hashlib.sha256(tmp.read_bytes()).hexdigest(),
                             state='complete')
                save_json(ledger_path,ledger)
                tmp.replace(path)
                print(f'{path.name}: {count} rows saved; cumulative billed {committed_bytes(ledger)/1e9:.6f} GB',flush=True)
            except Exception:
                # Unknown state remains reserved, preventing undercount on restart.
                job.reload()
                if job.state == 'DONE' and job.error_result:
                    entry.update(state='failed',error=job.error_result)
                    if job.total_bytes_billed is not None:
                        entry['billed_bytes']=job.total_bytes_billed
                save_json(ledger_path,ledger)
                raise


if __name__ == '__main__':
    main()
