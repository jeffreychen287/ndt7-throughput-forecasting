"""Load collected envelopes without losing sampling metadata or silently deduplicating."""
import argparse
import datetime as dt
import json
from pathlib import Path
import pandas as pd


def load_envelopes(paths):
    records=[]
    seen=set()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row=json.loads(line)
            payload=json.loads(row['payload']) if isinstance(row['payload'],str) else row['payload']
            test=payload['Download']
            uid=test['UUID']
            if uid in seen: raise ValueError(f'Duplicate test UUID: {uid}')
            seen.add(uid)
            start=pd.Timestamp(test['StartTime'])
            end=pd.Timestamp(test['EndTime'])
            if start.tzinfo is None or end.tzinfo is None:
                raise ValueError('Test times must include timezone')
            date=dt.date.fromisoformat(row['partition_date'])
            if start.tz_convert('UTC').date()!=date:
                raise ValueError('Start date differs from sampled partition')
            if row['country']!='US' or int(row['asn'])<=0:
                raise ValueError('Unexpected country/ASN')
            if end<start: raise ValueError('End precedes start')
            if len(test['ServerMeasurements'])<10: raise ValueError('Query eligibility mismatch')
            for seq,sample in enumerate(test['ServerMeasurements']):
                tcp=sample.get('TCPInfo') or {}
                record={'id':uid,'date':pd.Timestamp(date),'partition_date':str(date),
                        'test_time':start,'end_time':end,'asn':int(row['asn']),
                        'country':row['country'],'server_site':row['site'],'seq':seq,
                        'source_file':str(path)}
                for source,target in [('ElapsedTime','tcp_elapsed_us'),('BytesAcked','bytes_acked'),
                                      ('RTT','rtt_us'),('RTTVar','rttvar_us'),('BytesRetrans','bytes_retrans')]:
                    # Retain invalid/missing values for explicit downstream exclusions.
                    record[target]=pd.to_numeric(tcp.get(source),errors='coerce')
                record['app_elapsed_us']=float('nan')
                record['summary_mbps']=float('nan')
                records.append(record)
    if not records: raise ValueError('No snapshot rows')
    return pd.DataFrame(records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    df=load_envelopes(sorted(a.input.glob('*.jsonl')))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    df.to_parquet(a.output,index=False)
    print(f'{df.id.nunique()} tests; {len(df)} snapshots')

if __name__=='__main__': main()
