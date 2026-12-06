import json
import tempfile
import unittest
from pathlib import Path
from dataset import load_envelopes

class DatasetTests(unittest.TestCase):
    def envelope(self):
        return {'asn':7922,'country':'US','site':'abc01','partition_date':'2025-01-01',
                'payload':json.dumps({'Download':{'UUID':'test','StartTime':'2025-01-01T01:00:00Z',
                  'EndTime':'2025-01-01T01:00:03Z','ServerMeasurements':[
                    {'TCPInfo':{'ElapsedTime':str(i*250000),'BytesAcked':str(i*250000)}} for i in range(12)]}})}
    def load(self,rows):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'day.jsonl';p.write_text('\n'.join(json.dumps(r) for r in rows))
            return load_envelopes([p])
    def test_preserves_metadata_and_units(self):
        df=self.load([self.envelope()])
        self.assertEqual(df.asn.unique().tolist(),[7922])
        self.assertEqual(df.server_site.unique().tolist(),['abc01'])
        self.assertEqual(df.bytes_acked.iloc[1],250000)
        self.assertEqual(8*df.bytes_acked.diff().iloc[1]/df.tcp_elapsed_us.diff().iloc[1],8)
        self.assertIn('end_time',df)
    def test_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            self.load([self.envelope(),self.envelope()])
    def test_wrong_partition_rejected(self):
        row=self.envelope();row['partition_date']='2025-01-08'
        with self.assertRaisesRegex(ValueError,'partition'): self.load([row])

if __name__=='__main__':unittest.main()
