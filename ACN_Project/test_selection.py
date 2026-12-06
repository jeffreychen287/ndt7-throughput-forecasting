import unittest
from select_networks import rank_networks
from collect import sample_dates
class SelectionTests(unittest.TestCase):
    def test_minimum_missing_and_tie_break(self):
        data={str(d):[{'asn':20,'eligible':200},{'asn':10,'eligible':200},{'asn':30,'eligible':999}] for d in sample_dates(1)}
        data['2025-01-08']=[{'asn':20,'eligible':200},{'asn':10,'eligible':200}]
        result=rank_networks(data)
        self.assertEqual([r['asn'] for r in result],[10,20,30])
        self.assertEqual(result[-1]['minimum_count'],0)
    def test_requires_all_dates(self):
        with self.assertRaises(ValueError): rank_networks({})
if __name__=='__main__':unittest.main()
