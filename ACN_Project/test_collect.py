import unittest
import collect

class BudgetTests(unittest.TestCase):
    def test_five_dates(self):
        self.assertEqual([x.day for x in collect.sample_dates(1)],[1,8,15,22,31])
        self.assertEqual([x.day for x in collect.sample_dates(2)],[1,8,15,22,28])

    def test_unknown_job_keeps_reservation(self):
        ledger={'jobs':{'a':{'reserved_bytes':100},'b':{'reserved_bytes':200,'billed_bytes':150}}}
        self.assertEqual(collect.committed_bytes(ledger),250)

    def test_cap_units_and_rounding(self):
        self.assertEqual(collect.CAP_BYTES,200_000_000_000)
        self.assertGreaterEqual(collect.query_cap(1_234_567_890),1_234_567_890)

if __name__=='__main__':
    unittest.main()
