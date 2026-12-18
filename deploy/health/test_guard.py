import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import guard as g

class GuardTests(unittest.TestCase):
    def test_voltage(self):
        v=g.Voltage()
        self.assertIsNone(v.push(19795,1))
        self.assertEqual(v.push(12000,1.1)['before'],19795)
        self.assertIsNone(v.push(19795,1.2))
        self.assertEqual(v.snapshot(2)['min_mv'],12000)
        self.assertEqual(v.snapshot(5)['mv'],0)
        v.push(19795,65)
        self.assertEqual(v.snapshot(65)['min_mv'],19795)

    def test_boot(self):
        with tempfile.TemporaryDirectory() as t, patch.object(g,'STATE',Path(t)), patch.object(g,'event'):
            g.boot()
            self.assertEqual(g.classify(g.load(g.STATE/'previous.json')), 'unknown')
            g.mark('shutdown_requested')
            with patch.object(g,'BOOT','new'):
                g.boot()
                g.boot()
                self.assertEqual(g.classify(g.load(g.STATE/'previous.json')), 'shutdown_requested')
                g.mark('watchdog_test')
            g.boot()
            self.assertEqual(g.classify(g.load(g.STATE/'previous.json')), 'watchdog_test')
            self.assertEqual(g.classify(g.load(g.STATE/'current.json')), 'unclosed')

    def test_recovery(self):
        x = dict(busy=False,gpio='0')
        f = dict(engine=0,web=6)
        self.assertEqual(g.decide(x,f,[],100),g.WEB)
        for change in [dict(busy=True),dict(gpio='1'),dict(busy=None)]:
            self.assertIsNone(g.decide(dict(x,**change),f,[],100))
        self.assertIsNone(g.decide(x,f,[],40))
        self.assertIsNone(g.decide(x,f,[50],100))
        self.assertIsNone(g.decide(x,f,[100,200,300],500))
        self.assertIsNone(g.decide(x,dict(engine=5,web=0),[],500))
        self.assertEqual(g.decide(x,dict(engine=6,web=6),[],500),g.ENGINE)

    def test_warnings(self):
        good = dict(engine=True,web=True,wdt=True,online=True,mv=19800,temp=39,free_mb=3000,
                    ram_mb=1200,fs_errors=0,rps='00',gpio='0')
        self.assertEqual(g.alerts(good),[])
        self.assertEqual(g.alerts(dict(good,mv=0,free_mb=300,fs_errors=1)),
                         ['voltage','storage','ext4'])

if __name__=='__main__':
    unittest.main()
