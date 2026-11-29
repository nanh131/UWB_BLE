import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import socket
import threading
import time
import unittest

S = Path(__file__).resolve().parents[1] / 'scripts' / 'collect_raw.py'
spec = importlib.util.spec_from_file_location('collect_raw', S)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def frame(cap, seq, mask, seen_mask=15, tick=1500, nan_rx=False):
    parts = ['DATA_RAW', cap, 'A0B1C2D3', str(seq), 'T1', str(tick)]
    ages=[]
    for i in range(4):
        if mask & (1 << i):
            age=90+10*i
            measured=tick-age
            ages.append(age)
            parts += [str((i+1)*0.3), '' if nan_rx and i==0 else '-90.1', str(age), str(measured)]
        else:
            parts += ['', '', '', '']
    parts += [str(max(ages)-min(ages) if len(ages)>1 else 0), str(mask.bit_count()), str(mask), str(seen_mask)]
    return ','.join(parts)+'\n'


class TestRaw(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(mod.grid_point_coordinates('P001'), (0,0))
        self.assertEqual(mod.grid_point_coordinates('P021'), (2,0))
        self.assertEqual(mod.grid_point_coordinates('P022'), (0,0.1))
        self.assertEqual(mod.grid_point_coordinates('P441'), (2,2))
        with self.assertRaises(ValueError): mod.grid_point_coordinates('P442')

    def test_unlabeled_debug(self):
        opt=SimpleNamespace(mode='debug',point='TEST01',session='s01',x=None,y=None)
        mod.validate_labels(opt)
        self.assertEqual(opt.label_type,'DEBUG_UNLABELED')
        self.assertEqual(opt.x,'')
        with self.assertRaises(ValueError):
            mod.validate_labels(SimpleNamespace(mode='debug',point='P001',session='S01',x=None,y=None))

    def test_raw_all_counts(self):
        for mask in (0,1,3,7,15):
            row=mod.parse_data_line(frame('C1',5,mask),'C1')
            self.assertEqual(row['valid_count'],mask.bit_count())
            self.assertEqual(row['usable_ge2'],int(mask.bit_count()>=2))
            self.assertEqual(row['a4_m'] if not mask & 8 else row['a4_m'] != '', '' if not mask&8 else True)
        rx_missing=mod.parse_data_line(frame('C1',5,15,nan_rx=True),'C1')
        self.assertEqual(rx_missing['a1_rx_dbm'],'')

    def test_keep_negative_outlier(self):
        r=frame('C1',7,1).replace('0.3,-90.1','-0.02,-90.1')
        self.assertEqual(mod.parse_data_line(r,'C1')['a1_m'],-0.02)

    def test_reject_corrupt(self):
        with self.assertRaises(mod.BadFrame): mod.parse_data_line(frame('C1',5,15), 'OLD')
        with self.assertRaises(mod.BadFrame): mod.parse_data_line(frame('C1',5,7,seen_mask=3),'C1')
        with self.assertRaises(mod.BadFrame): mod.parse_data_line(frame('C1',5,15).replace(',90,1410',',80,1410'),'C1')

    def test_e2e_all_zero_and_two_anchors(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'raw.csv'
            with socket.socket() as tmp:
                tmp.bind(('127.0.0.1',0)); port=tmp.getsockname()[1]
            opt=SimpleNamespace(file=str(out),mode='debug',point='TEST01',session='S01',x=None,y=None,
                                samples=3,seconds=None,timeout=10,bind='127.0.0.1',port=port)
            result=[]
            t=threading.Thread(target=lambda: result.append(mod.collect(opt)),daemon=True)
            t.start()
            cli=socket.socket()
            for _ in range(100):
                try:
                    cli.connect(('127.0.0.1',port)); break
                except ConnectionRefusedError:
                    time.sleep(.025)
            else: self.fail('TCP listener not bound')
            with cli:
                cli.settimeout(5)
                start=cli.recv(1024).decode()
                self.assertTrue(start.startswith('START_RAW,'))
                cap=start.strip().split(',')[1]
                cli.sendall(f'HELLO_RAW,A0B1C2D3,T1,500\nREADY_RAW,{cap},500\n'.encode())
                for n,mask in [(1,0),(2,3),(3,15)]:
                    cli.sendall(frame(cap,n,mask).encode())
                    reply=b''
                    while f'ACK,{cap},{n}'.encode() not in reply:
                        reply+=cli.recv(1024)
            t.join(3)
            self.assertFalse(t.is_alive())
            self.assertEqual(result,[0])
            with out.open(encoding='utf-8',newline='') as fp:
                rows=list(csv.DictReader(fp))
            self.assertEqual(len(rows),3)
            self.assertEqual([r['valid_count'] for r in rows],['0','2','4'])
            self.assertEqual([r['usable_ge2'] for r in rows],['0','1','1'])
            self.assertEqual(rows[0]['a1_m'],'')
            self.assertEqual(rows[1]['a3_m'],'')
            self.assertEqual(rows[0]['x_true_m'],'')
            self.assertEqual(rows[0]['label_type'],'DEBUG_UNLABELED')

if __name__=='__main__':
    unittest.main()
