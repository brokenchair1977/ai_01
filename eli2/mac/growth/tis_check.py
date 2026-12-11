# OFF-SWITCH: run the iPad's dcr_check.py (6) and dcr5_check.py (8) with tis_body (gr off) substituted for dcr_body.
import sys, os, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); DCR = os.path.join(HERE, '..', '..', 'ipad', 'dcr')
sys.path.insert(0, HERE); import tis_body; sys.modules['dcr_body'] = tis_body
for f in ('dcr_check.py', 'dcr5_check.py'):
    print('==', f, flush=True); runpy.run_path(os.path.join(DCR, f), run_name='__main__')
