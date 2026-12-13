from pathlib import Path
s=Path('run.py').read_text().replace("open('lock'","open('gpu2.lock'").replace("R/'status.json'","R/'gpu2.json'").replace("CUDA_VISIBLE_DEVICES='1'","CUDA_VISIBLE_DEVICES='2'").replace("a='A1';e=0;summary()","a='A3';e=0").replace("list(p['cases'])[:5]","['A3','A4','A5']").replace('   summary()', "   status('FINISHED_FOLD')")
s=s.replace("   d=R/a/f'env{e}';d.mkdir()", """   d=R/a/f'env{e}'
   if a=='A3' and e==0:assert list(d.iterdir())==[d/'gpu2.claim']
   else:d.mkdir()""")
s=s.replace(" status('COMPLETE')"," status('COMPLETE')")
compile(s,'gpu2.py','exec')
Path('gpu2.py').write_text(s)
