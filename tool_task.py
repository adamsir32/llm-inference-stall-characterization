"""A real local coding tool: compile and run a unittest in a separate Python process."""
import subprocess,sys,tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'test_factors.py'
    p.write_text("""import unittest
def factors(n):
    return [k for k in range(1,n+1) if n%k==0]
class TestFactors(unittest.TestCase):
    def test_prime(self): self.assertEqual(factors(17),[1,17])
    def test_composite(self): self.assertEqual(factors(12),[1,2,3,4,6,12])
    def test_empty(self): self.assertEqual(factors(0),[])
""")
    subprocess.run([sys.executable,'-m','py_compile',str(p)],check=True)
    subprocess.run([sys.executable,'-m','unittest','-q','test_factors'],cwd=d,check=True,capture_output=True)
print('3 factorization unit tests passed')
