from pathlib import Path
import sys
b=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
sys.path.insert(0,str(b/'runtime/patches/pcie_rs_gate_frozen_v2'))
import contract
contract.ROOT=b
import gate
gate.main()
