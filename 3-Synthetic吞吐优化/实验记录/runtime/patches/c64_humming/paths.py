from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def require_server_layout():
    if (ROOT.name!='syn-c64-gpu0123-20261127' or HERE.parent.name!='patches'
            or HERE.parent.parent.name!='runtime'):
        raise RuntimeError('Install only in isolated experiment runtime/patches/c64_humming')
    return ROOT
