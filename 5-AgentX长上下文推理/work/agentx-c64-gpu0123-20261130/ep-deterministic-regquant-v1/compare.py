"""CPU comparator for exact teacherforced TARGET keys and unchanged L2/cos limits."""
from array import array
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


def metric(a,b):
    if len(a)!=len(b)or not a or any(not math.isfinite(x)for x in list(a)+list(b)):raise ValueError('Finiteequalfullvectors required')
    aa=sum(float(x)*x for x in a);bb=sum(float(x)*x for x in b)
    if aa<=0 or bb<=0:raise ValueError('Nonzerologits norm required')
    return dict(relative_l2=math.sqrt(sum((float(x)-y)**2 for x,y in zip(a,b))/aa),
                cosine=sum(float(x)*y for x,y in zip(a,b))/math.sqrt(aa*bb),
                top1_equal=max(range(len(a)),key=a.__getitem__)==max(range(len(b)),key=b.__getitem__))


def key(row):return json.dumps(row,sort_keys=True)


def rows(directory):
    directory=Path(directory);records={};receipt=json.loads((directory/'run-receipt.json').read_text())
    if receipt.get('schema')!=1 or not receipt.get('complete')or receipt.get('failure')or receipt.get('errors'):raise ValueError('Successful complete capture receipt required')
    stage=receipt['stage'];generation=receipt['generation'];expected=receipt['expected_keys'];status_names=receipt['status_files']
    wanted={key(k)for k in expected}
    if len(wanted)!=len(expected)or len(wanted)!=receipt['selected_targetrows']or len(wanted)not in(1,4):raise ValueError('Expectedkey multiplicity differs')
    if status_names!=['rank'+str(r)+'-'+stage+'-status.json'for r in range(4)]or set(status_names)!={p.name for p in directory.glob('rank*-*-status.json')}:raise ValueError('Exactfourrankstatus set required')
    files=set()
    for rank,name in enumerate(status_names):
        status=json.loads((directory/name).read_text())
        if status['errors']or status['armed']or status['rank']!=rank or status['stage']!=stage or status['generation']!=generation or status['records']!=len(status['records_metadata']):raise ValueError('Captureerrors or identity mismatch')
        if status['records']!=sum(k['rank']==rank for k in expected):raise ValueError('Per-rank expectedmultiplicity mismatch')
        for record in status['records_metadata']:
            k=key(record['key'])
            if k in records:raise ValueError('Duplicatekeymultiplicity')
            if k not in wanted or record['key']['rank']!=rank or record['stage']!=stage or record['generation']!=generation or record['kind']!='target' or not record.get('selected_finalprompt_row'):raise ValueError('Unexpected targetrowidentity')
            name=record['file']
            if Path(name).name!=name or name in files:raise ValueError('Unique local binary name required')
            files.add(name);raw=(directory/name).read_bytes()
            if sha256(raw).hexdigest()!=record['sha256']or len(raw)!=129280*4 or len(raw)!=record['bytes']or record['shape']!=[129280]or record.get('original_compute_calls')!=1 or not record.get('vocab_complete')or record['dtype']!='float32':raise ValueError('Targetrowartifact contract differs')
            data=array('f');data.frombytes(raw)
            if sys.byteorder!='little':data.byteswap()
            records[k]=(record,data)
    if set(records)!=wanted or files!={p.name for p in directory.glob('*.f32')}:raise ValueError('Missing or extra observations/binaries')
    return records,receipt


def compare(reference,candidate):
    (a,ar),(b,br)=rows(reference),rows(candidate)
    if ar['fixture_sha256']!=br['fixture_sha256']or ar['cohort']!=br['cohort']or ar['eager_config']!=br['eager_config']:raise ValueError('Matchedfixture/cohort/executionconfig required')
    if set(a)!=set(b):raise ValueError('Exactprefix/query/position/key multiplicity mismatch')
    output=[]
    for k in sorted(a):
        meta,x=a[k];_,y=b[k];m=metric(x,y)
        output.append(dict(key=json.loads(k),**m,passed=m['relative_l2']<=.03 and m['cosine']>=.999))
    return dict(passed=all(r['passed']for r in output),rows=len(output),checks=output,
                reference_K=ar['K'],candidate_K=br['K'],threshold=dict(relative_l2_max=.03,cosine_min=.999),scope='selected finalteacherforced targetrows only',
                draft_logits_qualified=False,all_verification_rows_qualified=False,full_model_quality_qualified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    result=compare(a.reference,a.candidate)
    if a.output:
        with a.output.open('x')as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2));return 0 if result['passed']else 1


if __name__=='__main__':raise SystemExit(main())
