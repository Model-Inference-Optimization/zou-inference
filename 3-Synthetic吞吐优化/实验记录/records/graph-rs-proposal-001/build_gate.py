"""Build the narrow candidate from pinned, read-only singlepacket002 source."""
import ast
from pathlib import Path

P = Path(__file__).resolve().parent
s = (P / 'singlepacket002-reference.py.txt').read_text()

def edit(old, new):
    global s
    if s.count(old) != 1:
        raise RuntimeError('Source anchor count ' + str(s.count(old)) + ' ' + old[:90])
    s = s.replace(old, new)

edit('Unrun gate002: four-rank prequant four-field AG vs one-packet AG native Humming gate; poison every output.',
     'Unrun GraphRS gate: exact V2 prepare + native Humming E64 + new capture-only finalizer + sharedGEMM substitute. Not native sharedMLP/DBO/model/score.')
edit('min(v)>0', 'min(v)>=0 and sum(v)>0')
edit("'predecessor_sha256':'cb99cd227ea3db03a1b73e19a471d82023f3061ff0f246c99bfc24c127835dcf'", "'predecessor_sha256':'250b937736bfbc708d7eb665ed6f53549f7fbfb0ad654c2640e8f983a8b7634e'")
edit("'scope':'nativeDP4EP4prequant_multiAG_vs_packetAG_twoLaneSameStreamFullMoEChain,notDBOthreads/model/score'", "'scope':'V2prepare_nativeE64_BF16RS_captureFinalizer_sharedGEMMsubstitute_twoIndependentLanesSequentialWholeDecodeGraphs_NOTnativeSharedMLPorDBOorModelorScore'")
edit('  init_workspace_manager(dev,num_ubatches=1,num_lanes=4)', '''  init_workspace_manager(dev,num_ubatches=1,num_lanes=4)
  torch.backends.cuda.matmul.allow_tf32=False
  sys.path.insert(0,str(ROOT/'runtime/patches'))
  from c64_humming import agrs
  from c64_humming_prequant import pf as quant_pf
  from c64_humming_prequant.policy import pool_key as qpool_key
  from c64_humming_singlepacket import pf as packet_pf
  from c64_humming_singlepacket.integrity import verify as verify_v2
  from c64_humming_singlepacket.kernels import pack_fields,unpack_fields
  from c64_humming_singlepacket.policy import pool_key as packet_pool_key
  from c64_humming_graph_rs import graph_rs
  from c64_humming_graph_rs.integrity import verify as verify_graph_rs
  from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
  from vllm.model_executor.layers.quantization.utils.humming.moe import HummingMoEQuantConfig
  from vllm.v1.worker.workspace import current_workspace_manager
  from vllm.utils.torch_utils import current_stream
  from humming.forward import may_process_input
  from types import SimpleNamespace
  report['V2_pins']=verify_v2();report['graph_RS_pins']=verify_graph_rs()
  agrs.install()
  assert not agrs._B.ub.dbo_enabled(), 'No invented DBO contexts'
  D=SimpleNamespace(Base=MoEPrepareAndFinalizeNaiveDPEPModular,Experts=HummingGroupedExperts,Quant=HummingMoEQuantConfig,AgRs=AgRsAll2AllManager,torch=torch,agrs=agrs,process=may_process_input,manager=current_workspace_manager,current_stream=current_stream,parent_build=quant_pf.build_class,pack=lambda *a:pack_fields[(a[5],)](*a,8192),unpack=lambda *a:unpack_fields[(a[5],)](*a,8192))
  BaselinePF=packet_pf.build_class(D)
  AsyncPF=graph_rs.build_class(D,BaselinePF)
  assert AsyncPF.prepare is BaselinePF.prepare and AsyncPF.prepare_async is BaselinePF.prepare_async
  assert BaselinePF.finalize_async is agrs._finalize_async
  assert AsyncPF.finalize_async is not BaselinePF.finalize_async''')
edit("  arms=('multi','packet');experts={}", "  arms=('sync','async');experts={}")
a=s.index('  import triton\n')
b=s.index('  report.update(native_pins=',a)
s=s[:a]+s[b:]
edit("arms=['prequantNative4fieldAG','prequantOnePacketNativeAGV']", "arms=['V2captureSyncBF16RS_then_sharedGEMM','V2captureAsyncBF16RS_overlap_sharedGEMM']")
edit("   slot=lane if arm=='multi' else 2+lane", "   slot=lane if arm=='sync' else 2+lane")
edit("   x=a.float().flatten();y=b.float().flatten();zero=bool(torch.count_nonzero(y)==0);norm=y.norm()", """   x=a.float().flatten();y=b.float().flatten();zero=bool(torch.count_nonzero(y)==0);norm=y.norm()
   if x.numel()==0:return {'relative_l2':0.,'cosine':1.,'max_abs':0.,'finite':True,'reference_zero':True,'actual_exact_zero':True,'empty_rank_no_output_numeric_claim':True}""")
anchor="  for caseindex,counts in enumerate(shapes):"
extra='''  # SharedGEMM substitute: actual shared_experts FP8 source weights expanded
  # and rounded to BF16. This is deliberately NOT native FP8 activation/DG math.
  shared_host={};shared_inventory=[]
  for mat in ('w1','w3','w2'):
   fields={}
   for field in ('weight','scale'):
    key=f'layers.0.ffn.shared_experts.{mat}.{field}';raw,sp=common.raw_tensor(args.model,index,key)
    assert sp['dtype']==('F8_E4M3' if field=='weight' else 'F8_E8M0')
    fields[field]=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(sp['shape']).clone()
    shared_inventory.append({'key':key,'shape':sp['shape'],'dtype':sp['dtype'],'sha256':hashlib.sha256(raw).hexdigest()})
   values=fields['weight'].view(torch.float8_e4m3fn).float()
   scales=torch.exp2(fields['scale'].float()-127).repeat_interleave(128,0).repeat_interleave(128,1)
   shared_host[mat]=(values*scales).to(torch.bfloat16).contiguous()
  assert shared_host['w1'].shape==shared_host['w3'].shape==(I,H) and shared_host['w2'].shape==(H,I)
  shared_host['up']=torch.cat([shared_host['w1'],shared_host['w3']],0)
  shared_gpu={k:v.to(dev) for k,v in shared_host.items() if k in ('up','w2')}
  report.update(shared_weight_inventory=shared_inventory,shared_scope='actualSharedFP8weights_expandedBF16_GEMMsubstitute_NOTnativeFP8sharedMLP',native_shared_MLP_qualified=False,native_DBO_threads_qualified=False)
  def shared_gpu_call(x):
   z=torch.nn.functional.linear(x,shared_gpu['up'])
   a,b=z.chunk(2,-1);inter=(torch.nn.functional.silu(a.clamp(max=10))*b.clamp(-10,10)).to(torch.bfloat16)
   return torch.nn.functional.linear(inter,shared_gpu['w2'])
  def shared_cpu_oracle(x):
   z=(x.float()@shared_host['up'].float().T).to(torch.bfloat16).float()
   a,b=z.chunk(2,-1);gate=torch.nn.functional.silu(a.clamp(max=10).to(torch.bfloat16)).float();inter=(gate*b.clamp(-10,10)).to(torch.bfloat16).float()
   return (inter@shared_host['w2'].float().T).to(torch.bfloat16)
'''
edit(anchor,extra+anchor)
edit("   sampleids=[sum(counts[:r])+j for r in range(4) for j in range(args.oracle_rows)]\n   ownsel=list(range(rank*args.oracle_rows,(rank+1)*args.oracle_rows))", """   sampleids=[sum(counts[:r])+j for r in range(4) for j in range(min(args.oracle_rows,counts[r]))]
   samplecounts=[min(args.oracle_rows,x) for x in counts]
   ownsel=list(range(sum(samplecounts[:rank]),sum(samplecounts[:rank+1])))""")
a=s.index('      raw,partial=guard((total,H));')
b=s.index("      assert disjoint(views)",a)
s=s[:a]+'''      partial=None;qbytes=None;scales=None;packet=None;unpacked=None
      pf=(BaselinePF if arm=='sync' else AsyncPF)(num_dispatchers=4)
      pf.post_init_setup(ex)
      raw,shared=guard((n,H));owners.append(raw);views.append(shared)
      raw,combined=guard((n,H));owners.append(raw);views.append(combined)
'''+s[b:]
edit("'unpacked':unpacked}", "'unpacked':unpacked,'shared':shared,'combined':combined}")
edit("'q_ptr':None if f['qbytes'] is None else f['qbytes'].data_ptr(),'scale_ptr':None if f['scales'] is None else f['scales'].data_ptr()", "'q_ptr':None,'scale_ptr':None")
edit("      aq,asc,meta,newids,neww=f['pf'].prepare(f['x'],f['w'],f['ids'],G,mapping,False,ex.quant_config,defer_input_quant=True)", """      # This is the real V2 prepare class, shape policy, native counts and kernels.
      hook,receiver=f['pf'].prepare_async(f['x'],f['w'],f['ids'],G,mapping,False,ex.quant_config,defer_input_quant=True)
      if hook is not None:hook()
      aq,asc,meta,newids,neww=receiver()
      domain='graph' if torch.cuda.is_current_stream_capturing() else 'eager'
      qowner=current_workspace_manager().get_persistent_resource(qpool_key(domain),lambda:None)
      f['qbytes']=qowner.qbytes[:n];f['scales']=qowner.scales[:n]
      owner=current_workspace_manager().get_persistent_resource(packet_pool_key(domain),lambda:None)
      selected=f['pf']._sp_observed['selected_path']
      f['packet']=owner.local[:n*((4248+f['ids'].element_size()*6+15)//16*16)].view(n,-1) if selected=='packet' and n else None
      f['selected_path']=selected
      f['partial']=f['pf'].allocate_fused_expert_output((total,H),torch.bfloat16,dev,ex.finalize_weight_and_reduce_impl())
      assert f['partial'] is not None and f['partial'].shape==(total,H)""")
edit("      f['pf'].finalize(f['out'],f['partial'],neww,newids,False,ex.finalize_weight_and_reduce_impl())", """      hook,receiver=f['pf'].finalize_async(f['out'],f['partial'],neww,newids,False,ex.finalize_weight_and_reduce_impl())
      # Match native MK order: shared compute happens before this own receiver.
      f['shared'].copy_(shared_gpu_call(f['x']))
      if hook is not None:hook()
      receiver()
      torch.add(f['out'],f['shared'],out=f['combined'])""")
a=s.index('    def poison(arm,graph_fields=None):')
b=s.index('    def fill(kind,generation):',a)
s=s[:a]+'''    def poison(arm,graph_fields=None):
     for lane in (0,1):
      f=fixtures[(arm,lane)]
      for key in ('out','shared','combined'):
       f[key].fill_(float('nan'))
      slot=lane if arm=='sync' else 2+lane
      resources=current_workspace_manager()._persistent_resources[slot]
      for domain in ('eager','graph'):
       ck=('task3_agrs_nightly_combine',domain,H,torch.bfloat16,34304)
       if ck in resources:resources[ck].tensor[:total].fill_(float('nan'))
       qowner=resources[qpool_key(domain)];qowner.qbytes[:n].fill_(165);qowner.scales[:n].fill_(-2147483648)
      if graph_fields is not None:
       for t in graph_fields[(arm,lane)]:
        if t is not None:t.view(torch.uint8).fill_(165)
     torch.cuda.synchronize()
'''+s[b:]
edit("      if arm=='packet':fixtures[(arm,lane)]['captured_gathered']=fixtures[(arm,lane)]['pf'].gathered\n", '')
edit("      signatures[(arm,lane)]=tuple(t.data_ptr() if t is not None else None for t in fields)", """      signatures[(arm,lane)]=tuple(t.data_ptr() if t is not None else None for t in fields)
      f=fixtures[(arm,lane)]
      f['graph_state']={key:f[key] for key in ('partial','qbytes','scales','packet','selected_path')}
      if arm=='async':
       assert f['pf']._grs_observed['mode']=='whole'
       assert f['pf']._grs_stats['capture_whole']>0
       assert not any(k.startswith('parent_capture') for k in f['pf']._grs_stats)
      with lanecontext(arm,lane,counts):
       owner=current_workspace_manager().get_persistent_resource(('task3_agrs_nightly_combine','graph',H,torch.bfloat16,34304),lambda:None)
       assert owner.last_done is None
       assert f['partial'].untyped_storage().data_ptr()==owner.tensor.untyped_storage().data_ptr()""")
edit("eager[(arm,lane)]={'out':f['out'].clone(),'all_partial':f['partial'].clone(),'partial':f['partial'][sampleids].cpu()}", "eager[(arm,lane)]={'out':f['out'].clone(),'shared':f['shared'].clone(),'combined':f['combined'].clone(),'all_partial':f['partial'].clone(),'partial':f['partial'][sampleids].cpu()}")
a=s.index("        if arm=='packet':\n         def inspect_eager_packet():")
b=s.index('        if arm in arms:',a)
s=s[:a]+s[b:]
edit("      # Each arm's entire2lanegraph runs to completion before the otherarm.", """      # Eager PF updates fixture owner references; restore the actual captured
      # graph buffers before replay and inspection. Never qualify stale eager data.
      for f in fixtures.values():f.update(f['graph_state'])
      # Each arm's entire2lanegraph runs to completion before the otherarm.""")
edit("control=metric(fixtures[('packet',lane)]['out'],fixtures[('multi',lane)]['out'])", "control=metric(fixtures[('async',lane)]['combined'],fixtures[('sync',lane)]['combined'])")
a=s.index("         if arm=='packet':\n          epacket=")
b=s.index('         nolocal=',a)
s=s[:a]+'''         if f['selected_path']=='packet':
          epacket=independent_packet(qb,ss,ww,ii);lo=sum(counts[:rank])
          assert torch.equal(f['packet'].cpu(),epacket[lo:lo+n]),'Local graph packet bytes mismatch'
'''+s[b:]
edit("         ge=metric(f['out'],eager[(arm,lane)]['out']);assert passed(ge)", """         ge=metric(f['combined'],eager[(arm,lane)]['combined']);assert passed(ge)
         sharedref=shared_cpu_oracle(hostfixture(counts,rank,lane,kind,generation,dtype)[0][:args.oracle_rows])
         sharedcheck=metric(f['shared'][:args.oracle_rows].cpu(),sharedref);assert passed(sharedcheck,.02,.999)
         assert bool(torch.isfinite(f['shared']).all() and torch.isfinite(f['combined']).all())""")
edit("'graph_eager':ge}", "'graph_eager':ge,'shared_substitute_independent':sharedcheck}")
edit("out=f['out'][:args.oracle_rows].cpu()", "out=f['out'][:min(args.oracle_rows,n)].cpu()")
edit("         assert passed(recipe),'Completeindependentrecipe mismatch '+str(recipe)", """         assert passed(recipe),'Completeindependentrecipe mismatch '+str(recipe)
         sharedref=shared_cpu_oracle(hostfixture(counts,rank,lane,kind,generation,dtype)[0][:args.oracle_rows])
         combinedref=(recipesum[ownsel].float()+sharedref.float()).to(torch.bfloat16)
         combined=metric(f['combined'][:min(args.oracle_rows,n)].cpu(),combinedref)
         assert passed(combined),'Complete routed+shared substitute recipe mismatch '+str(combined)""")
edit("'complete_unquant_diagnostic':unquant}", "'complete_unquant_diagnostic':unquant,'complete_routed_plus_shared_substitute':combined}")
edit("'packet_byte_exact':arm=='packet'", "'packet_byte_exact':f['selected_path']=='packet'")
edit("'graph_eager':sampled['graph_eager'],'packet_vs_multi':control,", "'graph_eager':sampled['graph_eager'],'sync_vs_async_combined':control,'shared_substitute_independent':sampled['shared_substitute_independent'],")
edit("    fill('global',3);torch.cuda.synchronize();timings={arm:[] for arm in arms};timingorder=[]", """    # Re-capture with the same slot owners on different capture streams, then
    # graph -> eager -> new graph. This checks resource/capture event domains.
    fill('skew',9);torch.cuda.synchronize();changedgraphs={}
    old_counts={key:dict(f['pf']._grs_stats) for key,f in fixtures.items() if key[0]=='async'}
    for arm in arms:
     newstream=torch.cuda.Stream()
     with torch.cuda.stream(newstream):
      runboth(arm)
     newstream.synchronize();dist.barrier(group=cpu_group)
     graph=torch.cuda.CUDAGraph()
     with torch.cuda.graph(graph,stream=newstream):runboth(arm)
     changedgraphs[arm]=(graph,newstream)
    fill('owner0',10);torch.cuda.synchronize()
    changedout={}
    for arm in arms:
     graph,newstream=changedgraphs[arm]
     with torch.cuda.stream(newstream):graph.replay()
     newstream.synchronize()
     for lane in (0,1):changedout[(arm,lane)]=fixtures[(arm,lane)]['combined'].clone()
    for lane in (0,1):
     value=metric(changedout[('async',lane)],changedout[('sync',lane)])
     coordinated('changed_capture/'+str(lane),lambda:None if passed(value,.03,.999) else (_ for _ in ()).throw(AssertionError(value)))
     assert fixtures[('async',lane)]['pf']._grs_stats['capture_whole']>old_counts[('async',lane)].get('capture_whole',0)
    emit('changed_capture',counts=counts,dtype=str(dtype),different_capture_stream=True,eager_between_captures=True,passed=True,native_DBO_qualified=False)
    for f in fixtures.values():f.update(f['graph_state'])
    # Exercise shared slot reuse across successive layers with a nonlinear
    # residual update; CPU bookkeeping does not treat 43 layers as new buffers.
    fill('global',11);torch.cuda.synchronize();reused={}
    for arm in arms:
     with torch.cuda.stream(streams[arm]):
      for _ in range(args.reuse_layers):
       graphs[arm].replay()
       for lane in (0,1):
        f=fixtures[(arm,lane)];torch.tanh(f['combined'],out=f['x'])
     streams[arm].synchronize()
     for lane in (0,1):reused[(arm,lane)]=fixtures[(arm,lane)]['combined'].clone()
    for lane in (0,1):
     value=metric(reused[('async',lane)],reused[('sync',lane)])
     coordinated('multi_layer_reuse/'+str(lane),lambda:None if passed(value,.06,.998) else (_ for _ in ()).throw(AssertionError(value)))
    emit('multi_layer_reuse',counts=counts,dtype=str(dtype),layers=args.reuse_layers,changed_input_each_layer=True,passed=True,full_model_qualified=False)
    del changedgraphs,changedout,reused
    fill('global',3);torch.cuda.synchronize();timings={arm:[] for arm in arms};timingorder=[]""")
edit("for arm in ('multi','packet','packet','multi'):", "for arm in ('sync','async','async','sync'):")
edit("packet_speedup=med['multi']/med['packet']", "graph_RS_fullchain_speedup=med['sync']/med['async']")
edit("scope='twoLaneQuantPackOrMultiAGUnpackHummingNativeBF16RSsameStream'", "scope='twoIndependentLaneSequentialWholeDecodeGraphs_V2Prepare_nativeHumming_BF16RS_sharedGEMMsubstitute_ownJoin_NOTnativeSharedMLP_orDBO'")
edit("single_packet_scope='one native AGV API; ragged may use4NCCLbroadcasts'", "graph_RS_scope='actualNewFinalizer_captureOnly_nativeBF16RS_sharedGEMMsubstitute'")
edit("p.add_argument('--shapes',default='80,80,80,80;40,40,40,40')", "p.add_argument('--shapes',default='80,80,80,80;0,40,80,120;1,40,80,120;4175,80,80,80')")
edit("assert all(min(v)>=a.oracle_rows for v in parse_shapes(a.shapes))", "assert all(sum(v)>0 for v in parse_shapes(a.shapes))")
edit(" a=p.parse_args();assert a.rel<=.06 and a.cos>=.998", " p.add_argument('--reuse-layers',type=int,default=3)\n a=p.parse_args();assert 2<=a.reuse_layers<=43 and a.rel<=.06 and a.cos>=.998")
edit("    del graphs,graphfields,fixtures,owners,eager,before;torch.cuda.synchronize();dist.barrier(group=cpu_group)", """    emit('actual_finalizer',counts=counts,dtype=str(dtype),instances={str(k):{'class':type(f['pf']).__name__,'packet':f['pf']._sp_observed,'graph_RS':getattr(f['pf'],'_grs_observed',None),'graph_RS_calls':dict(getattr(f['pf'],'_grs_stats',{}))} for k,f in fixtures.items()},native_DBO_threads_qualified=False,native_shared_MLP_qualified=False,formal_score=None)
    del graphs,graphfields,fixtures,owners,eager,before;torch.cuda.synchronize();dist.barrier(group=cpu_group)""")
ast.parse(s)
(P/'graph_rs001.py').write_text(s)
print('Generated graph_rs001.py', len(s), 'bytes')
