# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Opt-in real-model test of concurrent private SNR sessions.

Load the operator configuration; prompts are synthetic; clients use CPU to
allow several clients on one laptop. Nothing edits deployment.
"""
import argparse
import os,sys,json,pathlib,subprocess,struct,time,threading,concurrent.futures
os.umask(0o077)
root=None
e=os.environ
def get(k): return e['SPEARKA_SNR_'+k]
worker=e.get('SPEARKA_SNR_WORKER')
system='Use the facts given and answer with the requested sequence. '*11
def envelope(messages): return json.dumps(dict(version=2,messages=messages,tools=[]))
def msg(role,content): return dict(role=role,content=content)
def command(d):
 args=['python3','-I',get('TRANSPORT'),'--mode','generate','--host',get('HOST'),'--client',get('CLIENT'),'--worker',worker,
 '--backend',get('BACKEND'),'--device',e.get('SPEARKA_SNR_DEVICE','0'),'--head-backend','cpu',
 '--context',get('CONTEXT'),'--blocks',get('BLOCKS'),'--worker-threads',get('WORKER_THREADS'),'--memory-limit',get('MEMORY_LIMIT'),
 '--client-package',get('CLIENT_PACKAGE'),'--head-package',get('HEAD_PACKAGE'),'--ple-package',get('PLE_PACKAGE'),
 '--prefill-batch',get('PREFILL_BATCH'),'--local-block',get('LOCAL_BLOCK'),'--remote-hc-dir',get('REMOTE_HC_DIR'),
 '--sampling','greedy','--max-new-tokens','32','--checkpoints','--vectorized-prefill','--chat',
 '--session',str(d/'requests'),'--session-requests','-','--prewarm-file',str(d/'candidate')]
 for s in get('SHARDS').split(':'): args+=['--shard',s]
 for i in range(40): args+=['--hc-package',f'{get("HC_DIR")}/{i}.gguf']
 return args
def wait_for(p,predicate,limit=240):
 end=time.monotonic()+limit
 while time.monotonic()<end:
  if p.poll() is not None: raise RuntimeError(f'worker exit {p.returncode}')
  if predicate(): return
  time.sleep(.025)
 raise TimeoutError('request deadline')
def mem():
 try:
  return subprocess.check_output(['ssh','-o','BatchMode=yes',get('HOST'),'nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL).strip()
 except subprocess.CalledProcessError:
  return 'unavailable'
def client(run,tag,barrier):
 d=root/run/tag;d.mkdir(parents=True)
 (d/'candidate').write_text(envelope([msg('system',system+'X'),msg('user','candidate')])+'\n'+envelope([msg('system',system+'0'),msg('user','candidate')]))
 with (d/'transport.log').open('wb') as log:
  p=subprocess.Popen(command(d),stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
  try:
   wait_for(p,lambda:'SNR background prefill tokens=' in (d/'transport.log').read_text(errors='replace'))
   barrier.wait(timeout=240)
   messages=[msg('system',system+'Answer the request directly.'),msg('user',f'Start at {100+ord(tag)}. Write consecutive integers separated by commas, and keep going for 100 integers. Output only integers.')]
   results=[]
   for n,cap in [(1,32),(2,12)]:
    raw=envelope(messages).encode(); t=time.monotonic()
    p.stdin.write(struct.pack('!II',len(raw),cap)+raw);p.stdin.flush()
    req=d/'requests'/f'request-{n}'
    wait_for(p,lambda:(req/'.complete').exists())
    dt=time.monotonic()-t
    report=(req/'report').read_text().split()
    results.append(dict(request=n,wall=dt,prompt=int(report[0]),generated=int(report[1]),reused=int(report[2]),evaluated=int(report[3]),prefill_ms=float(report[4]),decode_ms=float(report[5]),stop=report[6]))
    if n==1:
     messages.extend([msg('assistant',(req/'text').read_text()),msg('user','Now continue with the next integers, no explanation.')])
   p.stdin.close()
   assert p.wait(timeout=60)==0
   (d/'result.json').write_text(json.dumps(results))
   return tag,results
  finally:
   if p.poll() is None: p.terminate();p.wait(timeout=15)
def run(name,tags):
 print('START',name,tags,flush=True)
 wall=time.monotonic()
 def ready():
  print('READY',name,'VRAM',mem(),flush=True)
 barrier=threading.Barrier(len(tags),action=ready)
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(tags)) as ex:
  results=dict(ex.map(lambda tag:client(name,tag,barrier),tags))
 print('DONE',name,'wall',time.monotonic()-wall,json.dumps(results),flush=True)
 return results
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output',type=pathlib.Path,required=True)
 parser.add_argument('--long',action='store_true',help='also use three 10k-token prompts')
 options=parser.parse_args()
 if not worker: parser.error('load the SNR site profile first')
 root=options.output.resolve()
 root.mkdir(mode=0o700,parents=True,exist_ok=False)
 all_results={}
 for name,tags in [('single-A','A'),('single-B','B'),('single-C','C'),('dual','AB'),('triple','ABC')]:
  all_results[name]=run(name,tags)
  (root/'summary.json').write_text(json.dumps(all_results,indent=2))
 for name,tags in [('dual','AB'),('triple','ABC')]:
  for tag in tags:
   for n in (1,2):
    a=root/('single-'+tag)/tag/'requests'/f'request-{n}'
    b=root/name/tag/'requests'/f'request-{n}'
    assert (a/'tokens').read_bytes()==(b/'tokens').read_bytes(),(name,tag,n,'tokens')
    assert (a/'last-logits.f32').read_bytes()==(b/'last-logits.f32').read_bytes(),(name,tag,n,'logits')
    print('EXACT',name,tag,n,flush=True)
 if options.long:
  system='This is a synthetic engineering fact for testing isolation. '*1000
  results=run('long-triple','ABC')
  (root/'long-summary.json').write_text(json.dumps(results,indent=2))
  for tag,rs in results.items():
   assert rs[0]['prompt']>=8192 and rs[0]['reused']>=4096,(tag,rs)
   assert rs[1]['reused']>=8192,(tag,rs)
 print('PASS',flush=True)
