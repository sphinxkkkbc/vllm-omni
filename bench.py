import time,os,sys,threading,wave,requests,json,numpy as np
from concurrent.futures import ThreadPoolExecutor
n,budget=map(int,sys.argv[1:3])
tag=sys.argv[3]
bar=threading.Barrier(n)
def run(i):
 p=dict(model=os.environ['M'],input='[verse]\n雨停在屋檐的那一边\n我把晚风折进了信笺\n街口的灯一盏盏亮起来\n你骑着单车穿过了夏天\n[chorus]\n慢一点 再慢一点\n让月亮跟着我们绕个圈\n慢一点 再慢一点\n把今天留在明天的前面',instructions='Mandarin indie pop, clear warm female vocal, acoustic guitar, mellow bass, soft drums, 96 BPM, intimate, clean studio mix',stream=True,stream_format='audio',response_format='pcm',seed=42+i,extra_params={'cot':False},max_new_tokens=budget)
 bar.wait(); t=time.perf_counter(); chunks=[]; marks=[]
 with requests.post("http://127.0.0.1:45793/v1/audio/speech",json=p,stream=True,timeout=300) as r:
  r.raise_for_status()
  for x in r.iter_content(None):
   if x: marks.append(round(time.perf_counter()-t,4)); chunks.append(x)
 end=time.perf_counter(); data=b''.join(chunks); a=np.frombuffer(data,dtype='<i2').astype(float)/32768
 print(json.dumps(dict(i=i,start=t,end=end,ttfa=marks[0],chunks=marks,elapsed=end-t,seconds=len(data)/192000,rms=np.sqrt(np.mean(a*a)),clip=np.mean(abs(a)>.999))),flush=True)
 assert len(data)%30720==0 and any(data)
 if tag=='listen':
  with wave.open('eager.wav','wb') as f:f.setparams((2,2,48000,0,'NONE','NONE'));f.writeframes(data)
 return t,end,len(data)/192000
with ThreadPoolExecutor(n) as pool: rows=list(pool.map(run,range(n)))
elapsed=max(x[1] for x in rows)-min(x[0] for x in rows)
print('wall',elapsed,'throughput',sum(x[2] for x in rows)/elapsed)
