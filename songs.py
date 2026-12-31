import time,os,sys,threading,wave,requests,json,numpy as np
from concurrent.futures import ThreadPoolExecutor
songs=[
("01-paper-boats","Mandarin acoustic folk, warm male voice, fingerpicked guitar, soft cello, 90 BPM, vocals from the first bar","""[verse]
我把纸船放进小河
它带着红色的邮戳
桥下的风轻轻问我
你要把信寄给哪个
[chorus]
顺着水呀慢慢走
过了石桥向左拐
有个扎着辫子的女孩
还在等那封信来"""),
("02-night-bus","English disco funk, bright female lead vocal, syncopated electric bass, dry claps, crisp rhythm guitar, 116 BPM","""[verse]
Last bus rolling down the avenue
I got a paper ticket torn in two
The driver taps a beat against the wheel
I kick the floor with my silver heels
[chorus]
Take the long way home tonight
Turn the corners into light
Let the city sing along
Every stop another song"""),
("03-orange-soda","Mandarin female vocal, sparkling city pop, electric piano, catchy vocal hook, bright summer groove, 104 BPM","""[verse]
橘子汽水冒着泡
你把冰块偷偷倒
午后的蝉没完没了
我一抬头你在笑
[chorus]
夏天是一颗糖
融化在你的手掌
我把单车停在老地方
等你一起追夕阳"""),
("04-radio-tower","English alternative rock, gritty male lead, distorted guitars, punchy live drums, big anthemic chorus, 130 BPM","""[verse]
I climbed the hill with a broken wire
Above the town and the factory fire
A little red light was blinking slow
I tuned the dial to the world below
[chorus]
Can you hear me from the tower
Can you hear me through the rain
Turn it up and give it power
Let the signal rise again""")]
n=4
budget=200
bar=threading.Barrier(n)
def run(i):
 name,style,words=songs[i]
 p=dict(model=os.environ['M'],input=words,instructions=style,stream=True,stream_format='audio',response_format='pcm',seed=420+i,extra_params={'cot':False},max_new_tokens=budget)
 json.dump(p,open(name+'.json','w'),ensure_ascii=False,indent=2)
 bar.wait(); t=time.perf_counter(); chunks=[]; marks=[]
 with requests.post("http://127.0.0.1:45793/v1/audio/speech",json=p,stream=True,timeout=300) as r:
  r.raise_for_status()
  for x in r.iter_content(None):
   if x: marks.append(round(time.perf_counter()-t,4)); chunks.append(x)
 end=time.perf_counter(); data=b''.join(chunks); a=np.frombuffer(data,dtype='<i2').astype(float)/32768
 print(json.dumps(dict(i=i,start=t,end=end,ttfa=marks[0],chunks=marks,elapsed=end-t,seconds=len(data)/192000,rms=np.sqrt(np.mean(a*a)),clip=np.mean(abs(a)>.999))),flush=True)
 assert len(data)%30720==0 and any(data)
 if data:
  with wave.open(name+'.wav','wb') as f:f.setparams((2,2,48000,0,'NONE','NONE'));f.writeframes(data)
 return t,end,len(data)/192000
with ThreadPoolExecutor(n) as pool: rows=list(pool.map(run,range(n)))
elapsed=max(x[1] for x in rows)-min(x[0] for x in rows)
print('wall',elapsed,'throughput',sum(x[2] for x in rows)/elapsed)
