import asyncio,json,sys,time
import cv2,websockets
# usage: rec.py video start dur model out [url] ; frame = video time following wall clock (like a live camera)
vid,start,dur,model,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4],sys.argv[5]
url=sys.argv[6] if len(sys.argv)>6 else 'ws://detector:8765/api/detect/ws'
LOW=float(sys.argv[7]) if len(sys.argv)>7 else 0.15
cap=cv2.VideoCapture('/s/'+vid);fps=cap.get(5) or 25;n=int(cap.get(7))
async def main():
    rec=[]
    async with websockets.connect(url,max_size=2**24) as ws:
        await ws.send(json.dumps({'type':'config','model':model,'conf':LOW,'exclude':[]}))
        t0=time.time()
        while time.time()-t0<dur:
            el=time.time()-t0
            idx=int((start+el)*fps)%n
            cap.set(1,idx);ok,f=cap.read()
            if not ok: continue
            h,w=f.shape[:2];s=min(1,640/max(h,w))
            if s<1: f=cv2.resize(f,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
            ok,jb=cv2.imencode('.jpg',f,[cv2.IMWRITE_JPEG_QUALITY,70])
            ts=time.time()-t0
            await ws.send(jb.tobytes());m=json.loads(await ws.recv())
            if 'error' in m: print(m);continue
            rec.append({'t':round((time.time()-t0)*1000,1),'vt':round(start+el,3),'r':m})
    meta={'video':vid,'model':model,'low':LOW,'fps':fps}
    json.dump({'meta':meta,'frames':rec},open(out,'w'),separators=(',',':'))
    print(out,len(rec),'frames', round(len(rec)/dur,1),'fps')
asyncio.run(main())
