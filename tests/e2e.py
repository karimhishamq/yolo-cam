"""E2E + benchmark through the detector WebSocket (/api/detect/ws).
Usage: python e2e.py <detector-port> [image.jpg]   (needs: pip install websockets)"""
import asyncio, io, json, sys, time, urllib.request
import websockets

port = sys.argv[1]  # "host:port" or just port (=> localhost)
hostport = port if ":" in port else f"localhost:{port}"
if len(sys.argv) > 2:
    data = open(sys.argv[2], "rb").read()
else:
    data = urllib.request.urlopen("https://ultralytics.com/images/bus.jpg").read()


async def main():
    async with websockets.connect(f"ws://{hostport}/api/detect/ws", max_size=None) as ws:
        for mode in ("fast", "accurate"):
            await ws.send(json.dumps({"type": "config", "model": mode, "conf": 0.35}))
            await ws.send(data); r = json.loads(await ws.recv())
            assert r["model"] == mode
            print(mode, "image", r["w"], "x", r["h"], "ms", r["ms"])
            for d in r["dets"]:
                assert 0 <= d["x1"] < d["x2"] <= r["w"] and 0 <= d["y1"] < d["y2"] <= r["h"]
                print("  ", d["name"], d["conf"], [d["x1"], d["y1"], d["x2"], d["y2"]])
            t0 = time.perf_counter(); ms = []
            for _ in range(30):
                await ws.send(data); ms.append(json.loads(await ws.recv())["ms"])
            el = time.perf_counter() - t0
            print(f"BENCH {mode}: avg inference {sum(ms)/len(ms):.1f} ms, round-trip fps {30/el:.1f}")

asyncio.run(main())
