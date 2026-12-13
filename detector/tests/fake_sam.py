"""Stands in for app.sam_server: ready line, then one JSON reply per request line."""
import json, sys
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    if r.get("op") == "quit":
        break
    p = r["points"][0] if r.get("points") else {"x": 100, "y": 100}
    poly = [[p["x"] - 20, p["y"] - 30], [p["x"] + 20, p["y"] - 30], [p["x"] + 20, p["y"] + 30], [p["x"] - 20, p["y"] + 30]]
    print(json.dumps({"id": r["id"], "ok": True, "polygon": poly, "bbox": [poly[0][0], poly[0][1], poly[2][0], poly[2][1]],
                      "area": 2400.0, "multi_blob": False, "preview": "data:image/jpeg;base64,AAAA", "ms": 3}), flush=True)
