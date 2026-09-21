import sys, time, json
import multiprocessing as mp
sys.path.insert(0, str(__file__ and "."))
from engine.compute import load_registry, compute_indicator

def try_tf(tf, q):
    try:
        rec = [r for r in load_registry(True) if r["name"] == "qqe"][0]
        t0 = time.time()
        compute_indicator(rec, {}, tf)
        q.put((tf, round(time.time() - t0, 1), None))
    except Exception as e:
        q.put((tf, None, str(e)[:120]))

if __name__ == "__main__":
    for tf in [1, 3, 5, 10, 20]:
        q = mp.Queue()
        p = mp.Process(target=try_tf, args=(tf, q))
        p.start(); p.join(45)
        if p.is_alive():
            p.terminate(); print(f"tf={tf}: HANG >45s", flush=True)
        else:
            print(f"tf={tf}:", q.get() if not q.empty() else "crashed", flush=True)
