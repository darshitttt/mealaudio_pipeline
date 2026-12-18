"""List VoxCeleb1 dev utterances (test speakers id10270-id10309 excluded) -> csv(path,speaker).

  python -m mealaudio.speaker.prepare_voxceleb --root /data/VoxCeleb1 --out data/speaker/voxceleb1_dev.csv
Expected layout: <root>/wav/idXXXXX/<video>/<utt>.wav   (or <root>/idXXXXX/... ; `wav/` is optional)
"""
import argparse
import csv
import glob
import os


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--veri_test", default=None, help="optional veri_test.txt: its speakers are also excluded")
    a = ap.parse_args(argv)
    base = os.path.join(a.root, "wav") if os.path.isdir(os.path.join(a.root, "wav")) else a.root
    test_spk = {f"id{n}" for n in range(10270, 10310)}
    if a.veri_test:
        for l in open(a.veri_test):
            for p in l.split()[1:]:
                test_spk.add(p.split("/")[0])
    rows = []
    for spk in sorted(os.listdir(base)):
        if not spk.startswith("id") or spk in test_spk:
            continue
        for p in glob.glob(os.path.join(base, spk, "*", "*.wav")):
            rows.append((p, spk))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "speaker"])
        w.writerows(rows)
    print(f"{len(rows)} utterances, {len({s for _, s in rows})} speakers -> {a.out}")


if __name__ == "__main__":
    main()
