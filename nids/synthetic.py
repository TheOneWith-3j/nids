"""Synthetic stand-in for CIC-IDS2017 -- FOR TESTING / DEMO ONLY.

It reproduces the *format* of the real CSVs (78 CICFlowMeter columns with
leading-space headers, identifier columns, inf/NaN values, duplicates, several
attack labels) so the whole pipeline can be exercised without the 1+ GB
download. Class overlap is injected so results are not trivially perfect, but
the numbers it produces say NOTHING about real network traffic.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .columns import FEATURE_COLUMNS

# (log-mean, log-sigma) of lognormal draws for the core behaviours of each class
PROFILES = {
    "BENIGN":                 dict(dur=(11.0, 2.5), fwd=(1.3, 1.0), bwd=(1.3, 1.0), fl=(4.5, 1.2), bl=(5.5, 1.5), iat=(10.0, 2.5), syn=0.15, win=(8.5, 1.5)),
    "DoS Hulk":               dict(dur=(11.8, 1.8), fwd=(1.9, 0.8), bwd=(1.0, 0.8), fl=(5.0, 0.8), bl=(6.8, 0.8), iat=(11.0, 2.0), syn=0.05, win=(8.0, 1.2)),
    "DDoS":                   dict(dur=(10.5, 1.5), fwd=(1.6, 0.6), bwd=(1.2, 0.6), fl=(4.0, 0.7), bl=(6.0, 0.9), iat=(10.0, 1.5), syn=0.10, win=(8.2, 1.0)),
    "PortScan":               dict(dur=(3.5, 1.0),  fwd=(0.3, 0.3), bwd=(0.2, 0.3), fl=(1.0, 0.6), bl=(0.8, 0.6), iat=(3.0, 0.9),  syn=0.90, win=(7.0, 0.8)),
    "FTP-Patator":            dict(dur=(10.5, 1.2), fwd=(1.8, 0.5), bwd=(1.8, 0.5), fl=(2.5, 0.5), bl=(3.0, 0.6), iat=(9.0, 1.0),  syn=0.10, win=(8.4, 0.8)),
    "SSH-Patator":            dict(dur=(12.0, 1.0), fwd=(2.5, 0.5), bwd=(2.4, 0.5), fl=(3.0, 0.5), bl=(3.5, 0.6), iat=(10.0, 1.0), syn=0.10, win=(8.4, 0.8)),
    "Web Attack - Brute Force": dict(dur=(12.5, 1.0), fwd=(2.0, 0.5), bwd=(2.0, 0.6), fl=(4.8, 0.7), bl=(6.0, 0.9), iat=(11.0, 1.2), syn=0.10, win=(8.6, 0.8)),
    "Bot":                    dict(dur=(11.5, 1.5), fwd=(1.5, 0.6), bwd=(1.4, 0.6), fl=(3.8, 0.8), bl=(4.8, 0.9), iat=(10.5, 1.5), syn=0.12, win=(8.3, 1.2)),
}
PORTS = {
    "BENIGN": ([80, 443, 53, 8080, 22, 123, 445, 3389, 8443], [.25, .35, .2, .04, .03, .05, .03, .03, .02]),
    "DoS Hulk": ([80], [1.0]), "DDoS": ([80, 443], [.8, .2]),
    "FTP-Patator": ([21], [1.0]), "SSH-Patator": ([22], [1.0]),
    "Web Attack - Brute Force": ([80], [1.0]), "Bot": ([8080, 443, 80], [.6, .2, .2]),
}
# relative class frequencies (benign-dominated, like the real dataset)
CLASS_SHARE = {
    "BENIGN": 0.80, "DoS Hulk": 0.06, "DDoS": 0.05, "PortScan": 0.04,
    "FTP-Patator": 0.015, "SSH-Patator": 0.015, "Web Attack - Brute Force": 0.01, "Bot": 0.01,
}


def _gen_class(rng, label, n):
    p = PROFILES[label]
    # baseline: every column gets noise, core columns overwritten below
    d = {c: rng.lognormal(2.0, 2.0, n) for c in FEATURE_COLUMNS}
    dur = rng.lognormal(*p["dur"], n)
    fwd = np.ceil(rng.lognormal(*p["fwd"], n))
    bwd = np.ceil(rng.lognormal(*p["bwd"], n))
    fl = rng.lognormal(*p["fl"], n)
    bl = rng.lognormal(*p["bl"], n)
    iat = rng.lognormal(*p["iat"], n)
    # ~0.3 % zero-duration flows -> division by zero -> inf/NaN, as in the real data
    dur[rng.random(n) < 0.003] = 0.0
    secs = dur / 1e6
    with np.errstate(divide="ignore", invalid="ignore"):
        if label == "PortScan":
            ports = rng.integers(1, 65535, n)
        else:
            ports = rng.choice(PORTS[label][0], size=n, p=PORTS[label][1])
        d["Destination Port"] = ports
        d["Flow Duration"] = dur
        d["Total Fwd Packets"] = fwd
        d["Total Backward Packets"] = bwd
        d["Total Length of Fwd Packets"] = fwd * fl
        d["Total Length of Bwd Packets"] = bwd * bl
        d["Fwd Packet Length Mean"] = fl
        d["Bwd Packet Length Mean"] = bl
        d["Fwd Packet Length Max"] = fl * rng.uniform(1.0, 2.5, n)
        d["Bwd Packet Length Max"] = bl * rng.uniform(1.0, 2.5, n)
        d["Flow Bytes/s"] = (fwd * fl + bwd * bl) / secs
        d["Flow Packets/s"] = (fwd + bwd) / secs
        d["Fwd Packets/s"] = fwd / secs
        d["Bwd Packets/s"] = bwd / secs
        d["Flow IAT Mean"] = iat
        d["Fwd IAT Mean"] = iat * rng.uniform(0.8, 1.6, n)
        d["Average Packet Size"] = (fwd * fl + bwd * bl) / (fwd + bwd)
        d["SYN Flag Count"] = (rng.random(n) < p["syn"]).astype(float)
        d["ACK Flag Count"] = (rng.random(n) < 0.7).astype(float)
        d["PSH Flag Count"] = (rng.random(n) < 0.4).astype(float)
        d["Init_Win_bytes_forward"] = rng.lognormal(*p["win"], n)
        d["min_seg_size_forward"] = rng.choice([20, 32, 40], size=n)
    df = pd.DataFrame(d)
    df["Label"] = label
    return df


def generate_synthetic(out_dir, n_rows: int = 40000, seed: int = 42, n_files: int = 4):
    """Write `n_files` CSVs mimicking the 'TrafficLabelling' layout to `out_dir`."""
    rng = np.random.default_rng(seed)
    parts = []
    labels = list(CLASS_SHARE)
    attack_labels = [label for label in labels if label != "BENIGN"]
    for label, share in CLASS_SHARE.items():
        n = max(int(n_rows * share), 30)
        # class overlap: some attacks look benign, a few benign look like attacks
        n_mimic = int(n * (0.08 if label != "BENIGN" else 0.02))
        parts.append(_gen_class(rng, label, n - n_mimic))
        if n_mimic:
            mimic = "BENIGN" if label != "BENIGN" else rng.choice(attack_labels)
            m = _gen_class(rng, mimic, n_mimic)
            m["Label"] = label
            parts.append(m)
    df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed)

    n = len(df)
    src = rng.integers(2, 250, n)
    dst = rng.integers(2, 250, n)
    sport = rng.integers(1024, 65535, n)
    df.insert(0, "Flow ID", [f"192.168.10.{d}-172.16.0.{s}-{p}-{q}-6" for d, s, p, q in zip(dst, src, sport, df["Destination Port"].astype(int))])
    df.insert(1, "Source IP", [f"172.16.0.{s}" for s in src])
    df.insert(2, "Source Port", sport)
    df.insert(3, "Destination IP", [f"192.168.10.{d}" for d in dst])
    df["Timestamp"] = pd.Timestamp("2017-07-05 09:00") + pd.to_timedelta(rng.integers(0, 8 * 3600, n), unit="s")

    # ~1 % exact duplicates, as in the real data
    df = pd.concat([df, df.sample(frac=0.01, random_state=seed)], ignore_index=True)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.csv"):
        old.unlink()
    df.columns = [c if c in ("Flow ID",) else " " + c for c in df.columns]  # leading spaces
    for i, chunk in enumerate(np.array_split(np.arange(len(df)), n_files), start=1):
        df.iloc[chunk].to_csv(out_dir / f"synthetic_day{i}.csv", index=False)
    return out_dir
