"""Public regression datasets.  DEVELOPMENT: 8 development datasets.  GROUP_A: 16 benchmark datasets that contribute to model selection.  GROUP_B: 12 benchmark datasets that measure generalization."""

import os, io, zipfile, numpy as np, pandas as pd, requests

ROOT = os.environ.get("WEIGHING_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
os.makedirs(ROOT, exist_ok=True)


def _get(url, name):
    f = os.path.join(ROOT, name)
    if not os.path.exists(f):
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        open(f, "wb").write(r.content)
    return f


def pmlb(name):
    d = pd.read_csv(
        _get(
            f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{name}/{name}.tsv.gz",
            f"{name}.tsv.gz",
        ),
        sep="\t",
    )
    return d.drop(columns="target").values.astype(float), d["target"].values.astype(float)


def uci(name):
    d = pd.read_csv(
        _get(
            f"https://raw.githubusercontent.com/treforevans/uci_datasets/master/uci_datasets/{name}/data.csv.gz",
            f"uci_{name}.csv.gz",
        ),
        header=None,
    ).values.astype(float)
    return d[:, :-1], d[:, -1]


def ccpp():
    f = os.path.join(ROOT, "ccpp.npz")
    if not os.path.exists(f):
        z = zipfile.ZipFile(
            _get("https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip", "ccpp.zip")
        )
        d = pd.read_excel(io.BytesIO(z.read("CCPP/Folds5x2_pp.xlsx"))).values.astype(float)
        np.savez(f, d=d)
    d = np.load(f)["d"]
    return d[:, :-1], d[:, -1]


DEVELOPMENT = {
    "CPU activity": lambda: pmlb("197_cpu_act"),
    "House 8L": lambda: pmlb("218_house_8L"),
    "Puma 8NH": lambda: pmlb("225_puma8NH"),
    "MV": lambda: pmlb("344_mv"),
    "Houses": lambda: pmlb("537_houses"),
    "Friedman": lambda: pmlb("564_fried"),
    "Wind": lambda: pmlb("503_wind"),
    "Pollen": lambda: pmlb("529_pollen"),
}
GROUP_A = {
    "Power plant": ccpp,
    "Concrete": lambda: uci("concrete"),
    "Airfoil noise": lambda: uci("airfoil"),
    "Protein": lambda: uci("protein"),
    "Wine": lambda: uci("wine"),
    "Parkinson's": lambda: uci("parkinsons"),
    "Smart home": lambda: uci("sml"),
    "Gamer skill": lambda: uci("skillcraft"),
    "Elevators": lambda: uci("elevators"),
    "Kegg network": lambda: uci("keggdirected"),
    "Robot arm": lambda: uci("kin40k"),
    "Puma 32nm": lambda: uci("pumadyn32nm"),
    "Telecom pole": lambda: pmlb("201_pol"),
    "2D planes": lambda: pmlb("215_2dplanes"),
    "House 16H": lambda: pmlb("574_house_16H"),
    "Satellite": lambda: pmlb("294_satellite_image"),
}


def _csv(zip_, url, inner, **k):
    return pd.read_csv(
        io.BytesIO(
            zipfile.ZipFile(_get("https://archive.ics.uci.edu/static/public/" + url, zip_)).read(inner)
        ),
        **k,
    )


def abalone():
    d = _csv("abalone.zip", "1/abalone.zip", "abalone.data", header=None)
    return np.c_[d[0] == "M", d[0] == "F", d.iloc[:, 1:8].values].astype(float), d[8].values.astype(float)


def superconductor():
    d = _csv("superc.zip", "464/superconductivty+data.zip", "train.csv")
    return d.iloc[:, :-1].values.astype(float), d.iloc[:, -1].values.astype(float)


def turbine():
    d = pd.concat(
        [
            _csv("gast.zip", "551/gas+turbine+co+and+nox+emission+data+set.zip", f"gt_{y}.csv")
            for y in range(2011, 2016)
        ]
    )
    return d.drop(columns=["CO", "NOX"]).values.astype(float), d.NOX.values.astype(float)


def appliances():
    d = _csv("appl.zip", "374/appliances+energy+prediction.zip", "energydata_complete.csv")
    t = pd.to_datetime(d.date)
    return np.c_[
        d.drop(columns=["date", "Appliances", "rv1", "rv2"]).values, t.dt.hour, t.dt.dayofweek
    ].astype(float), d.Appliances.values.astype(float)


def seoul():
    d = _csv("seoul.zip", "560/seoul+bike+sharing+demand.zip", "SeoulBikeData.csv", encoding="latin1")
    return np.c_[
        d.iloc[:, 2:11].values.astype(float), pd.get_dummies(d.iloc[:, 11:14]).values.astype(float)
    ], d.iloc[:, 1].values.astype(float)


def ship():
    z = zipfile.ZipFile(
        _get(
            "https://archive.ics.uci.edu/static/public/316/condition+based+maintenance+of+naval+propulsion+plants.zip",
            "naval.zip",
        )
    )
    d = np.loadtxt(io.BytesIO(z.read("UCI CBM Dataset/data.txt")))
    return d[:, :16], d[:, 16]


def heating():
    d = (
        pd.read_excel(
            io.BytesIO(
                zipfile.ZipFile(
                    _get("https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip", "enb.zip")
                ).read("ENB2012_data.xlsx")
            )
        )
        .dropna(how="all")
        .iloc[:, :9]
        .dropna()
        .values.astype(float)
    )
    return d[:, :8], d[:, 8]


def grid():
    d = _csv("grid.zip", "471/electrical+grid+stability+simulated+data.zip", "Data_for_UCI_named.csv")
    return d.drop(columns=["stab", "stabf"]).values.astype(float), d.stab.values.astype(float)


def tetouan():
    z = zipfile.ZipFile(
        _get(
            "https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip",
            "tetouan.zip",
        )
    )
    d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
    t = pd.to_datetime(d.iloc[:, 0])
    return np.c_[d.iloc[:, 1:6].values, t.dt.hour, t.dt.dayofweek, t.dt.month].astype(float), d.iloc[
        :, 6
    ].values.astype(float)


def forecast():
    d = _csv(
        "biasc.zip",
        "514/bias+correction+of+numerical+prediction+model+temperature+forecast.zip",
        "Bias_correction_ucl.csv",
    ).dropna()
    return d.drop(columns=["Date", "Next_Tmax", "Next_Tmin"]).values.astype(float), d.Next_Tmax.values.astype(
        float
    )


def kin8nm():
    d = np.loadtxt(
        _get(
            "https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/kin8nm/data/data.txt",
            "kin8nm.txt",
        )
    )
    return d[:, :-1], d[:, -1]


GROUP_B = {
    "Abalone": abalone,
    "Superconductor": superconductor,
    "Gas turbine": turbine,
    "Appliances": appliances,
    "Seoul bikes": seoul,
    "Ship propulsion": ship,
    "Heating load": heating,
    "Power grid": grid,
    "City power": tetouan,
    "Forecast": forecast,
    "Robot reach": kin8nm,
    "Gas sensors": lambda: uci("gas"),
}
ALL = {**DEVELOPMENT, **GROUP_A, **GROUP_B}


def task(name, seed, n=1500, nt=1000):
    """scaled inputs and labels of one random split: n examples for measurement and nt others for evaluation"""
    X, y = ALL[name]()
    N = len(y)
    n = min(n, int(0.66 * N))
    nt = min(nt, N - n)
    p = np.random.default_rng(seed).permutation(N)[: n + nt]
    X, y = X[p], y[p]
    X = X[:, X.std(0) > 1e-9]
    X = np.clip((X - X.mean(0)) / X.std(0), -4, 4)
    y = np.clip((y - y.mean()) / y.std(), -4, 4)
    return X[:n], y[:n], X[n:], y[n:]
