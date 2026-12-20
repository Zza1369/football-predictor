import io
import os
import json
import glob
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

warnings.filterwarnings("ignore")

LOCAL_CSV = "fd_with_xg_2526.csv"
FIXTURES_CSV = "fixtures.csv"
INJURIES_CSV = "injuries.csv"
SEASON_2627 = "2627"
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

ODDS_API_KEY = os.environ.get("ODDS_API_KEY")

API_LEAGUES = {
    "soccer_epl": "E0", "soccer_spain_la_liga": "SP1", "soccer_germany_bundesliga": "D1",
    "soccer_italy_serie_a": "I1", "soccer_france_ligue_one": "F1", "soccer_uefa_champs_league": "CL",
    "soccer_uefa_europa_league": "EL", "soccer_uefa_europa_conference_league": "ECL"
}

LEAGUE_NAMES = {
    "E0": "英超", "SP1": "西甲", "D1": "德甲", "I1": "意甲", "F1": "法甲",
    "E1": "英冠", "CL": "欧冠", "EL": "欧罗巴", "ECL": "欧协联"
}

MAX_GOALS = 8
WEIGHT_A = 0.5
WEIGHT_B = 0.8

# 联赛基因：总进球偏移（用于无盘口/盘口融合先验）
LEAGUE_TOTAL_ADJ = {
    "E0": 0.05,
    "SP1": -0.25,
    "D1": 0.20,
    "I1": 0.10,
    "F1": 0.0,
}

# 联赛基因：大球占比（用于尾部膨胀触发）
LEAGUE_OVER25_GENE = {
    "E0": 0.586,
    "SP1": 0.358,
    "D1": 0.678,
    "I1": 0.644,
    "F1": 0.489,
}

EN_TO_CN = {
    "Man United": "曼联", "Man City": "曼城", "Liverpool": "利物浦", "Arsenal": "阿森纳", "Chelsea": "切尔西",
    "Tottenham": "热刺", "Newcastle": "纽卡", "Aston Villa": "阿斯顿维拉", "Brighton": "布莱顿",
    "West Ham": "西汉姆联", "Crystal Palace": "水晶宫", "Wolves": "狼队", "Bournemouth": "伯恩茅斯",
    "Fulham": "富勒姆", "Everton": "埃弗顿", "Brentford": "布伦特福德", "Nott'm Forest": "诺丁汉森林",
    "Leicester": "莱斯特城", "Ipswich": "伊普斯维奇", "Southampton": "南安普顿",
    "Leeds": "利兹联", "Sunderland": "桑德兰", "Burnley": "伯恩利", "Sheffield United": "谢菲联",
    "Coventry": "考文垂", "Hull": "赫尔城",
    "Real Madrid": "皇马", "Barcelona": "巴萨", "Ath Madrid": "马竞", "Ath Bilbao": "毕尔巴鄂竞技",
    "Sociedad": "皇家社会", "Betis": "皇家贝蒂斯", "Villarreal": "比利亚雷亚尔", "Valencia": "瓦伦西亚",
    "Girona": "赫罗纳", "Celta": "塞尔塔", "Vallecano": "巴列卡诺", "Osasuna": "奥萨苏纳",
    "Mallorca": "马洛卡", "Getafe": "赫塔菲", "Alaves": "阿拉维斯", "Las Palmas": "拉斯帕尔马斯",
    "Leganes": "莱加内斯", "Valladolid": "巴拉多利德", "Espanol": "西班牙人", "Sevilla": "塞维利亚",
    "Oviedo": "奥维耶多", "Levante": "莱万特", "Malaga": "马拉加", "Racing Santander": "桑坦德",
    "Bayern Munich": "拜仁", "Leverkusen": "勒沃库森", "Bayer Leverkusen": "勒沃库森",
    "Dortmund": "多特蒙德", "RB Leipzig": "莱比锡红牛", "Eintracht Frankfurt": "法兰克福",
    "Stuttgart": "斯图加特", "Freiburg": "弗莱堡", "Wolfsburg": "沃尔夫斯堡", "Mainz": "美因茨",
    "Hoffenheim": "霍芬海姆", "Augsburg": "奥格斯堡", "Werder Bremen": "不莱梅",
    "Union Berlin": "柏林联合", "M'gladbach": "门兴", "St Pauli": "圣保利",
    "Heidenheim": "海登海姆", "Holstein Kiel": "荷尔斯泰因基尔", "Bochum": "波鸿",
    "Hamburg": "汉堡", "FC Koln": "科隆", "Elversberg": "埃沃斯堡", "Schalke 04": "沙尔克04",
    "Inter": "国米", "Milan": "AC米兰", "AC Milan": "AC米兰", "Juventus": "尤文图斯",
    "Napoli": "那不勒斯", "Roma": "罗马", "Lazio": "拉齐奥", "Atalanta": "亚特兰大",
    "Fiorentina": "佛罗伦萨", "Bologna": "博洛尼亚", "Torino": "都灵", "Udinese": "乌迪内斯",
    "Genoa": "热那亚", "Cagliari": "卡利亚里", "Lecce": "莱切", "Verona": "维罗纳",
    "Empoli": "恩波利", "Parma": "帕尔马", "Como": "科莫", "Venezia": "威尼斯", "Monza": "蒙扎",
    "Paris SG": "巴黎圣日耳曼", "PSG": "巴黎圣日耳曼", "Monaco": "摩纳哥", "Marseille": "马赛",
    "Lille": "里尔", "Lyon": "里昂", "Nice": "尼斯", "Lens": "朗斯", "Rennes": "雷恩",
    "Strasbourg": "斯特拉斯堡", "Brest": "布雷斯特", "Toulouse": "图卢兹",
    "Montpellier": "蒙彼利埃", "Nantes": "南特", "Reims": "兰斯", "Auxerre": "欧塞尔",
    "Angers": "昂热", "Le Havre": "勒阿弗尔", "St Etienne": "圣埃蒂安", "Metz": "梅斯",
    "Lorient": "洛里昂", "Paris FC": "巴黎FC", "Nancy": "南锡",
    "Benfica": "本菲卡", "Porto": "波尔图", "Sporting CP": "葡萄牙体育", "Ajax": "阿贾克斯",
    "PSV Eindhoven": "埃因霍温", "Feyenoord": "费耶诺德", "Celtic": "凯尔特人",
    "Galatasaray": "加拉塔萨雷", "Club Brugge": "布鲁日", "Red Star Belgrade": "贝尔格莱德红星",
    "Shakhtar Donetsk": "顿涅茨克矿工", "Atletico Madrid": "马竞"
}
CN_TO_EN = {v: k for k, v in EN_TO_CN.items()}

def translate_to_en(name):
    return CN_TO_EN.get(str(name).strip(), str(name).strip())

def translate_to_cn(name):
    return EN_TO_CN.get(str(name).strip(), str(name).strip())

def fuzzy_match(name, team_list):
    if name in team_list:
        return name
    for t in team_list:
        if name in t or t in name:
            return t
    return name

def load_injuries():
    injuries = {}
    try:
        df = pd.read_csv(INJURIES_CSV, encoding="utf-8-sig")
        has_new = "attack_mult" in df.columns and "defense_mult" in df.columns
        for _, row in df.iterrows():
            team = str(row["team"]).strip()
            if not team:
                continue
            if has_new:
                atk = float(row["attack_mult"]) if pd.notna(row.get("attack_mult")) else 1.0
                dfn = float(row["defense_mult"]) if pd.notna(row.get("defense_mult")) else 1.0
            else:
                lv = int(row["impact_level"]) if pd.notna(row.get("impact_level")) else 1
                if lv == 1:
                    atk, dfn = 0.95, 1.05
                elif lv == 2:
                    atk, dfn = 0.85, 1.15
                elif lv >= 3:
                    atk, dfn = 0.75, 1.25
                else:
                    atk, dfn = 1.0, 1.0
            injuries[team] = {"attack": atk, "defense": dfn}
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"伤停文件解析失败: {e}")
    return injuries

def get_inj(injuries, team_cn, team_en):
    return injuries.get(team_cn, injuries.get(team_en, {"attack": 1.0, "defense": 1.0}))

def _std(df):
    df = df.copy()
    rename_dict = {"HxG": "xg_home", "AxG": "xg_away"}
    df = df.rename(columns=rename_dict)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce").dt.normalize()
    df = df.dropna(subset=["date", "hg", "ag"])
    df["hg"] = df["hg"].astype(int)
    df["ag"] = df["ag"].astype(int)
    df["xg_home"] = pd.to_numeric(df.get("xg_home"), errors="coerce")
    df["xg_away"] = pd.to_numeric(df.get("xg_away"), errors="coerce")
    return df[["date", "home", "away", "hg", "ag", "xg_home", "xg_away"]]

def load_league(code):
    frames = []
    try:
        local = pd.read_csv(LOCAL_CSV, encoding="utf-8-sig")
        local = local[local["league"] == LEAGUE_NAMES.get(code, "")].copy()
        if len(local):
            frames.append(_std(local))
    except Exception:
        pass
    url = BASE_URL.format(season=SEASON_2627, league=code)
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        raw = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig", errors="replace")))
        raw = raw.rename(columns={"Date": "date", "HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg", "FTAG": "ag"})
        frames.append(_std(raw))
    except Exception:
        pass
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["date", "home", "away"], keep="last").sort_values("date").reset_index(drop=True)

def fetch_league_odds_cache(league_code):
    if not ODDS_API_KEY:
        return {}
    sport_key = next((k for k, v in API_LEAGUES.items() if v == league_code), None)
    if not sport_key:
        return {}
    params = {"apiKey": ODDS_API_KEY, "regions": "eu", "markets": "h2h,spreads,totals", "oddsFormat": "decimal"}
    cache = {}
    try:
        r = requests.get(f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/", params=params, timeout=15)
        if r.status_code != 200:
            return {}
        matches = r.json()
        for m in matches:
            h_full = m["home_team"]
            a_full = m["away_team"]
            res = {"h2h": {}, "spreads": {}, "totals": {}}
            for bookmaker in m.get("bookmakers", []):
                if bookmaker["key"] in ["pinnacle", "bet365"]:
                    for market in bookmaker.get("markets", []):
                        if market["key"] == "h2h":
                            for out in market["outcomes"]:
                                if out["name"] == h_full:
                                    res["h2h"]["h"] = out["price"]
                                elif out["name"] == a_full:
                                    res["h2h"]["a"] = out["price"]
                                elif out["name"] == "Draw":
                                    res["h2h"]["d"] = out["price"]
                        elif market["key"] == "spreads":
                            for out in market["outcomes"]:
                                if out["name"] == h_full:
                                    res["spreads"]["h"] = out["point"]
                                elif out["name"] == a_full:
                                    res["spreads"]["a"] = out["point"]
                        elif market["key"] == "totals":
                            res["totals"]["line"] = market["outcomes"][0].get("point")
                    if res["h2h"]:
                        break
            cache[f"{h_full}||{a_full}"] = res
    except Exception:
        pass
    return cache

def poisson_deviance(y, mu):
    term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2 * (term - (y - mu))

def rho_correction(hg, ag, lh, la, rho):
    if hg == 0 and ag == 0:
        return 1 - lh * la * rho
    if hg == 0 and ag == 1:
        return 1 + lh * rho
    if hg == 1 and ag == 0:
        return 1 + la * rho
    if hg == 1 and ag == 1:
        return 1 - rho
    return 1.0

def build_grid(lh, la, rho, max_goals=MAX_GOALS):
    g = np.zeros((max_goals + 1, max_goals + 1))
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            p = poisson.pmf(h, lh) * poisson.pmf(a, la)
            p *= rho_correction(h, a, lh, la, rho)
            g[h, a] = p
    g = np.clip(g, 0, None)
    g /= g.sum()
    return g

def rescale_grid_by_result(g, hw, dr, aw):
    n = g.shape[0]
    old_hw = float(np.tril(g, -1).sum())
    old_dr = float(np.trace(g))
    old_aw = float(np.triu(g, 1).sum())
    g2 = g.copy()
    if old_hw > 0:
        g2[np.tril_indices(n, -1)] *= hw / old_hw
    if old_dr > 0:
        g2[np.diag_indices(n)] *= dr / old_dr
    if old_aw > 0:
        g2[np.triu_indices(n, 1)] *= aw / old_aw
    g2 = np.clip(g2, 0, None)
    s = g2.sum()
    if s > 0:
        g2 /= s
    return g2

def total_goals_distribution(g):
    dist = {}
    n = g.shape[0]
    for tg in range(0, 7):
        dist[tg] = float(sum(g[h, a] for h in range(n) for a in range(n) if h + a == tg))
    dist["7+"] = float(sum(g[h, a] for h in range(n) for a in range(n) if h + a >= 7))
    return dist

def pick_total_goals(dist, top_n=3):
    items = sorted(dist.items(), key=lambda x: x[1], reverse=True)
    return [k for k, _ in items[:top_n]], items

def format_total_picks(dist, picks):
    parts = []
    for k in picks:
        label = "7+球" if str(k).endswith("+") else f"{k}球"
        parts.append(f"{label}({dist[k]:.0%})")
    return " / ".join(parts)

def fuse_total_and_rebuild(lh, la, rho, code, mkt_total):
    total_model = lh + la + LEAGUE_TOTAL_ADJ.get(code, 0.0)
    if mkt_total is not None:
        total_fused = 0.4 * total_model + 0.6 * float(mkt_total)
    else:
        total_fused = total_model
    spread_goals = lh - la
    lh_f = (total_fused + spread_goals) / 2.0
    la_f = (total_fused - spread_goals) / 2.0
    if lh_f < 0.15:
        lh_f = 0.15
        la_f = max(0.15, total_fused - lh_f)
    if la_f < 0.15:
        la_f = 0.15
        lh_f = max(0.15, total_fused - la_f)
    g = build_grid(lh_f, la_f, rho)
    return g, lh_f, la_f, total_fused

def inflate_tail(g, high_tail_risk, total_fused, code):
    need = high_tail_risk or total_fused >= 2.8 or LEAGUE_OVER25_GENE.get(code, 0.0) >= 0.60
    if not need:
        return g
    g2 = g.copy()
    n = g2.shape[0]
    for h in range(n):
        for a in range(n):
            tg = h + a
            if tg >= 5:
                boost = 1.0 + 0.18 * min(tg - 4, 4)
                g2[h, a] *= boost
    g2 = np.clip(g2, 0, None)
    s = g2.sum()
    if s > 0:
        g2 /= s
    return g2

class DixonColes:
    def __init__(self, xi=0.0050, use_xg=True):
        self.xi = xi
        self.use_xg = use_xg

    def _unpack(self, p, n):
        return p[:n], p[n:2*n], p[2*n:3*n], p[3*n:4*n], p[4*n]

    def _loss(self, p, df, n, w):
        ah, aa, dh, da, h_adv = self._unpack(p, n)
        hi, ai = df["home_idx"].values, df["away_idx"].values
        lh = np.exp(ah[hi] - da[ai] + h_adv)
        la = np.exp(aa[ai] - dh[hi])
        if self.use_xg:
            loss = poisson_deviance(df["xg_home"].values, lh) + poisson_deviance(df["xg_away"].values, la)
        else:
            loss = -(poisson.logpmf(df["hg"].values, lh) + poisson.logpmf(df["ag"].values, la))
        reg = 0.01 * np.sum(p[:4*n] ** 2)
        return np.sum(w * loss) + reg

    def fit(self, df):
        df_fit_all = df.dropna(subset=["hg", "ag"]).copy()
        teams = sorted(set(df_fit_all["home"]) | set(df_fit_all["away"]))
        self._idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        df_fit_all["home_idx"] = df_fit_all["home"].map(self._idx)
        df_fit_all["away_idx"] = df_fit_all["away"].map(self._idx)
        days = (df_fit_all["date"].max() - df_fit_all["date"]).dt.days.values
        w = np.exp(-self.xi * days)
        if self.use_xg:
            mask = (df_fit_all["xg_home"].notna() & df_fit_all["xg_away"].notna()).values
            if mask.sum() / len(df_fit_all) < 0.5:
                self.use_xg = False
            else:
                df_fit = df_fit_all[mask].reset_index(drop=True)
                w_fit = w[mask]
        if not self.use_xg:
            df_fit = df_fit_all.reset_index(drop=True)
            w_fit = w
        x0 = np.concatenate([np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), [0.1]])
        res = minimize(self._loss, x0, args=(df_fit, n, w_fit), method="L-BFGS-B", options={"maxiter": 1000})
        self.ah, self.aa, self.dh, self.da, self.home_adv = self._unpack(res.x, n)
        self._fit_rho(df_fit_all, w)
        return self

    def _fit_rho(self, df, w):
        hi, ai = df["home_idx"].values, df["away_idx"].values
        hg, ag = df["hg"].values, df["ag"].values
        lh = np.exp(self.ah[hi] - self.da[ai] + self.home_adv)
        la = np.exp(self.aa[ai] - self.dh[hi])

        def nll(rho):
            t = np.ones_like(lh)
            m00 = (hg == 0) & (ag == 0)
            m01 = (hg == 0) & (ag == 1)
            m10 = (hg == 1) & (ag == 0)
            m11 = (hg == 1) & (ag == 1)
            t[m00] = 1 - lh[m00] * la[m00] * rho
            t[m01] = 1 + lh[m01] * rho
            t[m10] = 1 + la[m10] * rho
            t[m11] = 1 - rho
            t = np.clip(t, 1e-10, None)
            ll = poisson.logpmf(hg, lh) + poisson.logpmf(ag, la) + np.log(t)
            return -np.sum(w * ll)

        r = minimize_scalar(nll, bounds=(-0.2, 0.2), method="bounded")
        self.rho = float(r.x)

    def predict(self, home, away, rest_h=99, rest_a=99, away_streak_h=False, away_streak_a=False, max_goals=MAX_GOALS):
        hi, ai = self._idx[home], self._idx[away]
        lh = np.exp(self.ah[hi] - self.da[ai] + self.home_adv)
        la = np.exp(self.aa[ai] - self.dh[hi])
        if rest_h == 3:
            lh *= 0.90
        elif rest_h <= 2:
            lh *= 0.82
        if rest_a == 3:
            la *= 0.90
        elif rest_a <= 2:
            la *= 0.82
        if away_streak_h:
            lh *= 0.95
        if away_streak_a:
            la *= 0.95
        g = build_grid(lh, la, self.rho, max_goals)
        return g, lh, la

def parse_top_scores(s, k=5):
    res = []
    if pd.isna(s):
        return res
    for part in str(s).split(";"):
        part = part.strip()
        if not part:
            continue
        score = part.split(":")[0].strip()
        res.append(score)
        if len(res) >= k:
            break
    return res

def _trend(hist, total_rate):
    if len(hist) < 10:
        return "样本不足"
    recent = sum(hist[-10:]) / 10.0
    if recent < total_rate - 0.15:
        return "↓ 连降"
    if recent > total_rate + 0.15:
        return "↑ 回升"
    return "→ 持平"

def _mark(ok):
    if ok is None:
        return ""
    return "✅" if ok else "❌"

def get_performance_report(actual_results):
    pred_files = sorted(glob.glob("predictions_*.csv"))
    league_stats = {}
    league_match_stats = {}
    league_history = {}
    details = []
    seen_matches = set()

    for f in pred_files:
        date_str = f.replace("predictions_", "").replace(".csv", "")
        if date_str < "2026-11-06":
            continue
        try:
            pred_date = pd.to_datetime(date_str).normalize()
            df = pd.read_csv(f, encoding="utf-8-sig")
            if "message" in df.columns:
                continue
            for _, row in df.iterrows():
                lg_name = str(row.get("league", "未知")).strip()
                h_cn, a_cn = str(row["home"]).strip(), str(row["away"]).strip()
                h_en, a_en = translate_to_en(h_cn), translate_to_en(a_cn)
                key = f"{h_en}||{a_en}"
                if key not in actual_results:
                    continue

                cands = [
                    m for m in actual_results[key]
                    if pred_date <= m["date"] <= pred_date + pd.Timedelta(days=4)
                ]
                if not cands:
                    continue
                matched = sorted(cands, key=lambda x: x["date"])[0]
                match_key = f"{h_en}||{a_en}||{matched['date'].strftime('%Y-%m-%d')}"
                if match_key in seen_matches:
                    continue
                seen_matches.add(match_key)

                actual_h, actual_a = matched["hg"], matched["ag"]
                act_total = actual_h + actual_a
                act_res = "H" if actual_h > actual_a else ("D" if actual_h == actual_a else "A")

                scores_a = parse_top_scores(row.get("top_scores_A", row.get("top_scores", "")), 5)
                if not scores_a:
                    continue
                try:
                    pred_h_a, pred_a_a = map(int, scores_a[0].split("-"))
                except Exception:
                    continue
                pred_res_a = "H" if pred_h_a > pred_a_a else ("D" if pred_h_a == pred_a_a else "A")
                a_wl_ok = (act_res == pred_res_a)
                act_score_str = f"{actual_h}-{actual_a}"
                a_score_ok = (scores_a[0] == act_score_str)
                top3_ok = (act_score_str in scores_a[:3])
                top5_ok = (act_score_str in scores_a[:5])

                tg_pick_raw = row.get("total_goals_pick", "")
                tg_pick_list = []
                tg_ok = None
                if pd.notna(tg_pick_raw) and str(tg_pick_raw).strip():
                    tg_pick_list = [x.strip() for x in str(tg_pick_raw).split(";") if x.strip()]
                    act_tg_label = str(act_total) if act_total <= 6 else "7+"
                    tg_ok = act_tg_label in tg_pick_list

                ou_pick_raw = row.get("ou_pick", "")
                ou_pick = ""
                ou_ok = None
                if pd.notna(ou_pick_raw) and str(ou_pick_raw).strip() in ["大", "小"]:
                    ou_pick = str(ou_pick_raw).strip()
                    act_ou = "大" if act_total >= 3 else "小"
                    ou_ok = (ou_pick == act_ou)

                if lg_name not in league_stats:
                    league_stats[lg_name] = {
                        "total": 0, "wl": 0, "top1": 0, "top3": 0, "top5": 0,
                        "tg_total": 0, "tg_hit": 0, "ou_total": 0, "ou_hit": 0
                    }
                    league_history[lg_name] = {
                        "wl": [], "top1": [], "top3": [], "top5": [], "tg": [], "ou": []
                    }

                st = league_stats[lg_name]
                st["total"] += 1
                if a_wl_ok:
                    st["wl"] += 1
                if a_score_ok:
                    st["top1"] += 1
                if top3_ok:
                    st["top3"] += 1
                if top5_ok:
                    st["top5"] += 1
                if tg_ok is not None:
                    st["tg_total"] += 1
                    if tg_ok:
                        st["tg_hit"] += 1
                if ou_ok is not None:
                    st["ou_total"] += 1
                    if ou_ok:
                        st["ou_hit"] += 1

                h = league_history[lg_name]
                h["wl"].append(1 if a_wl_ok else 0)
                h["top1"].append(1 if a_score_ok else 0)
                h["top3"].append(1 if top3_ok else 0)
                h["top5"].append(1 if top5_ok else 0)
                if tg_ok is not None:
                    h["tg"].append(1 if tg_ok else 0)
                if ou_ok is not None:
                    h["ou"].append(1 if ou_ok else 0)

                act_draw = (actual_h == actual_a)
                act_over25 = (act_total >= 3)
                act_btts = (actual_h > 0 and actual_a > 0)
                if lg_name not in league_match_stats:
                    league_match_stats[lg_name] = {"total": 0, "draws": 0, "over25": 0, "btts": 0}
                ms = league_match_stats[lg_name]
                ms["total"] += 1
                if act_draw:
                    ms["draws"] += 1
                if act_over25:
                    ms["over25"] += 1
                if act_btts:
                    ms["btts"] += 1

                details.append({
                    "date": date_str,
                    "teams": f"{h_cn} vs {a_cn}",
                    "act": act_score_str,
                    "pred_a": scores_a[0],
                    "a_wl": a_wl_ok,
                    "a_sc": a_score_ok,
                    "top3": top3_ok,
                    "top5": top5_ok,
                    "tg_pick": "/".join(tg_pick_list) if tg_pick_list else "-",
                    "tg_ok": tg_ok,
                    "ou_pick": ou_pick if ou_pick else "-",
                    "ou_ok": ou_ok,
                })
        except Exception:
            pass

    md = "📊 历史战绩对比\n\n"
    if details:
        total = sum(s["total"] for s in league_stats.values())
        wl = sum(s["wl"] for s in league_stats.values())
        top1 = sum(s["top1"] for s in league_stats.values())
        top3 = sum(s["top3"] for s in league_stats.values())
        top5 = sum(s["top5"] for s in league_stats.values())
        tg_total = sum(s["tg_total"] for s in league_stats.values())
        tg_hit = sum(s["tg_hit"] for s in league_stats.values())
        ou_total = sum(s["ou_total"] for s in league_stats.values())
        ou_hit = sum(s["ou_hit"] for s in league_stats.values())

        md += f"总计结算 {total} 场 | 🎯 胜负(Top1): {wl/total:.1%} | ⚽ Top1比分: {top1/total:.1%} | Top3覆盖: {top3/total:.1%} | Top5覆盖: {top5/total:.1%}\n\n"
        if tg_total > 0:
            md += f"🥅 总进球Top3档命中: {tg_hit/tg_total:.1%} ({tg_total}场)"
        else:
            md += "🥅 总进球Top3档命中: -"
        if ou_total > 0:
            md += f" | 大小方向: {ou_hit/ou_total:.1%} ({ou_total}场)\n\n"
        else:
            md += " | 大小方向: -\n\n"

        md += "🏆 **各联赛战绩与趋势**\n\n"
        for lg, st in league_stats.items():
            if st["total"] <= 0:
                continue
            h = league_history[lg]
            wl_rate = st["wl"] / st["total"]
            top1_rate = st["top1"] / st["total"]
            top3_rate = st["top3"] / st["total"]
            top5_rate = st["top5"] / st["total"]
            wl_trend = _trend(h["wl"], wl_rate)
            top1_trend = _trend(h["top1"], top1_rate)
            tg_rate_str = f"{st['tg_hit']/st['tg_total']:.1%}" if st["tg_total"] > 0 else "-"
            ou_rate_str = f"{st['ou_hit']/st['ou_total']:.1%}" if st["ou_total"] > 0 else "-"
            md += (
                f"▪️ {lg}: {st['total']}场 | 胜负 {wl_rate:.1%}({wl_trend}) | "
                f"Top1 {top1_rate:.1%}({top1_trend}) | Top3 {top3_rate:.1%} | Top5 {top5_rate:.1%} | "
                f"总进球Top3 {tg_rate_str} | 大小 {ou_rate_str}\n\n"
            )

        md += "🧬 **各联赛比赛基因 (真实赛果统计)**\n\n"
        for lg, st in league_match_stats.items():
            if st["total"] <= 0:
                continue
            draw_rate = st["draws"] / st["total"]
            over_rate = st["over25"] / st["total"]
            btts_rate = st["btts"] / st["total"]
            md += f"▪️ {lg}: 平局 {draw_rate:.1%} | 大球 {over_rate:.1%} | 双方进 {btts_rate:.1%}\n\n"

        md += "近期明细 (最近5场):\n\n"
        for d in details[-5:]:
            md += (
                f"🔸 {d['teams']} (实际 {d['act']}) | Top1:{d['pred_a']} "
                f"胜负{_mark(d['a_wl'])} 比分{_mark(d['a_sc'])} | Top3{_mark(d['top3'])} Top5{_mark(d['top5'])} | "
                f"总进球推荐:{d['tg_pick']} {_mark(d['tg_ok'])} | 大小:{d['ou_pick']} {_mark(d['ou_ok'])}\n\n"
            )
    else:
        md += "暂无已完赛记录。\n\n"
    return md

def push_to_wechat(md_text):
    key = os.environ.get("SERVERCHAN_KEY")
    if not key:
        return
    try:
        requests.post(
            f"https://sctapi.ftqq.com/{key}.send",
            data={"title": f"⚽ 今日预测与战绩 {datetime.now().strftime('%m月%d日')}", "desp": md_text},
            timeout=10
        )
    except Exception as e:
        print(f"微信异常: {e}")

def main():
    try:
        fixtures = pd.read_csv(FIXTURES_CSV, encoding="utf-8-sig").dropna(subset=["league", "home", "away"])
    except Exception:
        return

    results, cache, fitted = [], {}, {}
    actual_results = {}
    injuries = load_injuries()

    for code in LEAGUE_NAMES.keys():
        try:
            df = load_league(code)
            if df is not None:
                for _, r in df.dropna(subset=["hg", "ag"]).iterrows():
                    key = f"{r['home']}||{r['away']}"
                    if key not in actual_results:
                        actual_results[key] = []
                    actual_results[key].append({"date": r["date"], "hg": int(r["hg"]), "ag": int(r["ag"])})
        except Exception:
            pass

    needed_leagues = set()
    for _, r in fixtures.iterrows():
        code = str(r["league"]).strip()
        if code in LEAGUE_NAMES:
            needed_leagues.add(code)

    league_odds_cache = {}
    for lg in needed_leagues:
        league_odds_cache[lg] = fetch_league_odds_cache(lg)

    md = f"⚽ 今日预测 ({datetime.now().strftime('%m-%d')})\n\n"

    for _, r in fixtures.iterrows():
        code = str(r["league"]).strip()
        if code not in LEAGUE_NAMES:
            continue
        h_en_raw, a_en_raw = translate_to_en(r["home"]), translate_to_en(r["away"])
        name = LEAGUE_NAMES[code]

        if code not in cache:
            try:
                cache[code] = load_league(code)
            except Exception:
                cache[code] = None

        teams_list = []
        if cache[code] is not None:
            teams_list = sorted(set(cache[code]["home"]) | set(cache[code]["away"]))

        h_en = fuzzy_match(h_en_raw, teams_list) if teams_list else h_en_raw
        a_en = fuzzy_match(a_en_raw, teams_list) if teams_list else a_en_raw
        h_cn, a_cn = translate_to_cn(h_en), translate_to_cn(a_en)

        api_data = None
        for cache_key, odds_data in league_odds_cache.get(code, {}).items():
            c_h, c_a = cache_key.split("||")
            if (h_en.lower() in c_h.lower() or c_h.lower() in h_en.lower()) and \
               (a_en.lower() in c_a.lower() or c_a.lower() in a_en.lower()):
                api_data = odds_data
                break

        # ================= 无历史数据：纯赔率推算 =================
        if cache[code] is None or (h_en not in cache[code]["home"].values and h_en not in cache[code]["away"].values):
            if api_data and "h" in api_data.get("h2h", {}):
                oh, od, oa = api_data["h2h"]["h"], api_data["h2h"]["d"], api_data["h2h"]["a"]
                imp_h, imp_d, imp_a = 1/oh, 1/od, 1/oa
                tot = imp_h + imp_d + imp_a
                mkt_hw, mkt_dr, mkt_aw = imp_h/tot, imp_d/tot, imp_a/tot

                md += f"⚖️ 正常 【{name}】{h_cn} vs {a_cn}\n\n"
                md += f"🛡️ **[纯赔率推算]** (本地无历史数据)\n\n"
                md += f"📊 市场概率：主 {mkt_hw:.1%} | 平 {mkt_dr:.1%} | 客 {mkt_aw:.1%}\n\n"

                mkt_total = api_data.get("totals", {}).get("line", None)
                mkt_spr = api_data.get("spreads", {}).get("h", None)
                if "line" in api_data.get("totals", {}):
                    md += f"🥅 大小球盘口：{mkt_total}\n\n"
                if "h" in api_data.get("spreads", {}):
                    md += f"⚖️ 让球盘口：主 {api_data['spreads']['h']} | 客 {api_data['spreads']['a']}\n\n"

                lh_mkt = la_mkt = None
                if mkt_total is not None and mkt_spr is not None:
                    lh_mkt = (float(mkt_total) - float(mkt_spr)) / 2.0
                    la_mkt = (float(mkt_total) + float(mkt_spr)) / 2.0
                elif mkt_total is not None:
                    lh_mkt = la_mkt = float(mkt_total) / 2.0

                if lh_mkt is not None and la_mkt is not None and lh_mkt > 0 and la_mkt > 0:
                    g_mkt = build_grid(lh_mkt, la_mkt, -0.05)
                    scores_mkt = sorted(
                        [(f"{h}-{a}", float(g_mkt[h, a])) for h in range(g_mkt.shape[0]) for a in range(g_mkt.shape[1])],
                        key=lambda x: x[1], reverse=True
                    )
                    top5_mkt = " ".join([f"`{s[0]}`" for s in scores_mkt[:5]])
                    top3_cover_mkt = sum(p for _, p in scores_mkt[:3])
                    top5_cover_mkt = sum(p for _, p in scores_mkt[:5])
                    dist_mkt = total_goals_distribution(g_mkt)
                    picks_mkt, _ = pick_total_goals(dist_mkt, 3)
                    pick_str_mkt = format_total_picks(dist_mkt, picks_mkt)
                    over25_mkt = sum(
                        g_mkt[h, a] for h in range(g_mkt.shape[0]) for a in range(g_mkt.shape[0]) if h + a >= 3
                    )
                    ou_pick_mkt = "大" if over25_mkt > 0.5 else "小"

                    md += f"🎯 预期总进球：盘口反推 {float(mkt_total):.2f} ({lh_mkt:.2f} : {la_mkt:.2f})\n\n"
                    md += f"🥅 总进球主推：{pick_str_mkt}\n\n"
                    md += f"⚽ 盘口比分Top5：{top5_mkt} | Top3覆盖 {top3_cover_mkt:.1%}\n\n"
                    md += f"🥅 大小方向：**{ou_pick_mkt}** ({max(over25_mkt, 1-over25_mkt):.1%})\n\n"

                    results.append({
                        "league": name, "home": h_cn, "away": a_cn,
                        "home_win_A": round(mkt_hw, 4), "draw_A": round(mkt_dr, 4), "away_win_A": round(mkt_aw, 4),
                        "top_scores_A": "; ".join(f"{s}:{p:.3f}" for s, p in scores_mkt[:5]),
                        "home_win_B": round(mkt_hw, 4), "draw_B": round(mkt_dr, 4), "away_win_B": round(mkt_aw, 4),
                        "top_scores_B": "; ".join(f"{s}:{p:.3f}" for s, p in scores_mkt[:5]),
                        "total_goals_pick": ";".join(str(k) for k in picks_mkt),
                        "total_goals_dist": "; ".join(f"{k}:{v:.3f}" for k, v in dist_mkt.items()),
                        "ou_pick": ou_pick_mkt,
                        "top3_cover": round(top3_cover_mkt, 4),
                        "top5_cover": round(top5_cover_mkt, 4),
                        "lh_final": round(lh_mkt, 3),
                        "la_final": round(la_mkt, 3),
                        "source": "纯赔率"
                    })
                else:
                    md += "💡 说明：缺乏模型支撑且盘口不足，仅供赔率参考。\n\n"
            else:
                md += f"⚠️ 【{name}】{h_cn} vs {a_cn}：无历史数据且无赔率，跳过。\n\n"
            continue

        # ================= 模型拟合 =================
        if code not in fitted:
            fitted[code] = DixonColes().fit(cache[code])
        model = fitted[code]

        if h_en not in model._idx or a_en not in model._idx:
            md += f"⚠️ 【{name}】{h_cn} vs {a_cn}：队名匹配失败，跳过。\n\n"
            continue

        df_league = cache[code]
        today = pd.Timestamp.now().normalize()

        def get_rest(team):
            m = df_league[((df_league["home"] == team) | (df_league["away"] == team)) & (df_league["date"] < today)]
            return 99 if len(m) == 0 else (today - m["date"].max()).days

        rest_h, rest_a = get_rest(h_en), get_rest(a_en)
        g, lh, la = model.predict(h_en, a_en, rest_h, rest_a)

        has_odds = api_data is not None and "h" in api_data.get("h2h", {})
        mkt_total_line = api_data.get("totals", {}).get("line", None) if has_odds else None

        # ================= 伤病修正 =================
        h_inj = get_inj(injuries, h_cn, h_en)
        a_inj = get_inj(injuries, a_cn, a_en)
        inj_adjusted = False
        inj_parts = []
        if h_inj["attack"] != 1.0 or h_inj["defense"] != 1.0:
            inj_adjusted = True
            inj_parts.append(f"{h_cn}(攻{h_inj['attack']:.2f}/防{h_inj['defense']:.2f})")
        if a_inj["attack"] != 1.0 or a_inj["defense"] != 1.0:
            inj_adjusted = True
            inj_parts.append(f"{a_cn}(攻{a_inj['attack']:.2f}/防{a_inj['defense']:.2f})")

        if inj_adjusted:
            lh = lh * h_inj["attack"] * a_inj["defense"]
            la = la * a_inj["attack"] * h_inj["defense"]

        # ================= 总进球盘口融合 + 重建比分网格 =================
        g, lh, la, total_fused = fuse_total_and_rebuild(lh, la, model.rho, code, mkt_total_line)

        # ================= 高开放/尾部风险 =================
        high_tail_risk = False
        if inj_adjusted and (h_inj["defense"] >= 1.15 or a_inj["defense"] >= 1.15):
            high_tail_risk = True
        if total_fused >= 3.10:
            high_tail_risk = True
        if has_odds and mkt_total_line is not None and mkt_total_line >= 3.0:
            high_tail_risk = True

        g = inflate_tail(g, high_tail_risk, total_fused, code)

        model_hw = float(np.tril(g, -1).sum())
        model_dr = float(np.trace(g))
        model_aw = float(np.triu(g, 1).sum())

        # 西甲高平局基因轻微上调；法甲不再加平局
        if code == "SP1":
            new_dr = min(0.99, model_dr + 0.015)
            diff = new_dr - model_dr
            model_dr = new_dr
            model_hw = max(0.0, model_hw - diff / 2.0)
            model_aw = max(0.0, model_aw - diff / 2.0)
            s = model_hw + model_dr + model_aw
            if s > 0:
                model_hw /= s
                model_dr /= s
                model_aw /= s
            g = rescale_grid_by_result(g, model_hw, model_dr, model_aw)

        val_tag_h, val_tag_a = "", ""
        weight_tag = ""

        if has_odds:
            oh, od, oa = api_data["h2h"]["h"], api_data["h2h"]["d"], api_data["h2h"]["a"]
            imp_h, imp_d, imp_a = 1/oh, 1/od, 1/oa
            tot = imp_h + imp_d + imp_a
            mkt_hw, mkt_dr, mkt_aw = imp_h/tot, imp_d/tot, imp_a/tot

            ev_h = (model_hw * oh) - 1
            ev_a = (model_aw * oa) - 1
            kelly_h = max(0, ((model_hw * oh - 1) / (oh - 1)) * 0.5) if oh > 1 and model_hw > 0 else 0
            kelly_a = max(0, ((model_aw * oa - 1) / (oa - 1)) * 0.5) if oa > 1 and model_aw > 0 else 0

            if inj_adjusted:
                kelly_h = min(kelly_h, 0.03)
                kelly_a = min(kelly_a, 0.03)

            if ev_h > 0.20:
                val_tag_h = "⚠️ 主胜异常高EV(诱盘陷阱,放弃)"
            elif ev_h > 0.05:
                if inj_adjusted:
                    val_tag_h = f"主胜EV +{ev_h:.1%} (伤病修正影响,谨慎)"
                else:
                    val_tag_h = f"主胜EV +{ev_h:.1%} (凯利 {kelly_h:.1%})"

            if ev_a > 0.20:
                val_tag_a = "⚠️ 客胜异常高EV(诱盘陷阱,放弃)"
            elif ev_a > 0.05:
                if inj_adjusted:
                    val_tag_a = f"客胜EV +{ev_a:.1%} (伤病修正影响,谨慎)"
                else:
                    val_tag_a = f"客胜EV +{ev_a:.1%} (凯利 {kelly_a:.1%})"

            if code == "F1":
                weight_tag = " *(法甲赔率接管)*"
                A_hw = 0.85 * mkt_hw + 0.15 * model_hw
                A_dr = 0.85 * mkt_dr + 0.15 * model_dr
                A_aw = 0.85 * mkt_aw + 0.15 * model_aw
            elif code == "I1":
                weight_tag = " *(意甲市场权重)*"
                wI = 0.65 if inj_adjusted else 0.6
                A_hw = wI * mkt_hw + (1 - wI) * model_hw
                A_dr = wI * mkt_dr + (1 - wI) * model_dr
                A_aw = wI * mkt_aw + (1 - wI) * model_aw
            else:
                wA = max(WEIGHT_A, 0.65) if inj_adjusted else WEIGHT_A
                A_hw = wA * mkt_hw + (1 - wA) * model_hw
                A_dr = wA * mkt_dr + (1 - wA) * model_dr
                A_aw = wA * mkt_aw + (1 - wA) * model_aw

            g_A = rescale_grid_by_result(g, A_hw, A_dr, A_aw)

            B_hw = WEIGHT_B * mkt_hw + (1 - WEIGHT_B) * model_hw
            B_dr = WEIGHT_B * mkt_dr + (1 - WEIGHT_B) * model_dr
            B_aw = WEIGHT_B * mkt_aw + (1 - WEIGHT_B) * model_aw
            g_B = rescale_grid_by_result(g, B_hw, B_dr, B_aw)
        else:
            A_hw, A_dr, A_aw = model_hw, model_dr, model_aw
            B_hw, B_dr, B_aw = model_hw, model_dr, model_aw
            g_A, g_B = g, g

        probs = [A_hw, A_dr, A_aw]
        max_p = max(probs)
        margin = max_p - sorted(probs)[-2]
        n = g_A.shape[0]
        over_25 = sum(g_A[h, a] for h in range(n) for a in range(n) if h + a >= 3)
        ou_max = max(over_25, 1 - over_25)
        ou_pick = "大" if over_25 > 0.5 else "小"

        confidence_tag = "⚖️ 正常"
        if (max_p >= 0.55 and margin >= 0.15) or (ou_max >= 0.65):
            confidence_tag = "🔥 高信心"
        elif max_p < 0.45 and margin < 0.10:
            confidence_tag = "⚠️ 易爆冷"

        scores_A = sorted(
            [(f"{h}-{a}", float(g_A[h, a])) for h in range(n) for a in range(n)],
            key=lambda x: x[1], reverse=True
        )
        scores_B = sorted(
            [(f"{h}-{a}", float(g_B[h, a])) for h in range(n) for a in range(n)],
            key=lambda x: x[1], reverse=True
        )

        top3_cover_A = sum(p for _, p in scores_A[:3])
        top5_cover_A = sum(p for _, p in scores_A[:5])
        dist_A = total_goals_distribution(g_A)
        picks_A, _ = pick_total_goals(dist_A, 3)
        pick_str_A = format_total_picks(dist_A, picks_A)

        results.append({
            "league": name, "home": h_cn, "away": a_cn,
            "home_win_A": round(A_hw, 4), "draw_A": round(A_dr, 4), "away_win_A": round(A_aw, 4),
            "top_scores_A": "; ".join(f"{s}:{p:.3f}" for s, p in scores_A[:5]),
            "home_win_B": round(B_hw, 4), "draw_B": round(B_dr, 4), "away_win_B": round(B_aw, 4),
            "top_scores_B": "; ".join(f"{s}:{p:.3f}" for s, p in scores_B[:5]),
            "total_goals_pick": ";".join(str(k) for k in picks_A),
            "total_goals_dist": "; ".join(f"{k}:{v:.3f}" for k, v in dist_A.items()),
            "ou_pick": ou_pick,
            "top3_cover": round(top3_cover_A, 4),
            "top5_cover": round(top5_cover_A, 4),
            "lh_final": round(lh, 3),
            "la_final": round(la, 3),
            "source": "模型"
        })

        ah_win = sum(g_A[h, a] for h in range(n) for a in range(n) if h - a >= 2)
        ah_push = sum(g_A[h, a] for h in range(n) for a in range(n) if h - a == 1)
        ah_lose = 1 - ah_win - ah_push
        btts_yes = sum(g_A[h, a] for h in range(n) for a in range(n) if h > 0 and a > 0)

        top3_A = " ".join([f"`{s[0]}`" for s in scores_A[:3]])
        top5_A = " ".join([f"`{s[0]}`" for s in scores_A[:5]])
        top_score_raw = scores_A[0][0]
        inj_tag = "🚑 **阵容修正**: " + " | ".join(inj_parts) + "\n\n" if inj_parts else ""

        if has_odds:
            md += f"{confidence_tag} 【{name}】{h_cn} vs {a_cn}{weight_tag}\n\n"
            if inj_tag:
                md += inj_tag
            if val_tag_h or val_tag_a:
                md += f"🔥🔥 **{val_tag_h} {val_tag_a}** 🔥🔥\n\n"

            if "line" in api_data.get("totals", {}) and "h" in api_data.get("spreads", {}):
                mkt_total_line_val = api_data["totals"]["line"]
                mkt_spread_home = api_data["spreads"]["h"]
                lh_mkt = (mkt_total_line_val - mkt_spread_home) / 2.0
                la_mkt = (mkt_total_line_val + mkt_spread_home) / 2.0
                md += f"🎯 预期进球：历史融合 ({lh:.2f} : {la:.2f}) | 盘口 ({lh_mkt:.2f} : {la_mkt:.2f})\n\n"
                md += f"🥅 预期总进球：融合 {total_fused:.2f} | 盘口 {mkt_total_line}\n\n"
            else:
                md += f"🎯 预期进球：历史融合 ({lh:.2f} : {la:.2f})\n\n"
                md += f"🥅 预期总进球：融合 {total_fused:.2f}\n\n"

            md += f"📊 概率：主 {A_hw:.1%} | 平 {A_dr:.1%} | 客 {A_aw:.1%}\n\n"
        else:
            md += f"⚠️ 易爆冷 **[⚠️ 纯数据测算]** 【{name}】{h_cn} vs {a_cn}\n\n"
            if inj_tag:
                md += inj_tag
            md += f"🎯 预期进球：纯数据融合 ({lh:.2f} : {la:.2f})\n\n"
            md += f"🥅 预期总进球：纯数据融合 {total_fused:.2f}\n\n"
            md += f"📊 纯数据：主 {A_hw:.1%} | 平 {A_dr:.1%} | 客 {A_aw:.1%}\n\n"

        md += f"⚖️ 让球(-1)：赢 {ah_win:.1%} | 走 {ah_push:.1%} | 输 {ah_lose:.1%}\n\n"

        if over_25 > 0.5:
            md += f"🥅 大小/双方进：**大 {over_25:.1%} (主推大)** | 双方进 {btts_yes:.1%}\n\n"
        else:
            md += f"🥅 大小/双方进：**小 {1-over_25:.1%} (主推小)** | 双方进 {btts_yes:.1%}\n\n"

        md += f"🎯 总进球主推：**{pick_str_A}**\n\n"
        md += f"⚽ 比分Top5：{top5_A} | Top3覆盖 {top3_cover_A:.1%}\n\n"

        if has_odds and "line" in api_data.get("totals", {}) and "h" in api_data.get("spreads", {}):
            mkt_total_line_val = api_data["totals"]["line"]
            mkt_spread_home = api_data["spreads"]["h"]
            lh_mkt = (mkt_total_line_val - mkt_spread_home) / 2.0
            la_mkt = (mkt_total_line_val + mkt_spread_home) / 2.0
            g_mkt = build_grid(lh_mkt, la_mkt, model.rho)
            scores_mkt = sorted(
                [(f"{h}-{a}", float(g_mkt[h, a])) for h in range(g_mkt.shape[0]) for a in range(g_mkt.shape[0])],
                key=lambda x: x[1], reverse=True
            )
            top3_mkt = " ".join([f"`{s[0]}`" for s in scores_mkt[:3]])
            md += f"🅰️ 盘口比分：{top3_mkt}\n\n"
            if top3_A == top3_mkt:
                md += "💡 **结论：模型与庄家高度共振。**\n\n"
            else:
                md += "💡 **结论：模型与庄家存在分歧。**\n\n"

        if high_tail_risk:
            md += "⚠️ **高开放/防守残缺，尾部大比分风险高**\n\n"
            md += "🎯 **建议**：优先总进球 3/4/5 球、大球、双方进球；精确比分仅小注娱乐。\n\n"
        elif over_25 > 0.60:
            md += "🎯 **建议**：大球/双方进球优先，总进球可覆盖 3/4 球。\n\n"

        if has_odds and mkt_total_line is not None and mkt_total_line >= 3.5 and top_score_raw in ["1-1", "1-2", "2-1", "1-0", "0-1"]:
            md += "⚠️ **模型Top比分偏保守 vs 盘口高开，防防线崩盘。**\n\n"

    if results:
        pd.DataFrame(results).to_csv(
            f"predictions_{datetime.now().strftime('%Y-%m-%d')}.csv",
            index=False, encoding="utf-8-sig"
        )

    md += "-------------------\n\n"
    md += get_performance_report(actual_results)
    with open("performance.md", "w", encoding="utf-8") as f:
        f.write(md)
    push_to_wechat(md)

if __name__ == "__main__":
    main()
