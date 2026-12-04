"""마지막 주 P1 생산 분위수·마지막 날 축소 시뮬레이션 (기말 보고서 그림 2, 표).

과거 각 주를 '라운드 마지막 주'로 가정:
  토요일에 주간 생산 고정(분위수 q) →
  마지막 생산일 3일 전(M1 리드타임)에 그날까지 데이터로 마지막 날 생산을 줄임(늘리기는 불가) →
  주 끝에 남은 완제품은 가치 0. 시작 재고 0.
기준 = 55% 분위수 · 마지막 날 조정 없음. 평균 이익 차, 승/패, 평균 품절·잔여, 최악 주를 출력.

    py lastweek_sim.py
"""
import math
import sys

import numpy as np
import pandas as pd

from config import LOT, PRODUCTS
from cost_model import production_cost
from data_loader import load_demand
from forecast import forecast
from krx_calendar import is_trading_day
from production_plan import est_makespan, plan_product
from simulate import actual_demand

sys.stdout.reconfigure(encoding="utf-8")
P = "P1"
pr = PRODUCTS[P]
MAT = 80                       # P1 자재비 (M1 30 + M2 25 × 2)
QS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)
WEEKS = pd.date_range("2026-06-07", "2026-11-15", freq="7D")   # 24주
s = load_demand()[P]


def run_week(sun, f_plan, cut_info, q, cut):
    days = pd.date_range(sun, periods=7)
    prod_days = [d for d in days if is_trading_day(d.date())]
    if not prod_days:
        return None
    table, _, _ = plan_product(P, f_plan[f"q{q}"], start_inv=0, prod_days=prod_days)
    jobs = {d: int(table.loc[d, "jobs"]) if d in table.index else 0 for d in days}
    last = prod_days[-1]
    if cut and cut_info is not None:
        info_day, fc = cut_info
        inv = 0.0
        for d in days:                      # info_day 마감까지 실제 진행
            if d > info_day:
                break
            inv = max(0.0, inv + jobs[d] * LOT - actual_demand(s, P, [d]).iloc[0])
        later = [d for d in days if info_day < d < last]
        proj = inv + sum(jobs[d] * LOT for d in later) - sum(fc.loc[d, f"q{q}"] for d in later)
        need_last = fc.loc[last, f"q{q}"] - max(0.0, proj)
        jobs[last] = min(jobs[last], max(0, math.ceil(need_last / LOT)))
    inv = profit = short = 0.0
    for d in days:
        n = jobs[d]
        if n:
            profit -= production_cost(P, est_makespan(d.weekday(), n, P), n) + n * LOT * MAT
        inv += n * LOT
        dem = actual_demand(s, P, [d]).iloc[0]
        dem = 0 if np.isnan(dem) else dem
        sold = min(inv, dem)
        inv -= sold
        short += dem - sold
        profit += sold * pr["price"] - (dem - sold) * pr["stockout"] - inv * pr["hold"]
    return profit, short, inv


def main():
    rows = []
    for sun in WEEKS:
        days = pd.date_range(sun, periods=7)
        prod_days = [d for d in days if is_trading_day(d.date())]
        if len(prod_days) < 2:
            continue
        hist = s[s.index <= sun - pd.Timedelta(days=2)]
        f_plan, _, _ = forecast(hist, P, days, quantiles=QS)
        info_day = prod_days[-1] - pd.Timedelta(days=3)
        hist2 = s[s.index <= info_day]
        f_cut, _, _ = forecast(hist2, P, [d for d in days if d > hist2.index[-1]], quantiles=QS)
        for q in QS:
            for cut in (False, True):
                r = run_week(sun, f_plan, (info_day, f_cut), q, cut)
                if r:
                    rows.append(dict(week=sun, q=q, cut=cut, profit=r[0], short=r[1], left=r[2]))
    df = pd.DataFrame(rows)
    base = df[(df.q == 0.55) & (~df.cut)].set_index("week").profit
    print(f"{len(base)}주, 각 주를 마지막 주로 가정 (단위 만 원, 기준 = 55% · 마지막 날 조정 없음)")
    print(f"{'분위수':>6} {'조정':>4} {'평균이익차':>10} {'승/패':>7} {'평균품절':>9} {'평균잔여':>9} {'최악주':>8}")
    for (q, cut), g in df.groupby(["q", "cut"]):
        d = (g.set_index("week").profit - base) / 1e4
        print(f"{q:>6.0%} {'O' if cut else 'X':>4} {d.mean():>+10,.0f} {(d > 0).sum():>3}/{(d < 0).sum():<3} "
              f"{g.short.mean():>9,.0f} {g.left.mean():>9,.0f} {d.min():>+8,.0f}")


if __name__ == "__main__":
    main()
