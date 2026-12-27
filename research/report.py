"""Rebuild the public research tables from completed numbered runs."""
import csv
from pathlib import Path
from statistics import mean, median
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / 'data' / (name + '.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def report():
    outcomes = {int(r['run']): int(r['wave']) for r in rows('runs') if r['status'] == 'defeat'}
    builds = {(int(b['run']), int(b['shop'])): b for b in rows('builds')}
    waves = {(int(b['run']), int(b['wave'])): b for b in rows('performance')}
    hits = Counter((int(h['run']), int(h['wave'])) for h in rows('hits'))
    lines = ['# 按演进阶段与入场属性分组的实测结果', '',
             '运行 `python research/report.py` 可从 `data/*.csv` 重新生成本页。仅纳入有战败结算的编号局（`使用重新挑战：0`）。过第 11 波定义为进入第 12 波。', '',
             '## 六阶段算法演进总表', '',
             '| 演进阶段（编号范围） | 结算局 $N$ | 均值波 | 中位波 | 最高波 | 到第 11 波 | 过第 11 波（条件通过率） | 到第 15 波 | 到第 16 波 | 到第 18 波 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    stage_groups = [
        ('Stage I（1–47：单帧距离场 + 静态启发式）', 1, 47),
        ('Stage II（48–57：追猎怪截击 + 双墙突围）', 48, 57),
        ('Stage III（58–72：异步提速 + 折线收割 + 六槽合成）', 58, 72),
        ('Stage IV（75–110：236 道具表 + 凸效用 + 空间记忆）', 75, 110),
        ('Stage V（111–152：C8 旋转等变神经/进化集成）', 111, 152),
        ('Stage VI（153–191：29 套回归门禁 + 亚像素防丢锁视觉）', 153, 191),
        ('前期基线合计（1–72）', 1, 72),
        ('重构与神经避障合计（75–191）', 75, 191),
        ('全量累计（1–191）', 1, 191),
    ]
    for label, start, end in stage_groups:
        a = [w for i, w in outcomes.items() if start <= i <= end]
        n = len(a)
        w11 = sum(w >= 11 for w in a)
        w12 = sum(w >= 12 for w in a)
        w15 = sum(w >= 15 for w in a)
        w16 = sum(w >= 16 for w in a)
        w18 = sum(w >= 18 for w in a)
        cond = f'{w12} ({100.0 * w12 / max(1, w11):.1f}%)'
        lines.append(
            f'| {label} | {n} | {mean(a):.2f} | {median(a):g} | {max(a)} | '
            f'{w11} ({100.0 * w11 / n:.1f}%) | {cond} | '
            f'{w15} ({100.0 * w15 / n:.1f}%) | {w16} ({100.0 * w16 / n:.1f}%) | {w18} |'
        )

    lines += ['', '## 细粒度批次对照表', '',
              '| 编号 | 结算局 | 中位波 | 最高波 | 到第 11 波 | 过第 11 波 | 到第 15 波 | 到第 16 波 | 到第 18 波 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fine_groups = [
        (1, 21), (22, 31), (32, 32), (33, 42), (43, 47), (48, 51), (52, 57), (58, 65), (66, 72),
        (1, 72),
        (75, 110), (111, 152), (153, 191),
        (75, 191),
        (1, 191),
    ]
    for start, end in fine_groups:
        a = [w for i, w in outcomes.items() if start <= i <= end]
        lines.append(
            f'| {start}–{end} | {len(a)} | {median(a):g} | {max(a)} | '
            f'{sum(w >= 11 for w in a)} | {sum(w >= 12 for w in a)} | '
            f'{sum(w >= 15 for w in a)} | {sum(w >= 16 for w in a)} | {sum(w >= 18 for w in a)} |'
        )
    lines += ['', '## 第 11 波入场面板分组比较（N = 118）', '',
              '每局只取第 10 店离店时的最后一条属性。缺失项不补零。低组小于分界，高组大于等于分界。分界取固定整数，未事后调优。', '',
              '| 属性 | 分界 | 低组过关 / 样本 | 高组过关 / 样本 | 未过组中位 | 过关组中位 |',
              '|---|---:|---:|---:|---:|---:|']
    players = sorted(i for i, w in outcomes.items() if w >= 11 and (i, 10) in builds)
    for label, stat, cut in [('生命', 'hp', 40), ('护甲', 'armor', 5), ('远程伤害', 'ranged_damage', 10),
                             ('攻速', 'attack_speed', 35), ('移速', 'speed', 12), ('吸血', 'life_steal', 6), ('幸运', 'luck', 1)]:
        vals = [(int(builds[i, 10][stat]), outcomes[i] >= 12) for i in players if builds[i, 10][stat]]
        parts = []
        for high in [False, True]:
            sample = [ok for v, ok in vals if (v >= cut) == high]
            parts.append(f'{sum(sample)} / {len(sample)}' if sample else '无样本')
        for passed in [False, True]:
            sample = [v for v, ok in vals if ok == passed]
            parts.append(f'{median(sample):g}' if sample else '—')
        lines.append(f'| {label} | {cut} | ' + ' | '.join(parts) + ' |')
    lines += ['', '## 第 11 波逐局底表', '',
              '列顺序为生命、护甲、远程伤害、攻速、移速、吸血、幸运。FPS 是控制循环频率。掉血指日志检出的明显下降次数，可能漏报末次致死伤害。', '',
              '| 局 | 最终波 | 属性 | FPS | P95 毫秒 | 掉血 |', '|---|---:|---|---:|---:|---:|']
    for i in players:
        a = ' / '.join(builds[i, 10].get(k) or '—' for k in 'hp armor ranged_damage attack_speed speed life_steal luck'.split())
        w = waves.get((i, 11), {})
        lines.append(f"| {i} | {outcomes[i]} | {a} | {w.get('fps') or '—'} | {w.get('latency_p95_ms') or '—'} | {hits[i, 11] if w else '—'} |")
    lines += ['', '## 统计局限声明', '', '装备、地图随机事件、敌人组合和代码版本随阶段共同演化；各属性行共用同批样本且彼此相关；第 10 波前阵亡的对局不进入第 11 波入场面板比较。样本内的分组差值用于检验策略假设，不能直接解释为单一属性加点的独立因果效应。']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    (ROOT / 'docs' / 'RESULTS.md').write_text(report(), 'utf8')
