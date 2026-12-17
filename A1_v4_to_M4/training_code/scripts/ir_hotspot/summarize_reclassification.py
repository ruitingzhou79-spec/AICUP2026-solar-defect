"""Summarize the frozen v4 comparison only after independent verification."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from scripts.ir_hotspot.compare_pretrained import pool_metrics, write_json
from scripts.ir_hotspot.compare_reclassification import METHODS, PRIMARY

NAMES = {'fixed_detector': '固定原偵測器', 'v3_full_replacement': 'v3 全面重新分類',
         'v3_prior_only': 'v4 訓練比例校準（消融）',
         'v3_prior_dedup': 'v4 訓練比例校準＋重複標籤抑制（主方案）',
         'tempered_prior_dedup': '平方根群組權重＋校準／標籤抑制',
         'simpleshot_prior_dedup': 'SimpleShot 原型＋校準／標籤抑制',
         'episodic_proto_prior_dedup': '跨群組 episodic ProtoNet＋校準／標籤抑制'}


def run(args):
    report = read_json_unique(args.run/'comparison.json')
    audit = read_json_unique(args.audit/'v4_independent_verification.json')
    if audit['comparison_sha256'] != sha256_file(args.run/'comparison.json') or audit['run_fingerprint'] != report['run_fingerprint']:
        raise ValueError('Independent verification belongs to another run')
    checks = ('all_five_folds', 'source_snapshots_match', 'all_score_models_reproduced',
        'all_calibrations_independently_recomputed', 'all_saved_predictions_replayed_exactly',
        'all_full_hotspot_rescores_match', 'all_changed_image_full_statistics_match', 'all_pooled_statistics_match')
    if not all(audit.get(key) is True for key in checks):
        raise ValueError('Incomplete independent verification')
    if len(report['folds']) != 5 or {f['outer_fold'] for f in report['folds']} != set(range(5)):
        raise ValueError('Incomplete five-fold comparison')
    summaries = {}
    for method in METHODS:
        rows = [f['methods'][method] for f in report['folds']]
        computed = pool_metrics([row['metrics'] for row in rows])
        for key in ('TIoU_hotspot', 'F1_TIoU', 'TIoU_crack', 'TIoU_solar_panel'):
            if abs(computed[key]-report['pooled'][method][key]) > 1e-12:
                raise ValueError('Pooled metric mismatch')
        fold4 = next(f for f in audit['folds'] if f['outer_fold'] == 4)['methods'][method]
        summaries[method] = {'metrics': computed, 'fold4_false_positives': fold4['metrics']['per_class']['hotspot']['n_pred'],
            'original_451_retained': fold4['baseline_hotspots_retained'], 'new_fold4_false_positives': fold4['normal_promoted'],
            'suppressed_total': sum(row['deduplication']['suppressed_count'] for row in rows),
            'delta_hotspot_vs_v3': computed['TIoU_hotspot']-report['pooled']['v3_full_replacement']['TIoU_hotspot']}
        if 'episodic' in method:
            if any(not row['fewshot_fit']['episode_audit']['all_invariants_passed'] or row['fewshot_fit']['optimization_steps'] != 400 for row in rows):
                raise ValueError('Episode boundaries or fixed step count failed')
    summary = {'run_fingerprint': report['run_fingerprint'], 'pooled': report['pooled'],
        'methods': summaries, 'primary_gate': report['gate'], 'verification': {key: audit[key] for key in checks},
        'source_sha256': sha256_file(args.run/'comparison.json'),
        'independent_verification_sha256': sha256_file(args.audit/'v4_independent_verification.json')}
    write_json(args.run/'summary.json', summary)
    lines = ['# 全面重分類與 few-shot：相同五折結果', '',
        '主方案、消融與兩個 few-shot 候選均在任何本輪外層結果產生前固定。所有方法共用相同三個 training folds、inner calibration fold 與 outer fold；面板幾何、數量及 EO 全部保留。', '',
        '| 方法 | TIoU_hotspot | F1_TIoU | hotspot 預測總數 |', '|---|---:|---:|---:|']
    for name, m in report['pooled'].items():
        lines.append(f"| {NAMES[name]} | {m['TIoU_hotspot']:.6f} | {m['F1_TIoU']:.6f} | {m['per_class']['hotspot']['n_pred']} |")
    delta = summaries[PRIMARY]['delta_hotspot_vs_v3']
    decision = '主方案相對 v3 有改善，仍僅為開發驗證候選。' if report['gate']['passed'] else '主方案未通過預先設定的改善條件，保留 v3 參考。'
    lines += ['', f'主方案 hotspot TIoU 差值 **{delta:+.6f}**。{decision}',
        '所有候選完整列出；沒有根據外層排名自動換主方案、重調門檻或產生正式提交。', '',
        '## 全正常 fold4 的誤報', '',
        '原偵測器451個，v3全面分類213個（保留原41個＋新增172個）。以下全部相對同一批原始物件計數。', '',
        '| 本輪方案 | fold4 誤報總數 | 保留原451中的個數 | 新增誤報 | 五折重複標籤抑制數 |', '|---|---:|---:|---:|---:|']
    for method, item in summaries.items():
        lines.append(f"| {NAMES[method]} | {item['fold4_false_positives']} | {item['original_451_retained']} | {item['new_fold4_false_positives']} | {item['suppressed_total']} |")
    lines += ['', '## 逐折 hotspot TIoU', '', '| fold | v3 全面分類 | ' + ' | '.join(NAMES[m] for m in METHODS) + ' |',
              '|---|---:|' + '---:|'*len(METHODS)]
    for fold in report['folds']:
        lines.append(f"| {fold['outer_fold']} | {fold['v3_full_replacement']['TIoU_hotspot']:.6f} | " + ' | '.join(f"{fold['methods'][m]['metrics']['TIoU_hotspot']:.6f}" for m in METHODS) + ' |')
    lines += ['', '## 診斷與 few-shot 定義', '',
        '451個原誤報中441個匹配正常面板；274個與另一候選高度重疊。主要是正常板分類與候選重疊問題。原v3校準工作點已容許約3.94%正常GT誤報，外層正常GT為4.33%；不是把outer4誤報拿回訓練就能合法驗證的問題。', '',
        '訓練比例校準只用原始唯一training GT估pi，inner scores估TPR/FPR。它改變F1代價，不是已知測試比例或校準後機率；條件外觀差異仍會影響泛化。標籤抑制只將IoU>.5的較弱hotspot改為normal，不刪或改輪廓。', '',
        'SimpleShot候選使用training-only中心化／L2的ImageNet MobileNet576維，以及training-only標準化的thermal124維等權融合，以兩類原型分類。Episodic候選只在training群組訓練700→64 projection，固定400次2-way 5-shot episodes，support/query影像與ID互斥、positive groups不同。最終原型使用全部合法training supports。', '',
        '這是few-shot方法在少量正例／跨來源任務的移植；外層不是標準固定5-shot benchmark。HGB class/group weighting本身不是few-shot。凍結encoder的原圖特徵重新以一致64×128 polygon-interior裁圖抽取，沒有使用舊的GT／candidate裁法混合cache。', '',
        '## 獨立驗證與限制', '',
        '25個方法／fold的模型分數、prior門檻、標籤抑制、保存JSON、完整hotspot官方TIoU、變動圖像正常板統計與pooled充分統計量均獨立重算通過。不是簡單平均五折F1。Episodic的400次訓練回合亦通過support/query邊界檢查。', '',
        '原detector曾用validation選best.pt，這批開發五折也已多次分析；數字不能當作全新未接觸測試或排行榜提升。尚無outer-safe inner detector候選，因此門檻仍在GT域校準。全官方訓練IR為灰階；沒有證明真實偽彩色泛化，沒有評估F1_TEXT或總競賽分數。', '',
        '[451個誤報圖例與逐項稽核](../reclassification_v4_audit/README.md)；[獨立驗證](../reclassification_v4_audit/v4_independent_verification.json)；[方法與重現](../../../docs/ir_hotspot_reclassification.md)。', '',
        '初次啟動曾因metadata-only程式紀錄競態而中斷，資料存於`reclassification_v4_interrupted_metadata/`且未納入比較；本報告僅使用固定版本重新完成的run。兩次間沒有改模型參數、資料切分或按部分結果調整方案。', '']
    (args.run/'results.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Verified summary written:', args.run/'results.md')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT/'outputs/ir_hotspot/reclassification_v4')
    p.add_argument('--audit', type=Path, default=ROOT/'outputs/ir_hotspot/reclassification_v4_audit')
    run(p.parse_args())
