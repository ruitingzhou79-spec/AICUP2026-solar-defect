"""Verify the completed thermal-context five-fold run and write its report."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_hotspot_eval import assert_preserved
from scripts.ir_hotspot.compare_thermal import PRIMARY, SECONDARY
from scripts.ir_hotspot.compare_pretrained import pool_metrics, write_json


def verify_pool(rows, pool):
    actual = pool_metrics(rows)
    for key in ('TIoU_hotspot', 'TIoU_crack', 'TIoU_solar_panel', 'F1_TIoU'):
        if abs(actual[key]-pool[key]) > 1e-12:
            raise ValueError(f'Pooled metric mismatch {key}')
    for label in actual['per_class']:
        for key in ('n_gt', 'n_pred', 'P', 'R', 'F1'):
            if abs(actual['per_class'][label][key]-pool['per_class'][label][key]) > 1e-10:
                raise ValueError(f'Pooled count/statistic mismatch {label}/{key}')


def run(directory):
    report = read_json_unique(directory/'comparison.json')
    config = read_json_unique(directory/'config.json')
    if report['run_fingerprint'] != config['run_fingerprint']:
        raise ValueError('Run fingerprint mismatch')
    if {r['outer_fold'] for r in report['folds']} != set(range(5)) or len(report['folds']) != 5:
        raise ValueError('Five distinct completed folds required')
    raw = read_json_unique(ROOT/'datasets/ir_hotspot_competition/base_predictions.json')
    base = {key: [o for o in values if float(o.get('score', 1.)) >= .25] for key, values in raw.items()}
    combined, count = {}, Counter()
    for fold in report['folds']:
        folder = directory/f"fold{fold['outer_fold']}"
        for filename, checksum in fold['artifacts'].items():
            if sha256_file(folder/filename) != checksum:
                raise ValueError(f'Changed fold artifact: {filename}')
        prediction = read_json_unique(folder/'predictions_primary.json')
        if set(prediction) & set(combined):
            raise ValueError('Overlapping outer prediction keys')
        protected = assert_preserved({k: base[k] for k in prediction}, prediction)
        if protected['demoted']:
            raise ValueError('Primary policy demoted a baseline hotspot')
        if protected != fold['policies'][PRIMARY]['preservation']:
            raise ValueError('Saved predictions differ from reported preservation')
        combined.update(prediction)
        count.update(o['label'] for values in prediction.values() for o in values)
        for name in (PRIMARY, SECONDARY):
            if abs(fold['policies'][name]['metrics']['TIoU_crack']-fold['baseline']['TIoU_crack']) > 1e-12:
                raise ValueError('EO metric changed')
        calibration = fold['policies'][PRIMARY]['calibration']
        if calibration['enabled'] and (calibration['tp'] < 1 or calibration['fpr'] > .001+1e-15):
            raise ValueError('Primary calibration violates predeclared budget')
    if set(combined) != set(base):
        raise ValueError('Outer folds do not cover all source keys')
    combined = {key: combined[key] for key in base}
    preservation = assert_preserved(base, combined)
    verify_pool([r['baseline'] for r in report['folds']], report['pooled']['fixed_detector'])
    for name in (PRIMARY, SECONDARY):
        verify_pool([r['policies'][name]['metrics'] for r in report['folds']], report['pooled'][name])
    reference = report['reference']['fixed_detector']
    for key in ('TIoU_hotspot', 'F1_TIoU', 'TIoU_crack', 'TIoU_solar_panel'):
        if abs(reference[key]-report['pooled']['fixed_detector'][key]) > 1e-12:
            raise ValueError('Reference baseline changed')
    summary = {'run_fingerprint': report['run_fingerprint'], 'pooled': report['pooled'],
        'primary_delta_hotspot': report['primary_delta_hotspot'], 'recommendation': report['recommendation'],
        'verification': {'five_folds': True, 'pooled_counts_match': True, 'all_artifact_hashes': True,
                         'primary_retains_all_original_hotspots': True, 'source': str((directory/'comparison.json').resolve()),
                         'source_sha256': sha256_file(directory/'comparison.json')},
        'preservation': preservation, 'primary_label_counts': dict(count), 'folds': report['folds']}
    write_json(directory/'summary.json', summary)
    names = {'fixed_detector': '固定原偵測器', PRIMARY: '局部對比＋鄰板特徵：保留原 hotspot、保守補檢', SECONDARY: '同特徵全面重新分類（次要診斷）'}
    lines = ['# IR hotspot 文獻方法：相同五折實驗', '',
        '本輪以 TIoU_hotspot 為主要觀察指標。所有設定在跑外層結果前固定；沒有依外層分數改門檻。', '',
        '| 方法 | TIoU_hotspot | hotspot R | hotspot P | 預測 hotspot 數 | F1_TIoU |', '|---|---:|---:|---:|---:|---:|']
    for name, m in report['pooled'].items():
        h = m['per_class']['hotspot']
        lines.append(f"| {names[name]} | {m['TIoU_hotspot']:.6f} | {h['R']:.6f} | {h['P']:.6f} | {h['n_pred']} | {m['F1_TIoU']:.6f} |")
    verdict = '僅列為開發驗證候選，尚未替換提交。' if report['recommendation'] == 'development_candidate_only' else '本輪主方案沒有達到改善條件，保留原流程。'
    lines += ['', f"主要方案相對固定偵測器的 hotspot TIoU 差值為 **{report['primary_delta_hotspot']:+.6f}**。{verdict}", '',
        '| outer fold | 校準 fold | hotspot GT | 原 TIoU | 主方案 TIoU | 新增 hotspot | 校準門檻 | 校準 TP/FP |',
        '|---|---|---:|---:|---:|---:|---|---|']
    for fold in report['folds']:
        p = fold['policies'][PRIMARY]
        c = p['calibration']
        threshold = f"{c['threshold']:.6g}" if c['enabled'] else '停用補檢'
        lines.append(f"| {fold['outer_fold']} | {fold['calibration_fold']} | {fold['baseline']['per_class']['hotspot']['n_gt']} | {fold['baseline']['TIoU_hotspot']:.6f} | {p['metrics']['TIoU_hotspot']:.6f} | {p['preservation']['promoted']} | {threshold} | {c['tp']}/{c['fp']} |")
    lines += ['', '## 方法與文獻關係', '',
        '- 借用面板內有效區、局部背景相減、形態學 top-hat 與鄰板比較的思路；不是任一篇論文的完整重現。',
        '- 從原始 JPEG 取樣，GT 與預測輪廓一律用相同最小外接矩形變換至 64×128，再加 polygon mask。不是原尺寸逐像素處理，也不會恢復小面板原本缺少的細節。',
        '- 124 個特徵包含強度分位數、局部殘差、亮區面積／形狀、條帶與鄰板差值。內縮一個標準化像素，背景不參與統計；強度不是校準溫度。',
        '- HistGradientBoosting 固定150輪、7葉、L2=10，只用官方訓練群組。這一輪沒有再混入外部資料。',
        '- 主方案保留原 hotspot，只補檢原 normal；門檻最大化內層 GT 召回且 FP/normal ≤0.001，至少找到1個 TP，否則停用補檢。這是校準資料上的經驗限制，不保證外層誤報率。',
        '- 次要全面重分類使用精確內層 GT F1 門檻，只作機制診斷，不能依外層表現升格為主方案。', '',
        '## 驗證與限制', '',
        f"保存全部 {preservation['total_objects']:,} 個物件與幾何、{preservation['eo_objects']:,} 個 EO 物件；EO crack TIoU={report['pooled']['fixed_detector']['TIoU_crack']:.6f}。主方案降級原 hotspot 數為0。",
        '五折的充分統計量、已存預測、模型／分數檔案雜湊均已核對。Pooled 分數不是五個折 F1 的簡單平均。', '',
        '分類頭與門檻只使用 GT-side 訓練／校準，不使用其他 fold 的全域 OOF 候選；後者的上游 detector 可能已看過當前 outer 資料。因缺少 outer-safe inner detector 預測，本輪不能稱為直接以 candidate TIoU 校準。', '',
        '面板定位器曾用 validation 選 best.pt，且同一批開發五折已反覆分析；此結果不是全新獨立測試。GT 與預測的輪廓品質、鄰板集合仍可不同。官方訓練 IR 全為灰階，這輪沒有證明真實橘紅色 IR 的表現，也沒有計算 F1_TEXT 或排行榜總分。', '',
        '[文獻整理](../../../docs/ir_hotspot_literature.md)；[資料診斷](../../../docs/ir_hotspot_data_findings.md)。', '',
        '## 重現', '', '```powershell',
        '.venv/Scripts/python.exe scripts/ir_hotspot/extract_thermal.py --workers 4',
        '.venv/Scripts/python.exe scripts/ir_hotspot/compare_thermal.py',
        '.venv/Scripts/python.exe scripts/ir_hotspot/summarize_thermal.py', '```', '']
    (directory/'results.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'metrics': report['pooled'], 'preservation': preservation, 'recommendation': report['recommendation']}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT/'outputs/ir_hotspot/thermal_v3')
    run(p.parse_args().run)
