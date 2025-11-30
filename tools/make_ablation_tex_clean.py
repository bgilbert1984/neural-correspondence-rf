#!/usr/bin/env python3
"""
make_ablation_tex_clean.py

Clean, minimal generator that reads an ablation JSON summary and writes
LaTeX snippet files. This is written separately to avoid any interference
from the earlier broken file; it can be moved to `make_ablation_tex.py`
once validated.
"""
import os
import json
import argparse
from typing import List, Dict, Any


def load_summary(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r') as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def write_snippets(summary_path: str, out_dir: str):
    scenes = load_summary(summary_path)
    variants = ['no_ncf', 'no_gate', 'tgs_full']
    labels = {'no_ncf': 'No NCF', 'no_gate': 'NCF (no gating)', 'tgs_full': 'TGS (ours)'}

    import numpy as np

    per = {v: {'psnr': [], 'ssim': [], 'lpips': []} for v in variants}
    for s in scenes:
        vs = s.get('variants', {})
        for v in variants:
            st = vs.get(v, {})
            per[v]['psnr'].append(st.get('psnr_mean', 0.0))
            per[v]['ssim'].append(st.get('ssim_mean', 0.0))
            per[v]['lpips'].append(st.get('lpips_mean', 0.0))

    agg = {v: {'psnr_mean': float(np.mean(per[v]['psnr'])) if per[v]['psnr'] else 0.0,
                'ssim_mean': float(np.mean(per[v]['ssim'])) if per[v]['ssim'] else 0.0,
                'lpips_mean': float(np.mean(per[v]['lpips'])) if per[v]['lpips'] else 0.0}
           for v in variants}

    temp = {'tLPIPS': {}, 'flicker': {}}
    for metric in ['tLPIPS', 'flicker']:
        for v in variants:
            vals = [s.get('temporal_metrics', {}).get(metric, {}).get(v, 0.0) for s in scenes]
            temp[metric][v] = float(np.mean(vals)) if vals else 0.0

    os.makedirs(out_dir, exist_ok=True)
    captions_dir = os.path.join(out_dir, 'captions')
    os.makedirs(captions_dir, exist_ok=True)

    ROW = "\\\\"  # literal two backslashes in output

    # metrics table
    mt_path = os.path.join(out_dir, 'metrics_table.tex')
    with open(mt_path, 'w') as f:
        f.write('% Auto-generated metrics table\n')
        f.write('\\begin{table}[t]\n')
        f.write('  \\centering\n')
        f.write('  \\setlength{\\tabcolsep}{4pt}\n')
        f.write('  \\begin{tabular}{lccc}\n')
        f.write('    \\toprule\n')
        f.write(f"    Method & PSNR $\\uparrow$ & SSIM $\\uparrow$ & LPIPS $\\downarrow$ {ROW}\n")
        f.write('    \\midrule\n')
        for v in variants:
            r = agg[v]
            f.write(f"    {labels[v]} & {fmt(r['psnr_mean'],2)} & {fmt(r['ssim_mean'],3)} & {fmt(r['lpips_mean'],3)} {ROW}\n")
        f.write('    \\bottomrule\n')
        f.write('  \\end{tabular}\n')
        f.write('  \\caption{Per-frame reconstruction metrics (averaged over all real scenes).}\n')
        f.write('  \\label{tab:real_ablation_recon}\n')
        f.write('\\end{table}\n')
    print('Wrote', mt_path)

    # temporal table
    tt_path = os.path.join(out_dir, 'temporal_table.tex')
    with open(tt_path, 'w') as f:
        f.write('% Auto-generated temporal table\n')
        f.write('\\begin{table}[t]\n')
        f.write('  \\centering\n')
        f.write('  \\setlength{\\tabcolsep}{4pt}\n')
        f.write('  \\begin{tabular}{lcc}\n')
        f.write('    \\toprule\n')
        f.write(f"    Method & tLPIPS $\\downarrow$ & Flicker $\\downarrow$ {ROW}\n")
        f.write('    \\midrule\n')
        for v in variants:
            f.write(f"    {labels[v]} & {fmt(temp['tLPIPS'][v],3)} & {fmt(temp['flicker'][v],3)} {ROW}\n")
        f.write('    \\bottomrule\n')
        f.write('  \\end{tabular}\n')
        f.write('  \\caption{Temporal consistency metrics (averaged over all real scenes).}\n')
        f.write('  \\label{tab:real_ablation_temporal}\n')
        f.write('\\end{table}\n')
    print('Wrote', tt_path)

    # captions
    for s in scenes:
        sid = s.get('scene_id', 'scene')
        vs = s.get('variants', {})
        full = vs.get('tgs_full', {})
        no_ncf = vs.get('no_ncf', {})
        no_gate = vs.get('no_gate', {})
        tlp_full = s.get('temporal_metrics', {}).get('tLPIPS', {}).get('tgs_full', 0.0)
        tlp_noncf = s.get('temporal_metrics', {}).get('tLPIPS', {}).get('no_ncf', 0.0)
        tlp_nogate = s.get('temporal_metrics', {}).get('tLPIPS', {}).get('no_gate', 0.0)
        flick_full = s.get('temporal_metrics', {}).get('flicker', {}).get('tgs_full', 0.0)
        flick_noncf = s.get('temporal_metrics', {}).get('flicker', {}).get('no_ncf', 0.0)
        flick_nogate = s.get('temporal_metrics', {}).get('flicker', {}).get('no_gate', 0.0)
        caption = (
            f"Qualitative ablation on \\texttt{{{sid}}}. "
            f"Full TGS: PSNR {fmt(full.get('psnr_mean',0.0),2)}, LPIPS {fmt(full.get('lpips_mean',0.0),3)}. "
            f"No NCF: PSNR {fmt(no_ncf.get('psnr_mean',0.0),2)}, LPIPS {fmt(no_ncf.get('lpips_mean',0.0),3)}. "
            f"No gating: PSNR {fmt(no_gate.get('psnr_mean',0.0),2)}, LPIPS {fmt(no_gate.get('lpips_mean',0.0),3)}. "
            f"Temporal tLPIPS: full {fmt(tlp_full,3)} vs no_ncf {fmt(tlp_noncf,3)} vs no_gate {fmt(tlp_nogate,3)}. "
            f"Flicker: full {fmt(flick_full,3)} vs no_ncf {fmt(flick_noncf,3)} vs no_gate {fmt(flick_nogate,3)}."
        )
        outp = os.path.join(captions_dir, f'caption_{sid}.tex')
        with open(outp, 'w') as f:
            f.write('% Auto-generated caption\n')
            f.write(caption + '\n')
        print('Wrote', outp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', required=True)
    parser.add_argument('--out-tex-dir', default='tex/autogen_clean')
    args = parser.parse_args()
    write_snippets(args.summary, args.out_tex_dir)


if __name__ == '__main__':
    main()
