#!/usr/bin/env python3
"""Write the input that continues a TBSL run from a checkpoint (manual-state protocol).

  make_resume.py --input input.in --log run.log --step 2800000 --dump 'checkpoint_%.*.dump' --natoms 1000000 \
                 --out resume/input.in [--timeout 23:30:00] [--run 10000000] [--replace OLD=NEW ...]

Everything not listed below is copied from the source input, including every keyword of fix wall/mdhb.
 - wall, liquid layer, continuum and clock state: taken from the thermo row of that step
 - fix wall/mdhb: T_bl,gas and T_bl replaced, recoilpending set from f_wall[13] when recoiltime > 0
 - read_sldump: nfile is counted on disk and the shard headers must add up to natoms at that step
 - run_style restartverlet; timer checked every 1000 steps so that a run can only stop on a thermo/checkpoint step
Refused: a step that is not a multiple of 1000, a step without a thermo row, and the first row of a log block (the setup
row: its pressures and forces were not computed by the run).
"""
import argparse
import re
import sys
from pathlib import Path

STATE = {  # region/fix slot -> thermo column
    'radius': 'v_SLradius', 'radiusold': 'v_SLradiusold', 'vradius': 'v_SLvradius', 'vdelta': 'v_SLvdelta',
    'delta': 'v_SLdelta', 'deltaold': 'v_SLdeltaold', 'th_radius': 'v_THradius', 'th_vradius': 'v_THvradius',
    'th_aradius': 'v_THaradius', 'th_Tb0': 'v_THTb0', 'th_delta': 'v_THdelta', 'pB_old': 'v_SLpB',
    'Tblgas': 'v_SLTblgas', 'Tbl': 'v_SLTwall'}
# word positions in "region ID kmsphere xc yc zc ..."
REGION = {6: 'radius', 7: 'radiusold', 8: 'vradius', 21: 'vdelta', 22: 'delta', 23: 'deltaold', 24: 'th_radius',
          25: 'th_vradius', 26: 'th_aradius', 27: 'th_Tb0', 28: 'th_delta', 29: 'sl_time', 30: 'pB_old'}


def fail(message):
    sys.exit('make_resume: ' + message)


def thermo_row(log, step):
    """Row of the requested step, as strings."""
    header, block, found, only_setup = None, 0, None, False
    for line in Path(log).read_text().splitlines():
        words = line.split()
        if words and words[0] == 'Step':
            header, block = words, 0
        elif header and len(words) == len(header) and words[0].isdigit():
            try:
                [float(w) for w in words]
            except ValueError:
                continue
            block += 1
            if int(words[0]) == step:
                if block == 1:
                    only_setup = True
                else:
                    found = dict(zip(header, words))
    if found is None:
        fail('step {}: {}'.format(step, 'only present as a setup row; its state was not computed by the run'
                                  if only_setup else 'no thermo row in ' + str(log)))
    return found


def count_shards(template, step, natoms):
    path = template.replace('*', str(step))
    if '%' not in path:
        fail('dump template needs % (one file per rank)')
    n = total = 0
    while True:
        shard = Path(path.replace('%', str(n)))
        if not shard.exists():
            break
        with shard.open() as stream:
            head = [next(stream).strip() for _ in range(4)]
        if head[0] != 'ITEM: TIMESTEP' or int(head[1]) != step:
            fail('{}: not a snapshot of step {}'.format(shard, step))
        total += int(head[3])
        n += 1
    if total != natoms:
        fail('{} shards hold {} atoms, expected {}'.format(n, total, natoms))
    return path, n


def replace_slot(words, i, value):
    if i >= len(words):
        fail('line is shorter than expected: ' + ' '.join(words))
    words[i] = value


def build(text, row, snapshot, shards, timeout=None, run=None):
    out, done = [], set()
    missing = [c for c in list(STATE.values()) + ['Time', 'Dt', 'v_SLsteps'] if c not in row]
    if missing:
        fail('thermo output lacks ' + ' '.join(missing))
    r = {k: row[c] for k, c in STATE.items()}
    if float(row['v_SLpB']) == 0.0:
        fail('v_SLpB = 0 in the source row')
    r['sl_time'] = repr(float(row['v_SLsteps']) * 1e-15)
    step = row['Step']
    for line in text.splitlines():
        words = line.split()
        if line.startswith('variable active '):
            out.append('variable active equal step>' + step)
            continue
        if line.startswith('read_sldump ') or line.startswith('run_style '):
            continue
        if line.startswith('comm_modify vel yes'):
            out += [line, 'read_sldump {} {} x y z vx vy vz fx fy fz q i_tlast i2_label d_mindist nfile {}'.format(
                snapshot, step, shards)]
            done.add('comm_modify vel yes')
            continue
        if line.startswith('reset_timestep '):
            out.append('reset_timestep {} time {}'.format(step, row['Time']))
            done.add('reset_timestep')
            continue
        if line.startswith('timestep '):
            out.append('timestep ' + row['Dt'])
            done.add('timestep')
            continue
        if words[:1] == ['region'] and words[2:3] == ['kmsphere']:
            for i, name in REGION.items():
                replace_slot(words, i, r[name])
            out.append(' '.join(words))
            done.add('region kmsphere')
            continue
        if words[:1] == ['fix'] and words[3:4] == ['wall/mdhb']:
            shift = 1 if words[5] == 'morse' else 0
            replace_slot(words, 14 + shift, r['Tblgas'])
            replace_slot(words, 15 + shift, r['Tbl'])
            for key in ('coupling', 'bathframe', 'liquidheat', 'liquidk'):
                if key not in words:
                    fail('fix wall/mdhb has no {} keyword; state the model explicitly in the source input'.format(key))
            if 'recoilpending' in words:
                i = words.index('recoilpending')
                del words[i:i + 2]
            if 'recoiltime' in words and not re.fullmatch(r'0+(\.0*)?', words[words.index('recoiltime') + 1]):
                if 'f_wall[13]' not in row:
                    fail('recoiltime > 0 needs f_wall[13] in the thermo output')
                words += ['recoilpending', row['f_wall[13]']]
            out.append(' '.join(words))
            done.add('fix wall/mdhb')
            continue
        if line.startswith('timer timeout '):
            out.append('timer timeout {} every 1000'.format(timeout or words[2]))
            done.add('timer timeout')
            continue
        if words[:1] == ['run'] and len(words) >= 2:
            if 'run' in done:
                fail('source input holds more than one run command')
            out += ['run_style restartverlet', 'run {}'.format(run) if run else line]
            done.add('run')
            continue
        out.append(line)
    need = {'comm_modify vel yes', 'reset_timestep', 'timestep', 'region kmsphere', 'fix wall/mdhb', 'timer timeout', 'run'}
    if need - done:
        fail('source input has no line for: ' + ', '.join(sorted(need - done)))
    return '\n'.join(out) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', required=True)
    p.add_argument('--log', required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--dump', required=True, help='per-rank template with percent and star wildcards')
    p.add_argument('--natoms', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--timeout')
    p.add_argument('--run', type=int)
    p.add_argument('--replace', action='append', default=[], metavar='OLD=NEW', help='path substitutions in the copied text')
    args = p.parse_args()
    if args.step % 1000:
        fail('continue only from a multiple of 1000 (dt/reset, thermo and checkpoints)')
    row = thermo_row(args.log, args.step)
    snapshot, shards = count_shards(args.dump, args.step, args.natoms)
    text = Path(args.input).read_text()
    for item in args.replace:
        old, new = item.split('=', 1)
        text = text.replace(old, new)
    out = Path(args.out)
    if out.exists():
        fail('{} exists'.format(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(text, row, snapshot, shards, args.timeout, args.run))
    print('{}: step {}, {} shards, t = {:.6f} ns'.format(out, args.step, shards, float(row['Time']) * 1e-6))


if __name__ == '__main__':
    main()
