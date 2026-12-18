#!/usr/bin/env python3
"""Build and verify the PRC v8 spin inputs before starting any fits."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import tempfile

import numpy as np
import pandas as pd


# Digests of the archived spin inputs. For NPZ files use the arrays themselves
# to avoid depending on the compressor or the ZIP headers.
ARRAY_DIGESTS = {
    'nlo.npz': 'e70bd340f3f7deb7117ee80300bd677702ad8b5defe7f8cfb8dee9505e243ee2',
    'v7_network.npz': 'a75b6e41bf679f76c453306453ace344f637ede691d3abbc09d3817d70d64523',
}
FILE_DIGESTS = {
    'setup.json': 'f37df2f0c51387809f394ac049916a18c56d257dca1f0ada950ef84c25e615cd',
    'archived_UU.csv': '06c999da720c44f559b3de6d86587af0ca84bac5f0c5cf8247107b13f8c268d3',
    'clas_table_v.csv': 'c83d4ea00832442c8dbc352d82ea24faacbc3e29c3910dc47056174e6d265255',
    'measurement_rows.csv': '025eb3dc6513063ebdaa476c5f2230e827d0a223201b6ed80d3a2debd5f34ab8',
    'real.csv': '7f4d6bf8fccff9fe460c50bf566873aa71b39b8c4c325eb5e106ff544be1d357',
    'helicity.csv': '527ff7e9e4e52d09f1963ce1aa051b67c37fe4cf1a8ac9cefc1361f0c89fa869',
    'nearby.csv': 'f2483ba26e1d1e3a72a04533ef6c06da3d410824e76e59d4a6f8ff7783e15b16',
    'local_terms.csv': 'a5fac96affbc87c47acda2906157d321efeeded02d120391b5683d1785c0da61',
}


def check_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch in {path}')


def check_arrays(path):
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as arrays:
        for name in sorted(arrays.files):
            a = arrays[name]
            digest.update(repr((name, a.shape, a.dtype.str)).encode())
            digest.update(a.tobytes())
    if digest.hexdigest() != ARRAY_DIGESTS[path.name]:
        raise ValueError(f'Array mismatch in {path}')


def build_operators(root, keys, meta):
    index = root / 'index.json'
    check_file(index, meta['nlo_source_index'])
    rows = json.loads(index.read_text())['entries']
    by_key = {(r['xi'], r['Q2']): r for r in rows}
    if len(rows) != 102 or set(by_key) != set(keys):
        raise ValueError('The experimental kinematics and NLO operator keys disagree')
    stacks = {k: [] for k in ('reference_x', 'reference_weights',
                              'nominal_x', 'nominal_weights')}
    for key in keys:
        row = by_key[key]
        path = root / row['file']
        check_file(path, row['sha256'])
        check_file(root / row['validation_file'], row['validation_sha256'])
        with np.load(path, allow_pickle=False) as op:
            if (op['xi'].item(), op['Q2'].item()) != key:
                raise ValueError(f'Wrong kinematics in {path}')
            for name, stack in stacks.items():
                # Convert both real and imaginary components to the BMK
                # convention once. Leave the integration grids unchanged.
                v = op[name]
                stack.append(-v if name.endswith('_weights') else v)
    return {k: np.stack(vals) for k, vals in stacks.items()}


def v7_predictions(real, state, bank, meta):
    """Independent inference using the released FiLM checkpoint and nominal rows."""
    def layer(u, key):
        return u @ state[key + '.weight'].T + state[key + '.bias']

    i = real.bank.to_numpy()
    x = bank['nominal_x'][i]
    z = np.column_stack(((real.xi**2 - .18) / .18,
                         (real.t_GeV2 - meta['t_mean']) / meta['t_std']))
    h = np.tanh(layer(np.concatenate((x, -x), axis=1)[..., None], 'input'))
    for j in range(2):
        u = np.tanh(layer(z, f'conditioners.{j}.0'))
        p, q = np.split(layer(u, f'conditioners.{j}.2'), 2, axis=-1)
        h += .5 * np.tanh((1 + p[:, None]) * layer(h, f'blocks.{j}') + q[:, None])
    pos, neg = np.split(layer(h, 'output'), 2, axis=1)
    fields = .5 * (pos + neg * [-1., -1., 1.]) * ((1 - x*x)**2)[..., None]
    return np.einsum('bacy,byc->ba', bank['nominal_weights'][i], fields)


def validated_columns(path, names, computed, atol):
    # Preserve the historical decimal serialization after reevaluation so that
    # a change in BLAS or libm rounding cannot change the inputs to a fit.
    old = pd.read_csv(path, float_precision='round_trip')[names]
    np.testing.assert_allclose(computed, old.to_numpy(), atol=atol, rtol=0,
                               equal_nan=False, err_msg=path.name)
    print(f'{path.name} {names} max absolute difference '
          f'{np.max(np.abs(computed - old.to_numpy())):.3g}')
    return old


def historical_float(token):
    """Reproduce pandas 2.2.3 default C parsing for these checksum-bound decimals."""
    # The archived parser counts up to 17 digits, including leading zeros.
    # Separate binary64 operations avoid a fused multiply-add on Apple silicon.
    mantissa, _, exponent = token.lower().partition('e')
    whole, _, fraction = mantissa.lstrip('+-').partition('.')
    digits = (whole + fraction)[:17]
    value = 0.0
    for digit in digits:
        value = value * 10.0 + int(digit)
    places = len(digits) - len(whole) - int(exponent or 0)
    value /= 10.0 ** places
    return -value if token.startswith('-') else value


def build(repo, dest):
    spin = repo / 'prc_v8' / 'spin'
    source = spin / 'inputs'
    for name in ('setup.json', 'measurement_rows.csv', 'archived_UU.csv', 'clas_table_v.csv'):
        check_file(source / name, FILE_DIGESTS[name])
        shutil.copyfile(source / name, dest / name)
    meta = json.loads((dest / 'setup.json').read_text())
    exp = repo / 'data' / 'experimental'
    summary = exp / 'final_summary_by_DNN.csv'
    check_file(summary, meta['source_DNN'])
    s = pd.read_csv(summary, float_precision='round_trip')
    s = s[(s.QQ > 1.5) & (4 * s.t.abs() <= s.QQ)].reset_index(drop=True)
    real = pd.DataFrame(dict(source_set=s['Set #'], k_GeV=s.k, xB=s.x_b,
                             xi=s.x_b / (2 - s.x_b), t_GeV2=s.t, Q2_GeV2=s.QQ,
                             ReH_source=s['Pred ReH'], sigma_reported=s['Pred ReH Std']))
    keys = {}
    ids = [keys.setdefault(k, len(keys)) for k in zip(real.xi, real.Q2_GeV2)]
    real['bank'] = ids
    bank = build_operators(exp / 'banks', keys, meta)
    np.savez_compressed(dest / 'nlo.npz', **bank)
    with np.load(repo / 'analysis' / 'checkpoints' / 'local_cff.npz', allow_pickle=False) as f:
        state = dict(f)
    np.savez_compressed(dest / 'v7_network.npz', **state)
    for name in ARRAY_DIGESTS:
        check_arrays(dest / name)
    pred = v7_predictions(real, state, bank, meta)
    cols = ['ReH_v7', 'ImH_v7']
    real[cols] = validated_columns(source / 'real.csv', cols, pred, 1e-11)
    real['bank'] = real.pop('bank')
    real.to_csv(dest / 'real.csv', index=False, lineterminator='\n')

    rows = pd.read_csv(dest / 'measurement_rows.csv', float_precision='round_trip')
    systematic = np.maximum(rows.xsec_diff_errsyst_plus.abs(),
                            rows.xsec_diff_errsyst_minus.abs())
    np.testing.assert_allclose(rows.xsec_diff_err, np.hypot(rows.xsec_diff_errstat, systematic),
                               atol=3e-16, rtol=0, equal_nan=False)
    clas = pd.read_csv(dest / 'clas_table_v.csv', float_precision='round_trip')
    for label in ('LU', 'UL', 'LL'):
        sigma = np.hypot(clas['stat_' + label], clas['syst_' + label])
        np.testing.assert_allclose(clas['sigma_' + label], sigma,
                                   atol=3e-16, rtol=0, equal_nan=False)

    def select(frame, prefixes):
        selected = frame[frame.experiment.str.startswith(prefixes)].iloc[:, :9]
        return selected.sort_values('source_set', kind='stable', ignore_index=True)

    helicity = select(rows, ('e1-', 'E07'))
    response = runpy.run_path(str(spin / 'helicity.py'))['response']
    coeff = response(helicity.k, helicity.q_squared, helicity.x_b, helicity.t,
                     np.deg2rad(helicity.phi_deg))
    cols = ['iH', 'iE', 'iHt']
    helicity[cols] = validated_columns(source / 'helicity.csv', cols, coeff, 1e-15)
    helicity.to_csv(dest / 'helicity.csv', index=False, lineterminator='\n')

    # Only these four columns are sensitive to contraction in the two default reads.
    measurements = pd.read_csv(dest / 'measurement_rows.csv', engine='c',
                               converters={'xsec_diff_err': historical_float})
    nearby = select(measurements, ('E12', 'E00'))
    nearby.to_csv(dest / 'nearby.csv', index=False, lineterminator='\n')
    full = pd.read_csv(summary, engine='c', converters=dict.fromkeys(
        ('Pred dvcs Std', 'Pred ReE', 'Pred ReHt'), historical_float))
    terms = ['Set #', 'Pred dvcs', 'Pred dvcs Std', 'Pred ReE', 'Pred ReHt']
    full.loc[full['Set #'].isin(real.source_set), terms].to_csv(
        dest / 'local_terms.csv', index=False, lineterminator='\n')
    for name, digest in FILE_DIGESTS.items():
        check_file(dest / name, digest)
    print(f'Verified {len(real)} real CFF points, {len(keys)} NLO rows, '
          f'{len(helicity)} helicity and {len(nearby)} nearby measurements.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True, help='repository root')
    parser.add_argument('--out', type=Path, required=True, help='new or empty inputs directory')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f'Output must be an empty or absent directory, got {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / 'inputs'
        dest.mkdir()
        build(args.repo.resolve(), dest)
        dest.replace(out)


if __name__ == '__main__':
    main()
