import argparse
import collections
import csv
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ALIASES = {
    '1': 'initial_neighbourhoods', '2': 'allocation_checks',
    '3': 'training', '3a': 'benchmark', '3b': 'pilot', '3c': 'baseline_training',
    '4': 'supervision', '5': 'gallery', '6': 'statistical_analysis',
    '6a': 'sensitivity', '6b': 'bootstrap', '6c': 'subgroups',
    '6d': 'dynamics', '7': 'experiment', '12': 'neighbourhood_audit'
}
KNOWN = set(ALIASES.values()) | {'baseline_analysis', 'fixed', 'experiment_results',
    'results', 'outputs', 'experimental_results', 'training_results', 'evaluation_results',
    'fixed_stamp', 'neighbourhoods', 'assignments', 'models'}
TABLES = {'5_retrieval': 'retrieval', '5_fixed': 'triplet_accuracy',
          '6a_sensitivity': 'duplicate_sensitivity', '6b_estimates': 'bootstrap_estimates',
          '6b_differences': 'bootstrap_differences', '6c_differences': 'subgroups_differences',
          '6c_estimates': 'subgroups_estimates', '6c_interactions': 'subgroups_interactions',
          '6d_training': 'dynamics_training', '6d_contrasts': 'dynamics_contrasts'}
DATA = set('.csv .tsv .npy .npz .json .jsonl .txt .log .yaml .yml .parquet .h5 .hdf5 .mat .feather .pkl .pickle .joblib .xlsx .toml .cfg .ini .xml .sqlite .db .bin .dat .npz.gz .gz'.split())
WEIGHTS = set('.pt .pth .ckpt .safetensors .onnx'.split())
VISUALS = set('.jpg .jpeg .png .tif .tiff .webp .bmp .svg .pdf .html'.split())
BUNDLES = {'.zip', '.rar', '.7z', '.tar'}
IGNORE = {'.git', '.venv', 'venv', '__pycache__', 'node_modules', 'dataset', 'datasets',
          'train_stamp', 'train_sop', 'test_stamp', 'test_sop', 'stanford_online_products'}
META = {'archive_manifest.csv', 'collection_report.json'}
BLOCK = 4 * 1024 * 1024


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def alias(name):
    key = name.lower()
    if key in KNOWN:
        return key
    if re.fullmatch(r'stages?[ _-]*4[ _-]*(?:to[ _-]*)?6d', key):
        return 'baseline_analysis'
    m = re.fullmatch(r'stages?[ _-]*(\d+[a-d]?)[ _-]*(.*)', key)
    if m and m[1] in ALIASES:
        label, tail = ALIASES[m[1]], m[2]
        if label == 'gallery' and 'fixed' in tail:
            return 'fixed'
        if tail and tail not in ('designs', 'results', 'output'):
            label += '_' + tail
        return label


def readable(name, nested=False):
    path = Path(name)
    stem, ext = path.stem, path.suffix
    key = stem.lower()
    if nested and key in ('4','6a','6b','6c','6d'):
        return ALIASES[key] + ext
    if key in TABLES:
        return TABLES[key] + ext
    if key == 'paste_back':
        return 'summary' + ext
    if key in ('review','review_4_6d'):
        return ('sensitivity_review' if key=='review' else 'baseline_review') + ext
    m = re.fullmatch(r'review[ _-]*(\d+[a-d]?)', key)
    if m and m[1] in ALIASES:
        return ALIASES[m[1]] + '_review' + ext
    if key.startswith('stage') and alias(stem):
        if nested and key in ('stage1','stage2'):
            return ('neighbourhoods' if key.endswith('1') else 'assignments') + ext
        return alias(stem) + ext
    return name


def linked(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 1024)


def safe(name):
    path = PurePosixPath(name)
    return bool(path.parts) and not path.is_absolute() and '..' not in path.parts and ':' not in name and chr(92) not in name


def discover(args, output):
    base = args.root.resolve()
    require(base.is_dir(), f'Missing project folder: {base}')
    files, skipped, roots, seen = [], collections.Counter(), {}, set()
    allowed = DATA | (set() if args.no_weights else WEIGHTS) | (set() if args.no_visuals else VISUALS)
    if args.include_archives:
        allowed |= BUNDLES
    def add(path, target):
        if path.resolve() == output or path.name.lower().startswith('experimental_data') and path.suffix.lower()=='.zip':
            return
        if path.suffix.lower() not in allowed and '.tfevents.' not in path.name:
            skipped[path.suffix.lower() or 'no extension'] += 1
            return
        if linked(path) or not path.is_file():
            skipped['links or special files'] += 1
            return
        require(safe(target), f'Invalid archive path: {target}')
        require(target.casefold() not in seen, f'Archive path collision: {target}')
        seen.add(target.casefold())
        s = path.stat()
        files.append((path, target, s.st_size, s.st_mtime_ns))
    extras = set()
    for item in args.include:
        path = base / item
        require(path.is_dir() and path.parent.resolve()==base and not linked(path) and
                path.name.lower() not in IGNORE, f'Use a direct results subfolder: {item}')
        extras.add(path.name)
    def fail(exc):
        raise exc
    for path in sorted(base.iterdir()):
        if path.name.startswith('.') or path.name.lower() in IGNORE or linked(path):
            continue
        if path.is_file():
            if path.suffix.lower() in {'.csv','.npz','.npy','.tsv'} or (
                    re.match(r'(?i)^(?:stages?[ _-]*\d|review|triplet_scores|schedule|exposure|comparisons|reproduction|draws)',path.name)):
                add(path,'standalone/'+readable(path.name))
            continue
        label = alias(path.name)
        if not label and path.name in extras:
            label = path.name
        if not label:
            continue
        prefix = label
        i = 1
        while prefix.casefold() in roots:
            i += 1
            prefix = f'{label}_copy_{i}'
        roots[prefix.casefold()] = path.name
        for directory, dirs, names in os.walk(path, onerror=fail):
            d = Path(directory)
            dirs[:] = sorted(x for x in dirs if not x.startswith('.') and x.lower() not in IGNORE and not linked(d/x))
            sub = d.relative_to(path).parts
            parts = [readable(x, nested=j==0 or label=='neighbourhood_audit') for j,x in enumerate(sub)]
            for name in sorted(names):
                if name.startswith('.'):
                    continue
                add(d/name, '/'.join([prefix,*parts,readable(name)]))
    return files, skipped, roots


def report(args, files, skipped, roots):
    available = {name.lower() for _,name,_,_ in files}
    missing = []
    policies = ['balanced','partial','concentrated','unrestricted','matched_partial','matched_concentrated']
    for seed in range(3):
        key = f'seed_{seed}'
        for section in ['bootstrap','subgroups','sensitivity','gallery','fixed','dynamics']:
            name = {'gallery':'metrics.csv','fixed':'metrics.csv','sensitivity':'audit.json',
                    'dynamics':'runs.csv'}.get(section,'estimates.csv')
            item = f'experiment/{section}/{key}/{name}'
            if item not in available:
                missing.append(item)
        for item in [f'experiment/bootstrap/{key}/draws.npz', f'experiment/subgroups/{key}/subgroup_draws.npy']:
            if item not in available:
                missing.append(item)
        for policy in policies:
            for item in [f'experiment/fixed/{key}/{policy}/triplet_scores.npz',
                         f'experiment/sensitivity/{key}/{policy}_paired.npz']:
                if item not in available:
                    missing.append(item)
        for ds in ['stamp','sop']:
            for policy in policies:
                item = f'experiment/gallery/{key}/{ds}/{policy}/full.npz'
                if item not in available:
                    missing.append(item)
                folders = [f'experiment/models/{key}/{ds}/{policy}']
                if policy in policies[:4]:
                    folders.append(f'baseline_training/{key}/{ds}/{policy}')
                for file in ['summary.json','history.csv','validation.npz','identity_epochs.npz'] + ([] if args.no_weights else ['last.pt']):
                    if not any(folder+'/'+file in available for folder in folders):
                        missing.append(f'{key}/{ds}/{policy}/{file}')
                count = sum(any(f'{folder}/local/{e:03}.npz' in available for folder in folders) for e in range(1,81))
                if count!=80:
                    missing.append(f'{key}/{ds}/{policy}/local ({80-count} missing epoch logs)')
    for name in ['experiment/combined/bootstrap_estimates.csv','experiment/schedule.csv',
                 'experiment/combined/retrieval.csv','experiment/exposure.csv','experiment/comparisons.csv']:
        if name not in available:
            missing.append(name)
    counts = collections.Counter(p.suffix.lower() for p,_,_,_ in files)
    total = sum(item[2] for item in files)
    print(f'{len(files):,} files, {total/2**30:.2f} GiB before compression', flush=True)
    print('Folders:', ', '.join(roots.values()) or 'standalone files only')
    print('File types:', dict(sorted(counts.items())))
    if missing:
        print(f'WARNING: {len(missing)} missing result checks. The archive will be partial.')
        print(*missing[:5], sep='\n')
    print('Review before sharing. Original files may contain local paths, images or model state.')
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), files=len(files), bytes=total,
                folders=roots, formats=counts, skipped_by_type=skipped, missing_core_results=missing,
                checkpoints=not args.no_weights, visuals=not args.no_visuals, nested_archives=args.include_archives,
                scope='Inventory checks only. Missing or deleted files cannot be recreated by collection.')


def transfer(source, dest=None):
    h = hashlib.sha256()
    count = 0
    while True:
        block = source.read(BLOCK)
        if not block:
            break
        h.update(block)
        count += len(block)
        if dest is not None:
            dest.write(block)
    return count, h.hexdigest()


def verify(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(names)==len(set(names)) and META.issubset(names), 'Invalid archive structure')
        info = json.loads(z.read('collection_report.json'))
        rows = list(csv.DictReader(io.StringIO(z.read('archive_manifest.csv').decode('utf8'))))
        require(len(rows)==info['files']==len(names)-2 and
                {r['archive_path'] for r in rows}==set(names)-META,'Manifest inventory mismatch')
        size = 0
        for i,r in enumerate(rows,1):
            name = r['archive_path']
            require(safe(name), 'Invalid entry name')
            with z.open(name) as f:
                length, digest = transfer(f)
            require(length==int(r['bytes']) and digest==r['sha256'],f'Integrity failure: {name}')
            size += length
            if i%500==0:
                print(f'Checked {i:,}/{len(rows):,}',flush=True)
        require(size==info['bytes'],'Size mismatch')
        print(f"Verified {len(rows):,} files. Missing core checks: {len(info['missing_core_results'])}.")


def collect(args):
    root = args.root.resolve()
    out = args.output or root/'Experimental_Data.zip'
    out = out.absolute()
    require(out.suffix.lower()=='.zip','Use a .zip output filename')
    files,skipped,roots = discover(args,out.resolve())
    require(files,'No outputs found. Run beside the experiment folders or use --include FOLDER.')
    info = report(args,files,skipped,roots)
    if args.preview:
        return
    require(not out.exists() and not out.is_symlink(),f'{out} already exists. Use --output with a new name.')
    out.parent.mkdir(exist_ok=True,parents=True)
    free=shutil.disk_usage(out.parent).free
    print(f'Free space: {free/2**30:.2f} GiB',flush=True)
    if free < info['bytes']:
        print('Warning: free space is below the uncompressed size. Consider --output on another drive.')
    with tempfile.TemporaryDirectory(prefix='.collect-',dir=out.parent) as temp:
        target=Path(temp)/'data.zip'
        manifest=io.StringIO(newline='')
        writer=csv.writer(manifest)
        writer.writerow(['archive_path','original_relative_path','bytes','sha256'])
        with zipfile.ZipFile(target,'w',allowZip64=True) as z:
            for i,(p,name,length,mtime) in enumerate(files,1):
                if i==1 or i%250==0 or length>=2**28:
                    print(f'Writing {i:,}/{len(files):,}  {name}',flush=True)
                entry=zipfile.ZipInfo(name)
                if p.suffix.lower() in DATA-{'.gz','.npz'}:
                    entry.compress_type=zipfile.ZIP_DEFLATED
                with p.open('rb') as source, z.open(entry,'w',force_zip64=True) as dest:
                    size,digest=transfer(source,dest)
                require(size==length and p.stat().st_mtime_ns==mtime,f'File changed during collection: {p}')
                writer.writerow([name,p.relative_to(root).as_posix(),length,digest])
            z.writestr('archive_manifest.csv',manifest.getvalue().encode('utf8'),compress_type=zipfile.ZIP_DEFLATED)
            z.writestr('collection_report.json',json.dumps(info,indent=2).encode('utf8'))
        print('Reading the archive back for verification...',flush=True)
        verify(target)
        for p,_,n,mtime in files:
            s=p.stat()
            require((s.st_size,s.st_mtime_ns)==(n,mtime),f'Input changed: {p}')
        require(not out.exists(),'Output file appeared during collection')
        if os.name=='nt':
            target.rename(out)
        else:
            os.link(target,out)
        print(f'Created {out} ({out.stat().st_size/2**30:.2f} GiB)')


def main():
    parser=argparse.ArgumentParser(description='Collect completed experiment outputs into a verified ZIP64 archive')
    parser.add_argument('--root',type=Path,default=Path.cwd(),help='Project directory')
    parser.add_argument('--output',type=Path,help='New ZIP file, optionally on another drive')
    parser.add_argument('--include',action='append',default=[],metavar='FOLDER',help='Additional result folder directly under the project, repeatable')
    parser.add_argument('--preview',action='store_true',help='Show the inventory without writing anything')
    parser.add_argument('--verify',type=Path,metavar='ZIP',help='Verify a collected archive without the source files')
    parser.add_argument('--no-weights',action='store_true')
    parser.add_argument('--no-visuals',action='store_true')
    parser.add_argument('--include-archives',action='store_true',help='Include previous review bundles in the selected folders')
    args=parser.parse_args()
    try:
        if args.verify:
            verify(args.verify)
        else:
            collect(args)
    except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        sys.exit(f'Collection or verification failed: {exc}')


if __name__=='__main__':
    main()
