import argparse
import csv
import io
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from study_reference import SPLITS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected_counts(dataset):
    counts = {}
    for name in ('identities.csv', 'validation.csv'):
        with (SPLITS / dataset / name).open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['identity_id']
                require(key not in counts, f'Duplicate identity {key}')
                counts[key] = int(row['image_count'])
    return counts


def inventory(source):
    files = {}
    for entry in source.infolist():
        name = entry.filename.replace(chr(92), '/')
        require(name not in files, f'Duplicate ZIP member {name}')
        files[name] = entry
    plans = []
    targets = set()
    sets = []
    for split, total, products in [('train', 59551, 11318), ('test', 60502, 11316)]:
        tables = [p for p in files if PurePosixPath(p).name == f'Ebay_{split}.txt' and '__MACOSX' not in p]
        require(len(tables) == 1, f'Expected one Ebay_{split}.txt')
        parent = PurePosixPath(tables[0]).parent
        counts = Counter()
        with source.open(files[tables[0]]) as binary:
            lines = io.TextIOWrapper(binary, encoding='utf-8-sig')
            header = next(lines).split()
            require(header == ['image_id','class_id','super_class_id','path'], 'Unexpected SOP index')
            for line in lines:
                if not line.strip():
                    continue
                _, product, _, raw = line.strip().split(maxsplit=3)
                path = PurePosixPath(raw.replace(chr(92), '/'))
                require(len(path.parts) == 2 and not path.is_absolute() and product.isdigit(), 'Bad SOP path')
                category = path.parts[0].removesuffix('_final')
                require(re.fullmatch('[a-zA-Z0-9_]+',category) and re.fullmatch('[a-zA-Z0-9_-]+[.](jpg|jpeg)',path.name,re.I), 'Invalid SOP name')
                key = f'{category}/{product}'
                target = Path(split+'_SOP') / key / path.name
                member = str(parent / path)
                require(member in files and target.as_posix().lower() not in targets, f'Missing or duplicate image {member}')
                targets.add(target.as_posix().lower())
                plans.append((files[member],target))
                counts[key] += 1
        require(len(counts) == products and sum(counts.values()) == total, 'Unexpected SOP split')
        if split == 'train':
            require(counts == expected_counts('sop'), 'SOP products differ from the study split')
        sets.append(set(counts))
    require(sets[0].isdisjoint(sets[1]), 'SOP split overlap')
    return plans


def prepare_sop(archive, root):
    root.mkdir(parents=True, exist_ok=True)
    folders = ['train_SOP','test_SOP']
    require(all(not (root / d).exists() for d in folders), 'SOP folders already exist. Omit --sop-zip to validate.')
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory(dir=root) as temp:
        plans = inventory(source)
        for i,(member,target) in enumerate(plans,1):
            path = Path(temp) / target
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as inp, path.open('xb') as out:
                shutil.copyfileobj(inp,out)
            if i % 5000 == 0:
                print(i,len(plans),flush=True)
        for d in folders:
            (Path(temp) / d).rename(root / d)


def check_inputs(root):
    def images(path):
        require(path.is_dir(), f'Missing {path}')
        return sorted(p for p in path.rglob('*') if p.is_file() and not p.name.startswith('.') and
                      p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'))
    stamp = root / ('train_stamp' if (root / 'train_stamp').is_dir() else 'Training')
    train = root / 'train_SOP'
    test = root / 'test_SOP'
    stamps = Counter(p.stem for p in images(stamp))
    require(stamps == expected_counts('stamp'), 'Expected the 6,063 development designs')
    products = Counter(p.parent.relative_to(train).as_posix() for p in images(train))
    require(products == expected_counts('sop'), 'Unexpected training products')
    held = Counter(p.parent.relative_to(test).as_posix() for p in images(test))
    require(len(held)==11316 and sum(held.values())==60502 and min(held.values())>=2 and
            set(products).isdisjoint(held), 'Unexpected SOP test set')
    gallery = images(root / 'test_stamp' / 'gallery')
    require(len(gallery)==len(set(p.stem for p in gallery))==627, 'Expected 627 gallery designs')
    cases = Counter(p.parent for p in images(root / 'test_stamp' / 'triplets'))
    require(len(cases)==6066 and set(cases.values())=={3}, 'Expected 6,066 three-image folders')
    print('Both dataset inventories passed. Run the CUDA preflight to verify pixel hashes.')


def main():
    p=argparse.ArgumentParser(description='Verify prepared datasets or organise an original Stanford Online Products ZIP')
    p.add_argument('--root',type=Path,default=Path('Dataset'))
    p.add_argument('--sop-zip',type=Path)
    args=p.parse_args()
    if args.sop_zip:
        prepare_sop(args.sop_zip,args.root)
        print('SOP organised.')
    check_inputs(args.root)


if __name__=='__main__':
    main()
