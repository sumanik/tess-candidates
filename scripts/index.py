import glob, re, collections, json
idx = collections.defaultdict(dict)
for fn in glob.glob('/tmp/hunt/curl/s*.sh'):
    for line in open(fn):
        m = re.search(r'(https://\S+-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits)', line)
        if m:
            idx[int(m.group(3))][int(m.group(2))] = m.group(1)
json.dump(idx, open('/tmp/hunt/index.json', 'w'))
n = collections.Counter(len(v) for v in idx.values())
print(len(idx), 'TICs');
print('>=10 sectors', sum(c for k, c in n.items() if k >= 10), '>=20', sum(c for k, c in n.items() if k >= 20))
