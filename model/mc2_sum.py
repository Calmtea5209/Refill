# Sums the output of mc2 runs (counts of inputs, sigma reached, tiles that wait).  usage: python3 mc2_sum.py mc2_output.txt
import re,collections,sys
d=collections.defaultdict(lambda:[0]*7); sig=collections.defaultdict(lambda:[0]*12); tk=collections.defaultdict(lambda:[0]*12); bad=[]
for l in open(sys.argv[1]):
    m=re.match(r'NT (\d+) T \d C \d R (\d) n (\d+) fence (\d) cap (\d+) from \d+: inputs (\d+) ok (\d+) stop_below (\d+) raw_stop (\d+) corrupt (\d+) two_tiles_wait (\d+) states (\d+) \| sigma([ \d]+)\| takes([ \d]+)',l)
    if not m: bad.append(l.strip()); continue
    k=m.group(1,2,3,4,5)
    for i in range(7): d[k][i]+=int(m[6+i])
    for i,v in enumerate(m[13].split()): sig[k][i]+=int(v)
    for i,v in enumerate(m[14].split()): tk[k][i]+=int(v)
for k in d: print('NT R n fence cap',k,'inputs ok below raw corrupt two states',d[k],'sigma',sig[k][:7],'takes',tk[k][:7])
print('other lines:',bad[:5],len(bad))
