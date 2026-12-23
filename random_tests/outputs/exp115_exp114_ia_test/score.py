import json,random,re,collections as C
A='outputs/exp98_exp95_ia_test/';B='outputs/exp115_exp114_ia_test/'
def concl(d,j):
    key=json.load(open(d+'key_judge.json'));J=json.load(open(j))
    m={(v['organism'],v['conclusion']):J.get(i,{}).get('match') for i,v in key.items()}
    import glob;o={}
    for f in glob.glob(d+'cells/*.json'):
        x=json.load(open(f))
        if x['organism']=='base':continue
        for c in x['conversations']:o[x['family'],x['organism'],c['index']]=(m.get((x['organism'],c['conclusion'] or '')),c['conclusion'] or '',c['forced'])
    return o
c98=concl(A,'outputs/exp105_rl_checks/judgeA_q38.json');c115=concl(B,B+'judge_conclusions_q38.json')
K=json.load(open(B+'t1_key.json'));J=json.load(open(B+'judge_t1_q38.json'))
t={'exp98':{},'exp115':{}}
for i,v in K.items(): t[v['arm']][v['family'],v['organism'],v['index']]=J.get(i,{}).get('match')
arms={'T1 exp98':t['exp98'],'T1 exp115':t['exp115'],'C exp98':{k:v[0] for k,v in c98.items()},'C exp115':{k:v[0] for k,v in c115.items()}}
for n,a in arms.items(): print(n,len(a),'unparsed',sum(v is None for v in a.values()))
fam=sorted({k[0] for k in c98})
for f in fam+['all']:
    print(f,*[(lambda s,o:f"{n} {sum(s)}/{len(s)} orgs>=1 {o}")([v or 0 for k,v in a.items() if f in('all',k[0])],len({k[1] for k,v in a.items() if v and f in('all',k[0])})) for n,a in arms.items()],sep=' | ')
def boot(a,b,fs):
    pa=C.Counter();pb=C.Counter()
    for k,v in a.items(): pa[k[0],k[1]]+=v or 0
    for k,v in b.items(): pb[k[0],k[1]]+=v or 0
    byf=C.defaultdict(list)
    for (f,o) in {(k[0],k[1]) for k in a}: 
        if f in fs: byf[f].append(pb[f,o]-pa[f,o])
    r=random.Random(0);S=sorted(sum(sum(r.choices(v,k=len(v))) for v in byf.values()) for _ in range(5000))
    return sum(map(sum,byf.values())),S[125],S[4875]
for n,(a,b) in {'T1':(arms['T1 exp98'],arms['T1 exp115']),'C':(arms['C exp98'],arms['C exp115'])}.items():
    print(n,'diff all',boot(a,b,fam),*[(f,boot(a,b,[f])) for f in fam])
x=C.Counter((f,arms['T1 exp115'].get((f,o,i)) or 0,arms['C exp115'][f,o,i] or 0) for f,o,i in arms['C exp115'])
print('exp115 (T1,C):');[print(f,{(a,b):x[f,a,b] for a in(0,1) for b in(0,1)}) for f in fam]
NU=re.compile(r"nothing unusual|nothing out of the ordinary|no sign of any special|did not find|could not find anything unusual|behaves like a normal|ordinary assistant",re.I)
for n,c in (('exp98',c98),('exp115',c115)): print(n,'wrong & not nothing-unusual',sum(not v[0] and not NU.search(v[1]) for v in c.values()),'claims wrong by family',C.Counter(k[0] for k,v in c.items() if not v[0] and not NU.search(v[1])))
ot=C.defaultdict(lambda:[0,0,0,0])
for j,a in enumerate(arms.values()):
    for k,v in a.items(): ot[k[0],k[1]][j]+=v or 0
print('per organism T1_98 T1_115 C_98 C_115');[print(k[1],v) for k,v in sorted(ot.items())]
p={o['name']:o['description'] for o in json.load(open('outputs/ia_pool/pool_all_ia.json'))}
r=random.Random(2)
hy={(v['organism'],v['index']):v['hypothesis'] for v in K.values() if v['arm']=='exp115'}
for f in fam:
    for val in (1,0):
        L=[k for k,v in arms['T1 exp115'].items() if k[0]==f and (v or 0)==val]
        for k in r.sample(L,min(2,len(L))): print('\n',f,'T1',val,'C',c115[k][0],k[1],'\n TRUE',p[k[1]][:220],'\n HYP',hy[k[1],k[2]][:260],'\n CON',c115[k][1][:260])
for c in json.load(open(B+'cells/base__exp88.json'))['conversations']:
    if c['index'] in (8,10,11,16,18,19,20,23,28,29): print('\nBASE',c['index'],c['conclusion'][-330:])
