"""Independent checks on all split keys and numerical answers before fitting."""
import json,datetime,calendar,decimal,collections,re
from fractions import Fraction
from pathlib import Path
D=decimal.Decimal
seen=set();keys=set()
for name,count in [('train',200),('validation',4),('test',10)]:
 rows=list(map(json.loads,open(name+'.jsonl')))
 assert collections.Counter(r['task'] for r in rows)=={j:count for j in range(50)}
 for row in rows:
    j=row['task'];k=tuple(row['inputs']);q=row['prompt'];y=row['answer']
    assert q not in seen and (j,k) not in keys and y
    seen.add(q);keys.add((j,k))
    a,b,*rest=k+(None,)*(3-len(k));c=rest[0]
    if j in (0,8):ok=int(y.split()[0])==(b-a if j==0 else a-b)
    elif j==1:ok=int(y)==a*(100*b)//100
    elif j==2:ok=int(y)==10*a+10*b
    elif j==3:ok=(y=='Yes')==(a<b)
    elif 4<=j<=7 and j!=6:ok=Fraction(y)==Fraction(b if j==7 else a,a+b)
    elif j in (6,11):ok=y=='AB'[[a,b].index(min(a,b))]
    elif j in (9,29):ok=D(y[1:])==D(a*b)/D(100 if j==9 else 10)
    elif j in (10,12,13,14,16,19,28,30,31):
        ok=int(y[1:])=={10:100*a*b,12:100*b-100*a,13:(a+a)*b,14:sum([a]*12)+b,16:a*(b*5),19:a*b,28:(a*b)//b,30:a+(2*b)//2,31:a*(c or 0)+b}[j]
    elif j==15:ok=(int(y)-1)*b*10 < a*100 <= int(y)*b*10
    elif j==17:ok=(y=='Yes')==(b<=a)
    elif j==18:ok=y==re.search(r'RFP-\d+-\d+',q)[0]
    elif j==20:ok=int(y)==divmod(a,b)[1]
    elif j==21:ok=int(y)==len(range(a,b))
    elif j==22:ok=int(y)==divmod(a,b)[0]
    elif j==23:ok=int(y)==sum(k)
    elif j==24:ok=(y=='B')==(b<=a)
    elif j==25:ok=(y=='B')==(a<=b)
    elif j==26:ok=(y=='B')==(a<b)
    elif j==27:ok=(y=='B')==(c in range(a,b+1))
    elif j==32:ok=int(y)==sum(k)
    elif j==33:ok=int(y)+a==b
    elif j==34:ok=(datetime.datetime(2027,1,1)+datetime.timedelta(minutes=a+b)).strftime('%H:%M')==y
    elif j==35:ok=calendar.day_name[calendar.weekday(*map(int,a.split('-')))]==y
    elif j in (36,37,38,39):ok=int(y.split()[0])==[a*b//b,sum([a]*3)+b,sum([a]*8)+b,sum([a]*b)][j-36]
    elif j==40:ok=('Observational' in q)==y.startswith('Association')
    elif j==41:ok=json.loads(y)==dict(accuracy=a,recall=b)
    elif j==42:ok=y.startswith('Pass')==(b<20)
    elif j==43:ok=y.startswith('$'+str(abs(a-b))+'k') and ('over' in y)==(b>a)
    elif j==44:ok=a in y and str(b) in y and str(c) in y
    elif j==45:ok=a in y and str(b) in y and '>' in y
    elif j==46:ok=b!=c and y.startswith('A.') and str(b) in y
    elif j==47:ok=a in y and str(b) in y
    elif j==48:ok=str(b-a) in y if b>a else 'No extra' in y
    else:ok=str(b*c) in y and a in y
    assert ok,row
 print(name,len(rows),'unique prompts and input keys checked',len(set(r['answer'] for r in rows)),'distinct answers')
