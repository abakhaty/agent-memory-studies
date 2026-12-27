import random,json,math,datetime
DOM="experiments metrics markets budget proposals python memory dining calendar kitchen".split()
# Each row contains two training stems, one reserved test stem and an exact answer.
def cases(r):
 a,b=r.sample(range(2,91),2);x,y=sorted((a,b));n=r.randint(3,20);c=r.randint(1,95)
 u,v=r.sample(range(1,100),2);t=r.randrange(1440)
 d=datetime.date(2027,1,1)+datetime.timedelta(r.randrange(365))
 hm=lambda z:f'{z%1440//60:02}:{z%60:02}'
 A=lambda cond:'A' if cond else 'B'
 Y=lambda cond:'Yes' if cond else 'No'
 return [
 ((a,b),f'Conversion {a}% to {b}%. Change in pp?',f'Test {b}% vs baseline {a}%. Lift in pp?',f'Control converts at {a}%, treatment at {b}%. Treatment minus control in percentage points?',f'{b-a} pp'),
 ((a,n),f'{a}% of {n*100} leads converted. Count?',f'Conversions at {a}% of {n*100} signups?',f'Of {n*100} prospects, {a}% activated. How many activated?',a*n),
 ((x,y),f'A/B sample sizes {x*10} and {y*10}. Total?',f'Disjoint arms {x*10}, {y*10}. Combined N?',f'Randomized {x*10} controls plus {y*10} treatment users. Total participants?',(x+y)*10),
 ((u,v),f'p=0.{u:03d}, alpha=0.{v:03d}. Reject if p < alpha?',f'Strict cutoff 0.{v:03d}. Is p=0.{u:03d} significant?',f'At a strict threshold of {v/10:.1f}%, does a p-value of {u/10:.1f}% qualify?',Y(u<v)),
 ((a,b),f'{a} TP, {b} FP. Unreduced precision fraction?',f'True positives {a}, false positives {b}. Raw precision fraction?',f'Of {a+b} flagged items {b} are wrong. Give precision as correct/flagged using counts.',f'{a}/{a+b}'),
 ((a,b),f'{a} TP, {b} FN. Unreduced recall fraction?',f'Found {a}, missed {b}. Raw recall fraction?',f'Out of {a+b} positives the model found {a}. Show recall as counts with a slash.',f'{a}/{a+b}'),
 ((a,b),f'Lower loss wins. A={a}, B={b}. Winner?',f'A loss {a}, B loss {b}. Which minimizes loss?',f'Choose the better model by RMSE. Model A scored {a} and B scored {b}.',A(a<b)),
 ((a,b),f'{a} correct, {b} wrong. Errors as count/total?',f'Passed {a}, failed {b}. Raw failure fraction?',f'Evaluate error rate as an unreduced fraction for {a} hits and {b} misses.',f'{b}/{a+b}'),
 ((a,b),f'Strategy {a}% vs SPY {b}%. Excess in pp?',f'Return {a}%, benchmark {b}%. Active return in pp?',f'SPY earned {b}% while my simulation earned {a}%. How many percentage points ahead was I?',f'{a-b} pp'),
 ((a,b),f'${a*100} turnover at {b} bps. Fee?',f'Fee for {b} bp on ${a*100} traded?',f'Compute slippage in dollars on ${a*100} at {b} basis points.',f'${a*b/100:.2f}'),
 ((a,n),f'${a*100} monthly for {n} months. Principal?',f'DCA {n} deposits of ${a*100}. Total paid?',f'Sum {n} contributions of ${a*100} each ignoring returns.',f'${n*a*100}'),
 ((a,b),f'Less severe drawdown: A -{a}% or B -{b}%?',f'Which lost less, A {a}% or B {b}%?',f'Fund A fell {a}%, B fell {b}%. Which preserved more capital on equal starts?',A(a<b)),
 ((x,y),f'Income ${100*y}, costs ${100*x}. Left?',f'Cash ${100*y} less bills ${100*x}?',f'After spending ${100*x} of my ${100*y} budget, what remains?',f'${100*(y-x)}'),
 ((a,n),f'{a} commute days, two ${n} rides daily. Cost?',f'Round trip {a} days at ${n} each way. Total?',f'Each one-way trip is ${n}. Price {a} round trips.',f'${a*2*n}'),
 ((a,b),f'${a} monthly plus ${b} yearly. Annual total?',f'Annualize ${a}/mo and add ${b}/yr.',f'One service costs ${b} a year and another ${a} per month. Yearly spend?',f'${a*12+b}'),
 ((a,b),f'Target ${a*100}, saving ${b*10} monthly. Whole months needed?',f'Save ${b*10}/mo toward ${a*100}. Months rounded up?',f'Start at zero. Count deposits of ${b*10} needed to reach at least ${a*100}.',math.ceil(10*a/b)),
 ((a,b),f'Quote {a} hours at ${b*5}/hr. Total?',f'Consulting fee for {a} hours at ${5*b}/h?',f'Price a fixed bid based on ${5*b} hourly and {a} hours.',f'${a*b*5}'),
 ((a,b),f'Bid cap ${a}k, cost ${b}k. Within cap?',f'Does ${b}k fit a ${a}k ceiling?',f'The solicitation allows up to ${a*1000}. Is a ${b*1000} quote eligible on price?',Y(a>=b)),
 ((a,b),f'Extract bid ID: RFP-{a}-{b}, due Friday.',f'ID only: RFP-{a}-{b} for printing.',f'Tender reference RFP-{a}-{b}. Return the full identifier.',f'RFP-{a}-{b}'),
 ((a,b),f'{a*100} brochures at {b} cents each. Total?',f'Printing {a*100} copies for ${b/100:.2f} each. Bill?',f'Convert the cost of {a*100} flyers priced at {b} cents per flyer to dollars.',f'${a*b}'),
 ((a,n),f'Python: {a} % {n} = ?',f'Python output: print({a} % {n})',f'Evaluate Python remainder of {a} divided by {n}.',a%n),
 ((x,y),f'Python len(range({x},{y}))?',f'Python output: print(len(range({x},{y})))',f'How many values does Python range({x}, {y}) yield?',y-x),
 ((a,n),f'Python: {a} // {n}?',f'Python output: print({a}//{n})',f'What integer does floor division of {a} by {n} yield in Python?',a//n),
 ((a,b,n),f'Python sum([{a},{b},{n}])?',f'Python output: print(sum([{a},{b},{n}]))',f'What does sum(({a}, {b}, {n})) evaluate to?',a+b+n),
 ((a,b),f'Rule A. B through job {a} inclusive. Job {b}?',f'Default A, B until step {a} inclusive. Route step {b}.',f'Which applies on run {b} if B expires after run {a} and A is the default?',A(b>a)),
 ((a,b),f'Switch A to B starting job {a}. Job {b}?',f'Old A. B from ticket {a} onward. Route {b}.',f'Job {b} needs a queue. A is replaced by B effective at job {a}. Which queue?',A(b<a)),
 ((a,b),f'Newest rule wins: v{a}=A, v{b}=B. Which?',f'Version {a} says A; version {b} says B. Latest?',f'Under highest-version precedence pick between A (v{a}) and B (v{b}).',A(a>b)),
 ((x,y,c),f'A except B on {x} through {y}. Route {c}.',f'Use B on [{x},{y}], else A. Job {c}?',f'Run {c} normally goes to A. B overrides for runs {x} to {y} inclusive. Destination?',A(not x<=c<=y)),
 ((a,n),f'Split ${a*n} among {n} equally. Each?',f'Per person for {n} sharing ${a*n}?',f'A dinner for {n} came to ${a*n}. Equal share per guest?',f'${a}'),
 ((a,b),f'Tip {b}% on ${a*10}. Tip only?',f'Gratuity at {b}% of ${a*10}?',f'On a ${a*10} check, calculate only the {b} percent tip.',f'${a*b/10:.2f}'),
 ((a,b),f'My items ${a} plus half of ${b*2}. Owe?',f'My share: ${a} solo and ${b*2} split two ways.',f'I ordered ${a} alone. We shared ${2*b} equally between two. My total?',f'${a+b}'),
 ((a,b,n),f'{a} drinks at ${n} plus ${b} food. Total?',f'Subtotal for {a} x ${n} drinks and ${b} snacks?',f'Food costs ${b}. Add {a} beverages at ${n} each. Pre-tax total?',f'${a*n+b}'),
 ((x,y),f'{x} invited, {y} more joined. Count?',f'{x} confirmed plus {y} new guests. Total?',f'Revise a guest count of {x} upward by {y}.',x+y),
 ((x,y),f'Booked {y} seats, {x} confirmed. Open?',f'Capacity {y}, attending {x}. Spare seats?',f'How many seats remain from {y} after {x} RSVPs?',y-x),
 ((t,a),f'{hm(t)} plus {a} min. HH:MM?',f'Meeting at {hm(t)} for {a} minutes. End HH:MM?',f'What time is {a} minutes after {hm(t)} on a 24-hour clock?',hm(t+a)),
 ((str(d),),f'Weekday of {d}?',f'Which day of the week is {d}?',f'Name the weekday for {d:%B %d, %Y}.',d.strftime('%A')),
 ((a,n),f'{a*n}g for {n} servings. Grams per serving?',f'Divide {a*n} g into {n} portions. Each?',f'Give the weight in grams of one of {n} equal parts of {a*n} grams.',f'{a} g'),
 ((a,b),f'{a} tbsp plus {b} tsp. Total tsp?',f'Convert {a} tablespoons and {b} teaspoons to tsp.',f'How many teaspoons equal {b} tsp plus {a} US tablespoons?',f'{3*a+b} tsp'),
 ((a,b),f'{a} cups and {b} fl oz. Total US fl oz?',f'US volume: {a} cups plus {b} fluid ounces in fl oz?',f'In US fluid ounces, combine {b} fl oz with {a} cups.',f'{8*a+b} fl oz'),
 ((a,n),f'{n} batches at {a}g butter each. Total?',f'Butter for {n} batches using {a} g apiece?',f'How many grams of butter for {n} batches needing {a} grams each?',f'{n*a} g')]
def extra(r,j):
 a,b=r.sample(range(3,90),2);n=r.randrange(2,16)
 word=r.choice(['views','sessions','leads','visits','clicks','orders','starts','signups','trials','events'])
 team=r.choice(['North','East','West','South','Cedar','Stone','Elm','Rain','Lake','River'])
 food=r.choice(['butter','carrots','flour','sugar','stock','onions','garlic','rice','cream','cocoa'])
 if j==40:
    k=(a,b,word);obs=r.choice([True,False]);kind='Observational' if obs else 'Randomized'
    return (k,f'{kind}: {word} rose {a} to {a+b}. Causal?',f'{kind} study, {b} extra {word} over {a}. Causality?',f'{kind} comparison: {a} versus {a+b} {word}. Can I infer an effect?', 'Association only. Check for confounding.' if obs else 'Randomization supports causality. Check uncertainty.')
 if j==41:
    return ((a,b),f'Accuracy {a}%, recall {b}%. JSON only.',f'JSON: accuracy={a}, recall={b}.',f'Return JSON with accuracy then recall, as integers: {a}% and {b}%.','{"accuracy":'+str(a)+',"recall":'+str(b)+'}')
 if j==42:
    return ((a,b),f'Return {a}%, drawdown {b}%. Below 20% drawdown? Explain.',f'Gain {a}%, drawdown {b}%. Check strict 20% drawdown limit.',f'With a {a}% gain and {b}% peak loss, does drawdown stay below 20%?',('Pass' if b<20 else 'Fail')+f'. Drawdown is {b}%.')
 if j==43:
    return ((a,b),f'Budget ${a}k, spent ${b}k. Summarize variance.',f'Spend ${b}k vs ${a}k plan. Brief status?',f'Compare actual ${b}k to planned ${a}k in words.',f'${abs(a-b)}k '+('under' if a>b else 'over')+' budget.')
 if j==44:
    return ((team,a,b),f'Ask {team} for pricing on {a} units by day {b}.',f'Ask {team} to quote {a} units delivered by day {b}.',f'Write one line to {team} requesting pricing for {a} units due day {b}.',f'Hi {team}, could you quote {a} units for delivery by day {b}?')
 if j==45:
    return ((word,a),f'Python filter df where {word} exceeds {a}. Code only.',f'Pandas: keep df rows with {word} > {a}. Expression?',f'Return a pandas expression selecting df records above {a} in {word}.',f'df[df["{word}"] > {a}]')
 if j==46:
    return ((team,a,b),f'{team}: A normally. B for job {a} only. Explain job {b}.',f'{team} routes to A except job {a} to B. Why A for {b}?',f'{team} has a one-off B override on run {a}. Default A. Explain route for {b}.',f'A. The exception only covers job {a}.')
 if j==47:
    return ((team,a),f'Ask {team} for their ${a} dinner share. Casual.',f'Write a friendly ${a} dinner reminder to {team}.',f'Draft a short text to {team} for ${a} owed for dinner.',f'Hey {team}, could you send ${a} for dinner when you get a chance?')
 if j==48:
    return ((a,b),f'Reservation {a}, confirmed {b}. Action?',f'{a} seats for {b} people. Need to expand?',f'Party size {b}, booking for {a}. How many more seats do we need?',f'Request {b-a} more '+('seats.' if b-a!=1 else 'seat.') if b>a else 'No extra seats needed.')
 return ((food,a,n),f'Scale {a}g {food} by {n}. Show work.',f'{n} batches of {a}g {food}. Show calculation.',f'Give the multiplication for {n} portions at {a}g of {food} each.',f'{a} × {n} = {a*n} g of {food}.')

if __name__=='__main__':
 r=random.Random(20261227);used=set();seen=set()
 for split,count in [('train',200),('validation',4),('test',10)]:
    rows=[]
    for j in range(50):
        for _ in range(count):
            while True:
                k,q1,q2,new,y=cases(r)[j] if j<40 else extra(r,j)
                q=new if split=='test' else r.choice([q1,q2])
                if (j,k) not in used and q not in seen:break
            used.add((j,k));seen.add(q)
            suffix='' if j>=40 else ' Answer only.' if split=='test' else r.choice(['',' Just the answer.',' Only the result.',''])
            rows.append(dict(domain=DOM[j//4 if j<40 else j-40],task=j,prompt=q+suffix,answer=str(y),inputs=k))
    r.shuffle(rows)
    with open(split+'.jsonl','w') as f:
        for row in rows:print(json.dumps(row),file=f)
