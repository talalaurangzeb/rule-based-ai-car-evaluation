# AI acknowledgement: OpenAI ChatGPT assisted in designing and implementing this experiment.
# Rules are manually specified, not learned from the dataset.
import csv
from pathlib import Path
from collections import Counter
BASE = Path(__file__).resolve().parent
LABELS = ['unacc','acc','good','vgood']

def hierarchical(row):
    buying, maint, doors, persons, boot, safety = row
    if safety == 'low' or persons == '2': return 'unacc'
    if buying == 'vhigh' or maint == 'vhigh': return 'unacc'
    if safety == 'high' and buying == 'low' and maint in ('low','med'):
        return 'vgood' if boot == 'big' else 'good'
    if safety == 'med' and boot == 'small': return 'unacc'
    return 'acc'

def weighted(row):
    buying, maint, doors, persons, boot, safety = row
    if safety == 'low' or persons == '2': return 'unacc'
    cost = {'vhigh':0,'high':1,'med':2,'low':3}
    score = (2*cost[buying] + 2*cost[maint] + {'2':0,'3':1,'4':2,'5more':2}[doors]
             + {'4':1,'more':2}[persons] + {'small':0,'med':2,'big':4}[boot]
             + {'med':2,'high':5}[safety])
    if score < 12: return 'unacc'
    if score < 19: return 'acc'
    if score < 22: return 'good'
    return 'vgood'

def evaluate(actual, predicted):
    matrix = [[sum(a==x and p==y for a,p in zip(actual,predicted)) for y in LABELS] for x in LABELS]
    metrics=[]
    for i,label in enumerate(LABELS):
        tp=matrix[i][i]; support=sum(matrix[i]); count=sum(r[i] for r in matrix)
        p=tp/count if count else 0; r=tp/support if support else 0
        metrics.append((label,p,r,2*p*r/(p+r) if p+r else 0,support))
    return matrix,metrics,sum(a==p for a,p in zip(actual,predicted))/len(actual)

def main():
    with (BASE/'car_evaluation.csv').open(newline='') as f: rows=list(csv.reader(f))
    assert all(len(r)==7 and r[-1] in LABELS for r in rows)
    actual=[r[-1] for r in rows]
    print('Records:',len(rows),'Class distribution:',Counter(actual))
    predictions={name:[fn(r[:-1]) for r in rows] for name,fn in [('Hierarchical',hierarchical),('Weighted',weighted)]}
    with (BASE/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['buying','maint','doors','persons','lug_boot','safety','actual',*predictions]); w.writerows([r+[predictions[n][i] for n in predictions] for i,r in enumerate(rows)])
    for name,pred in predictions.items():
        matrix,metrics,accuracy=evaluate(actual,pred)
        print('\n',name,'accuracy:',round(accuracy,4),'macro F1:',round(sum(m[3] for m in metrics)/4,4))
        print('Confusion matrix (actual rows, predicted columns):',LABELS)
        for row in matrix: print(row)
        print('Class, precision, recall, F1, support')
        for label,p,r,f,s in metrics: print(label,round(p,4),round(r,4),round(f,4),s)
if __name__=='__main__': main()
